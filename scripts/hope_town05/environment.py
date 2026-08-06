"""High-speed DLP 2-D parking environment with exact termination metrics."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np

from .action_mask import ActionMaskResult, DynamicActionMask, PrecomputedLidarActionMask
from .config import SystemConfig
from .contracts import (
    ActionCommand,
    DynamicsRollout,
    EpisodeMemory,
    KinematicState,
    ParkingScene,
    PolicyObservation,
    ShieldResult,
    TimedControlSequence,
    wrap_pi,
)
from .dynamics import InstantBicycle, RateLimitedBicycle
from .geometry import (
    CollisionResult,
    PolygonCollisionWorld,
    deployment_success,
    goal_metrics,
    hope_success,
    strict_success,
)
from .observation import ObservationBuilder
from .paper_rs import PaperReedsSheppConnector
from .scenario import HOPEScenarioGenerator
from .shield import SafetyShield
from .timed_rs import TimedReedsSheppConnector
from .vehicle import TeslaModel3Spec


@dataclass(frozen=True)
class StepResult:
    observation: PolicyObservation
    reward: float
    done: bool
    info: Dict[str, object]


class HOPEParkingEnv:
    def __init__(
        self,
        generator: Optional[HOPEScenarioGenerator],
        config: SystemConfig,
        vehicle: TeslaModel3Spec,
    ):
        self.generator = generator
        self.config = config
        self.vehicle = vehicle
        dynamics_type = InstantBicycle if config.network.mode == "reference" else RateLimitedBicycle
        self.dynamics = dynamics_type(vehicle, config.dynamics)
        self.masker = (
            PrecomputedLidarActionMask(config, vehicle, self.dynamics)
            if config.network.mode == "reference"
            else DynamicActionMask(config, vehicle, self.dynamics)
        )
        self.shield = SafetyShield(config, vehicle, self.dynamics)
        self.observations = ObservationBuilder(config, vehicle)
        self.connector = (
            PaperReedsSheppConnector(config, vehicle, self.dynamics)
            if config.network.mode == "reference"
            else TimedReedsSheppConnector(config, vehicle, self.dynamics)
        )
        self.scene: Optional[ParkingScene] = None
        self.state: Optional[KinematicState] = None
        self.memory: Optional[EpisodeMemory] = None
        self.world: Optional[PolygonCollisionWorld] = None
        self.mask: Optional[ActionMaskResult] = None
        self.observation: Optional[PolicyObservation] = None
        self.active_rs_sequence: Optional[TimedControlSequence] = None
        self.active_rs_command_index = 0
        self.last_rollout: Optional[DynamicsRollout] = None

    def reset(
        self,
        family: Optional[str] = None,
        scene: Optional[ParkingScene] = None,
        memory: Optional[EpisodeMemory] = None,
    ) -> Tuple[PolicyObservation, Dict[str, object]]:
        if scene is None and self.generator is None:
            raise ValueError("reset requires either a DLP generator or an explicit scene")
        self.scene = scene or self.generator.generate(family)  # type: ignore[union-attr]
        self.last_rollout = None
        self.clear_rs_mode()
        self.state = self.scene.start
        initial_metrics = goal_metrics(self.scene, self.state, self.vehicle)
        self.memory = memory.copy() if memory is not None else EpisodeMemory(
            decision=0,
            max_decisions=self.config.scenario.max_decisions,
            best_goal_coverage=initial_metrics.goal_coverage,
            initial_goal_distance_m=initial_metrics.position_error_m,
            history_world=[(self.state.x, self.state.y)],
        )
        self.world = PolygonCollisionWorld(
            self.scene, self.vehicle, self.config.shield.obstacle_margin_m
        )
        self.mask = self.masker.compute(self.scene, self.state, self.world)
        self.observation = self.observations.build(
            self.scene, self.state, self.memory,
            self.mask.safe_speed_fraction, self.world,
            precomputed_lidar=getattr(self.masker, "last_lidar", None),
        )
        return self.observation, {
            "scenario_id": self.scene.scenario_id,
              "family": self.scene.family,
              "slot_id": (self.scene.metadata or {}).get("slot_id", ""),
              "source": (self.scene.metadata or {}).get("source", ""),
              "generation_mode": (self.scene.metadata or {}).get("generation_mode", ""),
          }

    def snapshot(self) -> Dict[str, object]:
        """Serializable exact boundary state for deterministic resume."""

        self._require_reset()
        assert self.scene is not None and self.state is not None and self.memory is not None
        return {
            "scene": self.scene,
            "state": self.state,
            "memory": self.memory.copy(),
            "active_rs_sequence": self.active_rs_sequence,
            "active_rs_command_index": self.active_rs_command_index,
        }

    def restore(self, snapshot: Dict[str, object]) -> Tuple[PolicyObservation, Dict[str, object]]:
        scene = snapshot["scene"]
        state = snapshot["state"]
        memory = snapshot["memory"]
        if not isinstance(scene, ParkingScene) or not isinstance(state, KinematicState):
            raise ValueError("invalid environment snapshot")
        if not isinstance(memory, EpisodeMemory):
            raise ValueError("invalid episode memory snapshot")
        resumed_scene = ParkingScene(
            scenario_id=scene.scenario_id,
            family=scene.family,
            start=state,
            goal_rear_pose=scene.goal_rear_pose,
            slot_polygon=scene.slot_polygon,
            goal_vehicle_box=scene.goal_vehicle_box,
            obstacle_polygons=scene.obstacle_polygons,
            drivable_polygon=scene.drivable_polygon,
            metadata=scene.metadata,
        )
        result = self.reset(scene=resumed_scene, memory=memory)
        self.active_rs_sequence = snapshot.get("active_rs_sequence")  # type: ignore[assignment]
        self.active_rs_command_index = int(snapshot.get("active_rs_command_index", 0))
        return result

    def _require_reset(self):
        if any(value is None for value in (self.scene, self.state, self.memory, self.world, self.mask, self.observation)):
            raise RuntimeError("environment.reset() must be called before use")

    def command_to_unit(self, steering_rad: float, signed_speed_mps: float) -> np.ndarray:
        speed_limit = (
            self.config.dynamics.forward_speed_mps
            if signed_speed_mps >= 0.0 else self.config.dynamics.reverse_speed_mps
        )
        return np.asarray(
            [steering_rad / self.vehicle.max_steer_rad, signed_speed_mps / speed_limit],
            dtype=np.float32,
        )

    def clear_rs_mode(self) -> None:
        self.active_rs_sequence = None
        self.active_rs_command_index = 0

    def _remaining_rs_is_valid(self) -> bool:
        sequence = self.active_rs_sequence
        if sequence is None or self.active_rs_command_index >= len(sequence.commands):
            return False
        assert self.state is not None and self.scene is not None and self.world is not None
        state = self.state
        for command in sequence.commands[self.active_rs_command_index:]:
            rollout = self.dynamics.rollout(state, command)
            if not self.world.check_rollout(rollout).valid:
                return False
            state = rollout.final_state
        gx, gy, gyaw = self.scene.goal_rear_pose
        return (
            math.hypot(state.x - gx, state.y - gy) <= self.config.rs.terminal_xy_tolerance_m
            and abs(wrap_pi(state.yaw - gyaw))
            <= math.radians(self.config.rs.terminal_yaw_tolerance_deg)
        )
    def rs_suffix_action(self) -> Optional[np.ndarray]:
        self._require_reset()
        assert self.scene is not None and self.state is not None
        if self.active_rs_sequence is not None:
            # Public HOPE commits to the selected geometric suffix.  Enhanced
            # mode retains the more expensive recertification at every step.
            if (
                self.config.network.mode == "reference"
                and self.active_rs_command_index < len(self.active_rs_sequence.commands)
            ) or self._remaining_rs_is_valid():
                command = self.active_rs_sequence.commands[self.active_rs_command_index]
                self.active_rs_command_index += 1
                return self.command_to_unit(
                    command.target_steering_rad, command.signed_target_speed_mps
                )
            self.clear_rs_mode()
        gx, gy, _ = self.scene.goal_rear_pose
        if math.hypot(self.state.x - gx, self.state.y - gy) > self.config.rs.activation_distance_m:
            return None
        sequence = self.connector.connect(self.scene, self.state, self.world)  # type: ignore[arg-type]
        if sequence is None or not sequence.commands:
            return None
        self.active_rs_sequence = sequence
        self.active_rs_command_index = 1
        command = sequence.commands[0]
        return self.command_to_unit(command.target_steering_rad, command.signed_target_speed_mps)

    def _paper_execute(
        self,
        raw_unit_action: np.ndarray,
        scene: ParkingScene,
        state: KinematicState,
        world: PolygonCollisionWorld,
    ) -> Tuple[ShieldResult, CollisionResult]:
        """Execute HOPE's ten mini-steps and retreat only the colliding one."""

        raw = np.clip(np.asarray(raw_unit_action, dtype=np.float32).reshape(2), -1.0, 1.0)
        speed_limit = (
            self.config.dynamics.forward_speed_mps
            if raw[1] >= 0.0
            else self.config.dynamics.reverse_speed_mps
        )
        command = ActionCommand(
            float(raw[0]) * self.vehicle.max_steer_rad,
            float(raw[1]) * speed_limit,
            self.config.dynamics.decision_dt_s,
        )
        proposed = self.dynamics.rollout(state, command)
        keep = len(proposed.samples)
        minimum = float("inf")
        terminal_validation = CollisionResult(True, minimum, "")
        for sample_index, row in enumerate(proposed.samples[1:], start=1):
            result = world.check_pose(row[1:4])
            if not result.valid:
                terminal_validation = result
                if result.reason == "collision":
                    keep = sample_index
                break
            minimum = min(minimum, result.min_clearance_m)

        if terminal_validation.reason == "collision":
            kept = proposed.samples[:keep].copy()
            if len(kept) == 1:
                kept = np.vstack((kept, kept))
            row = kept[-1]
            final_state = KinematicState(
                x=float(row[1]), y=float(row[2]), yaw=float(row[3]),
                speed_mps=float(row[4]), steering_rad=float(row[5]),
                acceleration_mps2=float(row[6]), steering_rate_rad_s=float(row[7]),
                direction=int(row[8]), gear_dwell_remaining_s=float(row[9]),
            )
            rollout = DynamicsRollout(final_state, kept, command)
            # With ENV_COLLIDE=False the public simulator reports CONTINUE
            # after retreating the colliding mini-step.
            validation = CollisionResult(True, float(minimum), "")
        else:
            rollout = proposed
            validation = terminal_validation
            if validation.valid:
                validation = CollisionResult(True, float(minimum), "")

        shield = ShieldResult(
            raw_unit_action=raw,
            differentiable_command=command,
            executed_command=command,
            rollout=rollout,
            shield_override=False,
            motion_available_for_sample=bool(abs(command.signed_target_speed_mps) > 0.0),
            globally_blocked=bool(self.mask is not None and self.mask.globally_blocked),
            intervention_ratio=0.0,
            min_clearance_m=float(validation.min_clearance_m),
        )
        return shield, validation

    def step(
        self,
        raw_unit_action: np.ndarray,
        raw_action_valid: bool = True,
        stage: str = "hope_mixed",
    ) -> StepResult:
        self._require_reset()
        scene, state, memory, world = self.scene, self.state, self.memory, self.world
        assert scene is not None and state is not None and memory is not None and world is not None
        assert self.mask is not None
        previous_metrics = goal_metrics(scene, state, self.vehicle)
        # A Timed-RS command already belongs to an actuator-aware sequence that
        # was certified with exact swept polygons. Reapplying the policy's
        # raster Action Mask changes its speed profile and invalidates the
        # certified sequence. RS therefore bypasses only the proposal mask;
        # SafetyShield's exact rollout validator remains authoritative.
        if self.config.network.mode == "reference":
            shield, validation = self._paper_execute(
                raw_unit_action, scene, state, world
            )
        else:
            execution_mask = (
                self.mask.safe_speed_fraction
                if raw_action_valid
                else np.ones_like(self.mask.safe_speed_fraction, dtype=np.float32)
            )
            shield = self.shield.apply(
                raw_unit_action, execution_mask, scene, state, world
            )
            validation = world.check_rollout(shield.rollout)
        next_state = shield.rollout.final_state
        self.last_rollout = shield.rollout
        current_metrics = goal_metrics(scene, next_state, self.vehicle)

        progress = (
            self.config.reward.distance_weight
            * (previous_metrics.position_error_m - current_metrics.position_error_m)
            / max(memory.initial_goal_distance_m, 10.0)
        )
        coverage_gain = self.config.reward.coverage_weight * max(
            0.0, current_metrics.goal_coverage - memory.best_goal_coverage
        )
        next_decision = memory.decision + 1
        time_penalty = self.config.reward.time_weight * (
            -math.tanh(next_decision / (10.0 * memory.max_decisions))
        )
        intervention_penalty = -self.config.reward.intervention_weight * shield.intervention_ratio
        reward = progress + coverage_gain + time_penalty + intervention_penalty

        collision = not validation.valid and validation.reason == "collision"
        outbound = not validation.valid and validation.reason == "outbound"
        deployment_reached = validation.valid and deployment_success(
            current_metrics, next_state.speed_mps, self.config.goal
        )
        hope_reached = validation.valid and hope_success(
            current_metrics, next_state.speed_mps, self.config.goal
        )
        strict_reached = validation.valid and strict_success(
            current_metrics, next_state.speed_mps, self.config.goal
        )
        success = hope_reached if self.config.network.mode == "reference" else deployment_reached
        timeout = next_decision >= memory.max_decisions and not success
        if success:
            reward += self.config.reward.success
        elif collision:
            reward += self.config.reward.collision
        elif outbound:
            reward += self.config.reward.outbound
        elif timeout:
            reward += self.config.reward.timeout
        done = bool(success or collision or outbound or timeout)

        memory.decision = next_decision
        # Best coverage is updated only after the current reward was computed.
        memory.best_goal_coverage = max(memory.best_goal_coverage, current_metrics.goal_coverage)
        memory.history_world.append((next_state.x, next_state.y))
        if len(memory.history_world) > 400:
            del memory.history_world[:-400]
        self.state = next_state
        self.mask = self.masker.compute(scene, next_state, world)
        self.observation = self.observations.build(
            scene, next_state, memory, self.mask.safe_speed_fraction, world,
            precomputed_lidar=getattr(self.masker, "last_lidar", None),
        )
        executed_unit = self.command_to_unit(
            shield.executed_command.target_steering_rad,
            shield.executed_command.signed_target_speed_mps,
        )
        if not raw_action_valid and shield.shield_override:
            self.clear_rs_mode()
        if done:
            self.clear_rs_mode()
        return StepResult(
            observation=self.observation,
            reward=float(reward),
            done=done,
            info={
                "scenario_id": scene.scenario_id,
                "family": scene.family,
                "decision": next_decision,
                "success": success,
                "collision": collision,
                "outbound": outbound,
                "timeout": timeout,
                "hope_success": hope_reached,
                "deployment_success": deployment_reached,
                "strict_success": strict_reached,
                "goal_coverage": current_metrics.goal_coverage,
                "goal_iou": current_metrics.goal_iou,
                "slot_inside_ratio": current_metrics.slot_inside_ratio,
                "position_error_m": current_metrics.position_error_m,
                "yaw_error_deg": math.degrees(current_metrics.yaw_error_rad),
                "executed_unit_action": executed_unit,
                "raw_action_unit": np.asarray(raw_unit_action, dtype=np.float32).reshape(2),
                "raw_action_valid": bool(raw_action_valid),
                "policy_action_mask_applied": bool(raw_action_valid),
                "shield_override": shield.shield_override,
                "intervention_ratio": shield.intervention_ratio,
                "motion_available_for_sample": shield.motion_available_for_sample,
                "globally_blocked": shield.globally_blocked,
                "min_clearance_m": shield.min_clearance_m,
                "stage": str(stage),
            },
        )


# Backward-compatible import name used by the CARLA bridge and older tests.
DLParkingEnv = HOPEParkingEnv
