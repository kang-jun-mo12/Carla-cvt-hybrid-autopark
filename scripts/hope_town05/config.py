"""Single-source configuration for procedural-only HOPE-CARLA training."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, Tuple


HOPE_SCENARIO_FAMILIES: Tuple[str, ...] = (
    "procedural_normal",
    "procedural_complex",
    "procedural_extreme",
)


@dataclass(frozen=True)
class GridConfig:
    extent_m: float = 20.0
    resolution_m: float = 0.10
    safety_size: int = 200
    network_size: int = 64
    lidar_rays: int = 120
    lidar_range_m: float = 10.0

    def validate(self) -> None:
        expected = int(round(self.extent_m / self.resolution_m))
        if expected != self.safety_size:
            raise ValueError("grid extent, resolution and safety_size disagree")
        if self.network_size < 32 or self.lidar_rays < 32:
            raise ValueError("network raster or LiDAR resolution is too small")


@dataclass(frozen=True)
class DynamicsConfig:
    decision_dt_s: float = 0.50
    integration_dt_s: float = 0.025
    forward_speed_mps: float = 1.20
    reverse_speed_mps: float = 1.00
    max_acceleration_mps2: float = 1.50
    max_deceleration_mps2: float = 2.50
    max_steering_rate_deg_s: float = 110.0
    gear_dwell_s: float = 0.25
    stopped_speed_mps: float = 0.03

    def validate(self) -> None:
        if self.decision_dt_s <= 0.0 or self.integration_dt_s <= 0.0:
            raise ValueError("dynamics time steps must be positive")
        ratio = self.decision_dt_s / self.integration_dt_s
        if abs(ratio - round(ratio)) > 1e-8:
            raise ValueError("decision_dt_s must be divisible by integration_dt_s")
        if min(self.forward_speed_mps, self.reverse_speed_mps) <= 0.0:
            raise ValueError("directional speed limits must be positive")


@dataclass(frozen=True)
class ShieldConfig:
    steering_bins: int = 21
    speed_search_iterations: int = 6
    blocked_threshold_mps: float = 0.02
    obstacle_margin_m: float = 0.10
    near_goal_3m_speed_mps: float = 1.00
    near_goal_1m_speed_mps: float = 0.50
    aligning_speed_mps: float = 0.30
    coverage_alignment_threshold: float = 0.05
    intervention_weight: float = 0.01
    paper_mask_substeps: int = 10
    paper_lidar_upsample: int = 10

    def validate(self) -> None:
        if self.steering_bins < 5 or self.steering_bins % 2 == 0:
            raise ValueError("steering_bins must be an odd integer >= 5")
        if self.speed_search_iterations < 1:
            raise ValueError("speed_search_iterations must be positive")
        if self.paper_mask_substeps < 1 or self.paper_lidar_upsample < 1:
            raise ValueError("paper Action Mask sampling values must be positive")


@dataclass(frozen=True)
class GoalConfig:
    hope_coverage_threshold: float = 0.95
    slot_inside_threshold: float = 0.98
    strict_iou_threshold: float = 0.95
    stopped_speed_mps: float = 0.05
    carla_hold_frames: int = 3
    max_distance_normalizer_m: float = 15.0


@dataclass(frozen=True)
class RewardConfig:
    distance_weight: float = 0.50
    coverage_weight: float = 1.00
    time_weight: float = 0.10
    intervention_weight: float = 0.01
    success: float = 5.0
    collision: float = -5.0
    outbound: float = -5.0
    timeout: float = -0.10


@dataclass(frozen=True)
class RSConfig:
    activation_distance_m: float = 10.0
    sample_step_m: float = 0.05
    length_ratio_limit: float = 1.60
    length_weight: float = 1.0
    gear_switch_weight: float = 2.0
    clearance_weight: float = 0.8
    steering_change_weight: float = 0.35
    continuity_weight: float = 0.25
    terminal_xy_tolerance_m: float = 0.12
    terminal_yaw_tolerance_deg: float = 3.0
    paper_candidate_count: int = 2


@dataclass(frozen=True)
class NetworkConfig:
    mode: str = "enhanced"
    raster_channels: int = 3
    target_dim: int = 5
    vehicle_state_dim: int = 9
    token_dim: int = 128
    transformer_layers: int = 1
    transformer_heads: int = 8
    transformer_mlp_dim: int = 128
    hidden_dim: int = 256
    use_modality_embedding: bool = True
    bev_pretrained_checkpoint: str = ""
    bev_freeze_updates: int = 50_000
    bev_unfreeze_last_stage: bool = True

    @property
    def state_token_count(self) -> int:
        return 4 if self.mode == "reference" else 5

    def validate(self) -> None:
        if self.mode not in ("reference", "enhanced"):
            raise ValueError("network mode must be reference or enhanced")
        if self.token_dim % self.transformer_heads != 0:
            raise ValueError("token_dim must be divisible by transformer_heads")
        if self.bev_freeze_updates < 0:
            raise ValueError("bev_freeze_updates must be non-negative")


@dataclass(frozen=True)
class SACConfig:
    gamma: float = 0.98
    tau: float = 0.005
    actor_lr: float = 1.0e-5
    critic_lr: float = 5.0e-5
    alpha_lr: float = 1.0e-5
    initial_alpha: float = 0.01
    batch_size: int = 128
    replay_capacity: int = 131_072
    warmup_transitions: int = 10_000
    update_interval_transitions: int = 10
    policy_delay: int = 1
    grad_clip: float = 10.0
    per_alpha: float = 0.50
    per_beta_start: float = 0.40
    per_beta_steps: int = 2_000_000
    priority_cap: float = 25.0
    rs_batch_fraction: float = 0.30
    amp: bool = True
    amp_dtype: str = "bfloat16"
    expert_bc_weight: float = 0.0
    historical_intervention_aux_weight: float = 0.05


@dataclass(frozen=True)
class ScenarioConfig:
    max_generation_attempts: int = 200
    max_decisions: int = 200
    families: Tuple[str, ...] = HOPE_SCENARIO_FAMILIES

    def validate(self) -> None:
        if self.families != HOPE_SCENARIO_FAMILIES:
            raise ValueError(
                "scenario families must match HOPE procedural Normal/Complex/Extreme groups"
            )
        if self.max_generation_attempts < 1 or self.max_decisions < 1:
            raise ValueError("scenario attempt and decision limits must be positive")


@dataclass(frozen=True)
class TrainingConfig:
    seed: int = 42
    maximum_episodes: int = 100_000
    maximum_transitions: int = 10_000_000
    validation_interval: int = 100_000
    early_stop_patience: int = 15
    evaluation_episodes_per_family: int = 100
    promotion_deployment_rate: float = 0.97
    family_uniform_probability: float = 0.50
    worker_count: int = 8
    stochastic_inference_candidates: int = 4
    log_interval: int = 1_000
    checkpoint_interval: int = 100_000
    mastery_consecutive_validations: int = 3
    online_validation: bool = True
    episode_checkpoint_interval: int = 0


@dataclass(frozen=True)
class SystemConfig:
    grid: GridConfig = field(default_factory=GridConfig)
    dynamics: DynamicsConfig = field(default_factory=DynamicsConfig)
    shield: ShieldConfig = field(default_factory=ShieldConfig)
    goal: GoalConfig = field(default_factory=GoalConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    rs: RSConfig = field(default_factory=RSConfig)
    network: NetworkConfig = field(default_factory=NetworkConfig)
    sac: SACConfig = field(default_factory=SACConfig)
    scenario: ScenarioConfig = field(default_factory=ScenarioConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)

    def validate(self) -> None:
        self.grid.validate()
        self.dynamics.validate()
        self.shield.validate()
        self.network.validate()
        self.scenario.validate()
        if self.network.mode == "enhanced" and self.network.vehicle_state_dim != 9:
            raise ValueError("enhanced mode requires the 9-D Markov vehicle state")
        if self.training.maximum_episodes < 1 or self.training.maximum_transitions < 1:
            raise ValueError("training episode and transition limits must be positive")
        if self.sac.update_interval_transitions < 1:
            raise ValueError("SAC update interval must be a positive transition count")
        if self.sac.amp and self.sac.amp_dtype != "bfloat16":
            raise ValueError("HOPE-CARLA AMP is fixed to bfloat16; float16 requires GradScaler")

    def to_dict(self) -> Dict[str, object]:
        self.validate()
        return asdict(self)

    @classmethod
    def reference(cls) -> "SystemConfig":
        """Public-HOPE computation with only the CARLA Tesla geometry changed."""

        return cls(
            dynamics=DynamicsConfig(
                decision_dt_s=0.50,
                integration_dt_s=0.05,
                forward_speed_mps=2.50,
                reverse_speed_mps=2.50,
            ),
            shield=ShieldConfig(obstacle_margin_m=0.0),
            network=NetworkConfig(
                mode="reference",
                hidden_dim=128,
                use_modality_embedding=False,
                bev_freeze_updates=2_147_483_647,
                bev_unfreeze_last_stage=False,
            ),
            sac=SACConfig(
                actor_lr=5.0e-6,
                critic_lr=5.0e-6,
                alpha_lr=5.0e-6,
                batch_size=32,
                replay_capacity=10_240,
                warmup_transitions=10_240,
                per_alpha=0.0,
                amp=False,
                expert_bc_weight=0.0,
                historical_intervention_aux_weight=0.0,
            ),
            training=TrainingConfig(
                maximum_episodes=100_000,
                # The public code terminates by episode count.  Keep only a
                # remote runaway guard so long hard episodes are not cut off.
                maximum_transitions=100_000_000,
                validation_interval=100_000_000,
                checkpoint_interval=100_000_000,
                worker_count=1,
                stochastic_inference_candidates=0,
                online_validation=False,
                episode_checkpoint_interval=2_000,
            ),
        )
