# Procedural-only HOPE-CARLA parking planner

The production `reference` configuration follows the public HOPE SAC runtime
and changes only the vehicle geometry to the measured CARLA Tesla Model 3.
It uses HOPE-style 2-D procedural scenes and loads no DLP bank, Town05
parking-slot JSON, Town05 boundary or precomputed parking route. The older
`enhanced` implementation remains available only for ablation and resume.

## Scenario distribution

The scheduler uses three groups:

- `procedural_normal`: 50/50 vertical or parallel parking.
- `procedural_complex`: 50/50 vertical or parallel parking.
- `procedural_extreme`: parallel parking only.

Scenes contain randomized critical parked vehicles or irregular polygon
boundaries, non-critical neighboring cars, clutter/walls and Gaussian start
headings. Difficulty intervals are recomputed from the CARLA Tesla Model 3:

- Parallel Normal: `[1.25L, 1.25L + 0.5]`, approach clearance 4.5 m.
- Parallel Complex: `[L + 0.9, 1.25L]`, approach clearance 4.0 m.
- Parallel Extreme: `[L + 0.6, L + 0.9]`, approach clearance 3.5 m.
- Vertical Normal: `[W + 0.85, W + 1.2]`, approach clearance 7.0 m.
- Vertical Complex: `[W + 0.4, W + 0.85]`, approach clearance 6.0 m.

Here `L=4.7917795 m` and `W=2.16345 m`. The target semantic slot is
5.0 x 2.55 m. Ego and parked vehicles use the measured CARLA
`vehicle.tesla.model3` footprint and rear-axle reference.

## Live-CVT information parity

Every reset requires all target-slot corners to lie inside the ego-centric
20 x 20 m crop with a 0.5 m border margin. This guarantees that the same CVT
available at deployment can observe and select the target; training never
receives an out-of-view GT target. The selected target remains fixed for the
planning episode and Target-5 is recomputed from the current rear-axle pose.

Reset checks start/goal geometry and target visibility only. It never calls RS,
Hybrid A*, lattice, RRT or another complete-route solver and stores no teacher
route.

## Paper runtime

- Semantic network BEV: RGB 64 x 64.
- LiDAR: 120 normalized rays with 10 m range.
- Target-5: normalized distance, bearing cosine/sine and relative-yaw
  cosine/sine.
- Four policy modalities only: BEV, LiDAR, Target-5 and 42-value Action Mask.
- Public-HOPE 4/8-channel residual CNN and one 8-head attention layer.
- Independent Q1/Q2 networks, each with one state-action attention layer.
- State-independent learned Gaussian log standard deviation.
- Precomputed 42-action LiDAR mask, 10 mini-steps and 0.5 s decisions.
- Instantaneous bicycle controls at +/-2.5 m/s with Tesla wheelbase and steer.
- Geometric Reeds--Shepp suffix: inspect the two shortest candidates and keep
  an accepted sequence active without timed re-optimization.
- Original HOPE success: target-box coverage greater than or equal to 0.95.
- Replay 10,240, batch 32 and one SAC update per 10 transitions.
- 100,000 episodes, one environment, checkpoints every 2,000 episodes and no
  expensive mid-training fixed validation.

Collision handling matches public HOPE: each command is integrated in ten
mini-steps, the colliding mini-step is retreated, and collision is not made a
terminal event. The CARLA sidecar still performs receding-horizon replanning;
dynamic actors remain an execution-time veto rather than a training input.

## Train

```powershell
.\pretrain_and_train_hope_paper.ps1
```

To restart only the SAC stage after a paper encoder already exists:

```powershell
.\train_hope_paper.ps1
```

Earlier DLP-only or mixed-family checkpoints are not exact-resume compatible.

## Samples and checks

```powershell
..\.venv-train311\Scripts\python.exe -m scripts.visualize_hope_procedural_carla_samples
..\.venv-train311\Scripts\python.exe -m unittest tests.test_hope_town05 -v
```

The sample renderer draws reset geometry only. A trajectory appears only after
a trained policy plans it online. The Python 3.11 sidecar retains the legacy
wire command `hope_town05_plan`, but this name loads neither Town05 nor DLP.
