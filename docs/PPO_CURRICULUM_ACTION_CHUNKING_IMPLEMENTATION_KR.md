# PPO + Curriculum + Action Chunking 구현 준비 보고서

기준 논문: Tao et al., *Adapting Reinforcement Learning for Path Planning in Constrained Parking Scenarios*, arXiv:2601.22545v1 (2026-01-30)

- 논문 HTML: <https://arxiv.org/html/2601.22545>
- 논문 PDF: <https://arxiv.org/pdf/2601.22545>
- 저자 공개 저장소: <https://github.com/dqm5rtfg9b-collab/Constrained_Parking_Scenarios>
- 미공개 코드 요청 이슈: <https://github.com/dqm5rtfg9b-collab/Constrained_Parking_Scenarios/issues/1>

## 1. 결론

논문의 완성된 PPO 구현을 그대로 가져오는 것은 현재 불가능하다. 저자 저장소에는 ParkBench의 rear-in JSON 51개, 그림, `utils.py`만 있고 PPO 환경, 네트워크, 커리큘럼 생성기, 학습 스크립트, 체크포인트가 없다. 공개 `utils.py`도 단독 실행 시 정의되지 않은 차량 경계 전역 변수를 참조한다.

따라서 이번 준비 작업은 다음 두 원칙으로 구성했다.

1. 논문에 수치와 알고리즘이 명시된 부분은 그대로 구현한다.
2. 논문에 없는 부분은 숨기지 않고 `reproduction choice`로 설정과 체크포인트 메타데이터에 남긴다.

현재 상태는 **환경 코어, 행동 청킹, 커리큘럼 샘플러, attention 특징 추출기, SB3 PPO 학습 진입점, ParkBench 로더, live BEV 변환 및 추론 경로 어댑터까지 준비된 상태**다. 아직 학습 의존성 설치, 공식 데이터 체크아웃, 장시간 학습, 체크포인트 생성, CARLA 프로세스와의 sidecar 연결은 수행하지 않았다.

## 2. 논문 방식의 정확한 내용

### 2.1 입출력과 정책 구조

상태는 rear-axle 기준 bicycle state `(x, y, heading, steering)`이다. 매 스텝 ego pose, 목표 pose, 정적 장애물 contour point를 ego frame으로 변환하고 정규화 및 거리 제한을 적용한다.

논문의 특징 추출 구조는 다음과 같다.

- ego feature MLP가 cross-attention의 query를 생성한다.
- obstacle point MLP가 key/value를 생성한다.
- 유효 장애물 point mask를 적용한다.
- target feature MLP 출력과 attention 출력을 결합한다.
- 결합 특징을 최종 MLP와 PPO actor/critic이 사용한다.

논문은 이 구조를 그림으로 공개하지만 MLP 폭, attention 차원과 head 수, obstacle tensor의 고정 길이는 공개하지 않았다. 현재 구현은 각각 hidden 128, attention 128, 4 heads, 최종 feature 256, 최대 1024 points를 명시적인 재현값으로 사용한다.

### 2.2 bicycle model과 차량 형상

논문 차량은 다음과 같다.

| 항목 | 값 |
|---|---:|
| wheelbase | 3.0 m |
| length | 4.95 m |
| width | 2.0 m |
| rear overhang | 1.025 m |
| max steering | 32 deg |
| corner crop longitudinal | 0.30 m |
| corner crop lateral | 0.20 m |

collision 검사는 단순 직사각형 대신 모서리를 자른 8-vertex polygon을 쓴다. ParkBench 논문 재현에는 이 형상을 사용한다.

우리 CARLA 전이 프로필은 기존 튜닝 Hybrid A*와 동일한 Tesla Model 3 값을 별도로 사용한다.

| 항목 | 값 |
|---|---:|
| wheelbase | 3.004647 m |
| length | 4.7917795 m |
| width | 2.16345 m |
| rear axle to center | 1.41563697 m |
| bicycle max steering | 약 56.206763 deg |

두 프로필을 섞어 논문 수치를 재현했다고 주장하면 안 된다. `paper` 프로필은 논문 재현용이고, `carla-tesla-model3` 프로필은 우리 추론기 전이 및 공정 비교용이다.

### 2.3 primitive action과 action chunking

환경 시간 간격은 0.1초다. steering 값 자체를 고르는 것이 아니라 현재 steering에 `-8, 0, +8 deg`를 더한다. 속도는 `+0.8 m/s`, `-0.8 m/s`이며 정지 상태에서는 좌/우 pre-steer만 허용한다. 완전 idle `(0 deg, 0 m/s)`은 행동 집합에 없다.

| index | steering increment | speed | 의미 |
|---:|---:|---:|---|
| 0 | -8 deg | +0.8 m/s | forward/right |
| 1 | 0 deg | +0.8 m/s | forward/straight |
| 2 | +8 deg | +0.8 m/s | forward/left |
| 3 | -8 deg | -0.8 m/s | reverse/right |
| 4 | 0 deg | -0.8 m/s | reverse/straight |
| 5 | +8 deg | -0.8 m/s | reverse/left |
| 6 | -8 deg | 0 m/s | pre-steer/right |
| 7 | +8 deg | 0 m/s | pre-steer/left |

논문의 action chunk length는 `h=4`다. 정책이 한 행동을 네 번 반복하는 방식이 아니라 네 primitive의 순서열 `a[t:t+4]`을 한 번에 출력한다. 따라서 현재 구현의 정책 공간은 `MultiDiscrete([8, 8, 8, 8])`이다. wrapper는 최대 네 primitive를 순서대로 실행하고, 중간에 goal/collision/out-of-bounds가 발생하면 즉시 멈추며 reward를 합산한다.

### 2.4 sparse reward

논문 reward를 그대로 사용한다.

| 사건 | reward |
|---|---:|
| goal | +3.0 |
| collision | -3.0 |
| out of bounds | -3.0 |
| direction change | -0.01 |
| idle/pre-steer | -0.20 |
| every primitive step | -0.01 |

goal 판정은 차량 geometric center 기준 위치 오차 0.2 m 이하, heading 오차 3 deg 이하다.

### 2.5 8-stage curriculum

논문 Figure 5와 Appendix C의 값을 옮겼다.

| stage | goal에서 rollout 거리 | heading 범위 | heading 처리 | 최대 primitive step |
|---:|---:|---:|---|---:|
| 1 | 1.6 m | +/-18 deg | rollout heading 상속 | 100 |
| 2 | 4.8 m | +/-52 deg | rollout heading 상속 | 200 |
| 3 | 6.4 m | +/-57 deg | collision-free angle 재표본 | 400 |
| 4 | 8.0 m | +/-90 deg | collision-free angle 재표본 | 400 |
| 5 | 8.0 m | +/-120 deg | collision-free angle 재표본 | 800 |
| 6 | 9.6 m | +/-120 deg | collision-free angle 재표본 | 800 |
| 7 | 12.8 m | +/-180 deg | collision-free angle 재표본 | 800 |
| 8 | logged start | 원래 heading | 원래 시작 pose | 1000 |

논문은 target에서 바깥쪽으로 rollout하여 feasible start를 만든다고 설명한다. 정확한 rollout 정책은 공개하지 않았다. 현재 구현은 goal pose에서 forward primitive로 장애물을 피하며 바깥쪽으로 나가고, 생성 경로를 뒤집으면 goal로 돌아가는 kinematically feasible 경로가 존재하도록 만든다. 이것은 논문 설명에 근거한 재현 선택이지 저자 코드 복원이 아니다.

### 2.6 PPO 설정

논문 공개값은 다음과 같다.

| 항목 | 값 |
|---|---:|
| framework | Stable-Baselines3 2.2.1 |
| batch size | 256 |
| batch per GPU | 1024 |
| PPO epochs | 10 |
| gamma | 1.0 |
| learning rate | 3e-4 constant |
| entropy coefficient | 0.001 |
| inference | CPU |

논문은 SB3의 `n_steps`, 각 stage에 할당한 총 timestep, MLP 폭을 공개하지 않았다. 현재 기본 `n_steps=1024`이며 실제 학습의 stage timestep은 사용자가 반드시 명시하게 했다. 실행마다 이 값들이 `config.json`에 저장된다.

### 2.7 논문 결과와 해석

ParkBench 51개에서 보고한 결과다.

| 방법 | 성공률 | 평균 계획시간 | 거리 | pivot points |
|---|---:|---:|---:|---:|
| 논문 Hybrid A* | 47.1% | 0.42 s | 22.3 m | 3.2 |
| PPO + Curriculum, h=1 | 62.7% | 0.72 s | 21.7 m | 53.4 |
| PPO + Curriculum + Chunking, h=4 | 92.2% | 0.20 s | 19.2 m | 4.3 |

plain PPO와 curriculum 없는 PPO+chunking은 거의 0%라 표에서 제외됐다고 논문이 밝힌다.

주의할 점은 논문의 Hybrid A*가 PythonRobotics 기반이라는 점이다. 우리 튜닝 Hybrid A*의 현재 CARLA 고정 프로토콜 결과인 94/96, 97.917%와 직접 비교할 수 없다. 환경, 차량, 장애물 표현, controller, 성공 판정이 모두 다르다. 논문 표는 재현 sanity check이며 최종 결론은 동일 CARLA 프로토콜의 paired comparison으로 내려야 한다.

## 3. 저자 GitHub 코드 점검 결과

2026-07-30 기준 저자 저장소에는 다음만 있다.

- `rear_in/`: ParkBench rear-in JSON 51개
- `figures/`: 논문 그림
- `utils.py`: JSON 변환과 시각화 보조
- `README.md`, 라이선스 정보

없는 항목은 다음과 같다.

- Gym/SB3 환경
- PPO policy 및 feature extractor
- curriculum start 생성 코드
- action chunk wrapper
- 학습/평가 스크립트
- checkpoint 또는 ONNX

공개 코드 요청 GitHub issue도 열려 있으나 답변이나 추가 release는 아직 없다. 따라서 저자 저장소를 clone하는 것만으로는 학습을 시작할 수 없다.

또한 공개 `utils.py`의 장애물 필터는 `vehicle_x_min`, `vehicle_x_max`, `vehicle_y_min`, `vehicle_y_max`를 모듈 안에서 정의하지 않는다. 이번 로더는 선택한 차량 polygon을 사용해 이 의존성을 제거했다. 공식 JSON 한 개의 실제 필드 구조까지 확인했다.

데이터 라이선스는 CC BY-NC 4.0, 코드 라이선스는 MIT로 표기되어 있다. 상업적 사용 가능성은 데이터 라이선스를 별도로 검토해야 한다.

## 4. 이번에 추가한 구현

| 파일 | 역할 |
|---|---|
| `scripts/ppo_parking_core.py` | dependency-free bicycle 환경, 8 actions, reward, collision, observation, curriculum, chunk wrapper, ParkBench/BEV 변환 |
| `scripts/ppo_parking_model.py` | 논문 구조의 ego-query/obstacle-KV cross-attention 특징 추출기와 SB3 adapter |
| `scripts/train_ppo_constrained_parking.py` | 8-stage SB3 PPO 학습 진입점, checkpoint와 재현 설정 저장 |
| `scripts/ppo_parking_inference.py` | policy rollout을 기존 `[rear_x, y, yaw, direction, steer]` 경로로 변환하는 추론 adapter |
| `config/ppo_constrained_parking_paper.json` | 논문값과 미공개/재현값 명세 |
| `requirements-ppo-parking.txt` | 기존 CUDA PyTorch를 보존하는 추가 학습 의존성 |
| `prepare_and_train_ppo_parking.ps1` | 학습 실행 wrapper |
| `tests/test_ppo_parking_core.py` | 논문 상수, dynamics, reward, chunk 조기 종료, observation, loader, live adapter 테스트 |

핵심 경로 계약은 현행 planner와 동일한 `N x 5`다.

```text
[rear_x_m, rear_y_m, yaw_rad, direction, bicycle_steer_rad]
```

`PPOPlanResult`도 기존 `PlanResult`와 같은 주요 필드를 제공하므로 benchmark와 payload 조립부에서 duck typing할 수 있다.

## 5. 우리 CARLA 추론기에 붙이는 방법

### 5.1 권장 프로세스 경계

현재 환경은 다음처럼 갈린다.

- CARLA 실행기: Python 3.7, PyTorch/ONNX Runtime 없음
- 학습 환경: Python 3.11, PyTorch 2.11 CUDA, RTX 5070 Ti 사용 가능

첫 통합은 Python 3.11 PPO sidecar가 적합하다. CARLA 3.7 프로세스가 ego-frame obstacle points, ego/goal state를 보내고 sidecar가 Nx5 reference path와 진단값을 반환하게 한다. 학습과 검증이 안정된 뒤 ONNX/C++ 또는 Python 3.7용 ONNX Runtime으로 교체한다.

모델 로딩 시간은 계획 latency에서 제외하고 프로세스 시작 비용으로 따로 기록한다. 비교 계획시간은 observation 구성 시작부터 전체 reference path 생성 완료까지로 정의한다. 논문과 맞추는 주 결과는 CPU deterministic inference로 측정하고 GPU 결과는 보조 결과로만 둔다.

### 5.2 현행 live pipeline 매핑

1. `obstacle_mask_from_prediction()`으로 기존과 같은 정적 장애물 mask를 만든다.
2. 기존 reverse parking yaw 선택 결과와 target geometric center를 그대로 쓴다.
3. `scenario_from_bev_mask()`로 metric ego-frame contour point scenario를 만든다.
4. sidecar의 `PPOReferencePathPlanner.plan()`으로 policy를 goal까지 rollout한다.
5. 반환 Nx5 states를 기존 `build_trajectory_records()`로 time-parameterize한다.
6. 기존 collision/path validation을 통과한 경우에만 `trackable=True`로 만든다.
7. 기존 `HybridPathFollower`와 동일한 controller로 실행한다.

PPO는 현행 `create_parking_planner()` 생성자와 구조가 다르므로 기존 Hybrid/HJBA/LA3T 클래스 맵에 억지로 넣지 않는다. `plan_live_cvt_prediction()` 입구에서 PPO 전용 branch를 두고 최종 payload만 공통화하는 편이 안전하다.

논문 충실 비교에서는 Hybrid A* 전용 terminal dock/rescue search를 PPO 경로 뒤에 추가하면 안 된다. 정책 자체가 goal tolerance를 만족해야 성공이다. 반면 time parameterization, collision validator, controller, CARLA 안전 정지는 두 planner가 공유해도 된다.

### 5.3 pre-steer 주의점

행동 6/7은 위치 이동 없이 steering만 바꾼다. Nx5 reference path에는 같은 위치의 연속 state로 남는다. 현행 follower는 direction `0`을 별도 정지 segment로 다루지 않으므로, 첫 CARLA 통합에서는 다음 두 결과를 따로 확인해야 한다.

- kinematic planner-only 결과: pre-steer를 논문 그대로 실행한 결과
- CARLA controller 결과: 경로 곡률을 추종한 결과

pre-steer가 CARLA 성공률에 유의한 영향을 주면 follower에 zero-speed steering-settle record를 지원하거나 policy primitive를 직접 저속 실행하는 adapter가 추가로 필요하다. 이 변경은 Hybrid A* 비교 controller와 충돌할 수 있으므로 별도 ablation으로 둔다.

## 6. 학습 실행 순서

### 6.1 공식 데이터 준비

저장소 옆에 저자 데이터를 받는 예시는 다음과 같다.

```powershell
git clone https://github.com/dqm5rtfg9b-collab/Constrained_Parking_Scenarios.git ..\Constrained_Parking_Scenarios
```

### 6.2 학습 의존성

기존 CUDA PyTorch는 다시 설치하지 않는다.

```powershell
..\.venv-train311\Scripts\python.exe -m pip install -r requirements-ppo-parking.txt
```

### 6.3 smoke test

```powershell
.\prepare_and_train_ppo_parking.ps1 `
  -ParkBenchDir ..\Constrained_Parking_Scenarios\rear_in `
  -VehicleProfile paper `
  -SmokeTest
```

### 6.4 본 학습

논문이 stage timestep을 공개하지 않았으므로 먼저 모든 stage 250k step으로 파이프라인을 검증하고 학습곡선에 따라 늘리는 것을 권장한다. 이 수치는 논문값이 아니다.

```powershell
.\prepare_and_train_ppo_parking.ps1 `
  -ParkBenchDir ..\Constrained_Parking_Scenarios\rear_in `
  -VehicleProfile paper `
  -StepsPerStage "250000"
```

논문 재현 checkpoint와 CARLA 전이 checkpoint를 섞지 않는다.

- `paper`: 논문 형상과 ParkBench 수치 sanity check
- `carla-tesla-model3`: 우리 차량 형상 및 held-out CARLA scenario 전이

RL 분산을 보기 위해 최종 결과는 최소 5개 seed checkpoint를 학습한다. 단일 seed 최고값만 Hybrid A*와 비교하지 않는다.

## 7. 공정한 Hybrid A* 비교 프로토콜

### 7.1 두 단계 평가

1. **planner-only**: 고정된 ego/goal/obstacle snapshot에서 kinematic path를 생성하고 충돌, goal, 길이, pivot, latency를 잰다.
2. **CARLA closed-loop**: 같은 path follower, 차량, sensor/perception snapshot 규칙, 안전 정지, 성공 판정을 사용해 실제 주차를 수행한다.

ParkBench 51개 결과는 논문 재현 sanity check로만 쓴다. 우리 핵심 결론은 기존 고정 96-task CARLA protocol에서 낸다.

### 7.2 데이터 누수 방지

논문은 ParkBench layout을 훈련 환경에도 활용하고 동일 layout의 logged start로 평가한다. 이는 논문 재현에는 맞지만 우리 planner의 일반화 비교에는 충분하지 않다.

CARLA용 dataset은 공간 단위로 나눈다.

- train: 주차장/slot layout/장애물 배치 seed 묶음
- validation: checkpoint와 학습시간 선택 전용
- test: 기존 96-task 고정 protocol, 학습과 hyperparameter 선택에서 완전 격리

동일 slot의 시작 pose만 달리해 train/test로 나누는 것은 금지한다. test 결과를 보고 reward, stage timestep, observation horizon을 조정하면 test를 새 seed 세트로 교체한다.

### 7.3 고정할 조건

- 동일 Tesla geometry와 collision margin
- 동일 obstacle mask snapshot과 goal pose
- 동일 CPU 및 thread 조건의 계획시간 주 결과
- 동일 controller 및 속도 제한
- 동일 성공 tolerance, collision, out-of-bound 정의
- 동일 planning timeout 또는 timeout 별도 보고
- pedestrian/Q gate는 두 방법 모두 끄거나 같은 replay로 고정
- deterministic PPO action
- 계획 전 warm-up 횟수 동일

### 7.4 반드시 보고할 지표

- planner success rate
- CARLA closed-loop success rate
- collision rate, out-of-bound rate
- goal position/yaw error
- planning latency mean, median, p95
- path length
- pivot/gear-switch count
- min clearance
- steering total variation 및 controller tracking error
- PPO primitive step 수와 policy call 수
- 실패 원인별 개수

성공 episode 조건부 평균만 보고하지 말고 전체 task 기준 실패율과 함께 보고한다. 각 task에 대해 Hybrid A*와 PPO를 paired sample로 구성하고 성공률 차이의 confidence interval을 낸다.

### 7.5 필수 ablation

- PPO + Curriculum, `h=1`
- PPO + Curriculum + Action Chunking, `h=4`
- tuned Hybrid A*

추가 권장 항목은 paper geometry와 Tesla geometry, CPU와 GPU, ParkBench와 held-out CARLA의 교차 비교다.

## 8. 완료 조건과 남은 작업

현재 완료:

- 논문/공식 저장소 조사
- 논문 상수와 action chunking 구현
- 8-stage curriculum 재현기
- attention policy feature extractor
- SB3 PPO 학습 entry point
- 공식 JSON 호환 loader
- live BEV mask/goal을 policy scenario로 바꾸는 adapter
- Nx5 reference path 추론 adapter
- Python 3.7 compile, Python 3.11 unit/model test

다음 구현 단계:

1. 학습 의존성 설치와 공식 ParkBench 데이터 checkout
2. stage 1 smoke 학습 및 checkpoint load test
3. 5-seed paper-profile 학습과 51-case 재현 평가기
4. CARLA train/validation scenario export 형식과 split manifest 확정
5. Tesla-profile 전이 학습
6. Python 3.11 sidecar transport와 timeout/fallback 구현
7. 기존 96-task benchmark에 `ppo_curriculum_chunk4` 옵션 추가
8. Hybrid A*와 paired regression 실행

PPO checkpoint가 아직 없으므로 현재 단계에서 성능 우위나 CARLA 성공률을 주장할 수 없다. 다음 의사결정 지점은 **공식 ParkBench smoke 학습을 먼저 통과시킨 뒤 CARLA 데이터 split을 고정하는 것**이다.
