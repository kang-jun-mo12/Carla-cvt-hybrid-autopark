# 최신 통합 추론기 사양 (2026-07-28)

## 1. 현재 구성

현재 라이브 추론기는 다음 네 계층을 한 프로세스 흐름으로 연결한다.

```text
전·후·좌·우 RGB 4장
  -> CAA-grid CVT Model 5
  -> 주차 슬롯·차량 ego-BEV

128채널 Semantic LiDAR
  -> 정적·차량 내부 점유 계층
  -> 보행자 actor ID 분리와 프레임 간 추적
  -> 위치·속도·진행 방향·TTC

CVT + LiDAR BEV
  -> 선택 슬롯 목표 pose
  -> Hybrid A* + terminal reverse dock
  -> 시간 매개화 경로

기존 경로 추종 명령 + Q-learning stop gate
  -> CARLA VehicleControl
```

CVT 입력은 4개 RGB이며 Semantic LiDAR는 CVT 신경망 입력이 아니다. LiDAR는 CVT 출력 이후의 내부 점유와 보행자 추적 계층으로 사용한다. 화면에는 CVT 차량과 LiDAR 보행자만 표시한다.

## 2. 센서 사양

| 센서 | 현재 설정 |
|---|---|
| RGB | 전·후·좌·우 4개, 각각 400×300, FOV 100° |
| Semantic LiDAR | 128채널, 36m, 1,280,000 points/s |
| LiDAR 주기 | 20Hz, sensor tick 0.05초 |
| LiDAR 수직 FOV | -50°~8° |
| LiDAR 수평 FOV | 360° |
| BEV 범위 | ego 기준 x/y 각각 -10m~10m |
| BEV 해상도 | 0.1m/pixel |

CARLA는 synchronous mode와 0.05초 fixed delta로 실행한다. 동일 frame ID의 카메라와 LiDAR를 묶어 추론과 로그에 사용한다.

## 3. 주차 인식과 경로 생성

라이브 CVT는 Model 5 EfficientNet-V2-L epoch 22 체크포인트로 고정한다. 4개 카메라 특징을 cross-view attention으로 결합해 주차 슬롯과 차량 폴리곤을 ego-BEV에 출력한다. 다른 체크포인트를 넘기는 실행 인자와 런타임 모델 전환 키는 제공하지 않는다.

사용자가 BEV의 초록 슬롯을 선택하면 차량 제원과 LiDAR 점유를 반영한 Hybrid A*가 경로를 만든다. 최종 구간에는 슬롯 중심을 향한 직선 후진 terminal dock을 붙이고, 곡률·기어 전환·가감속 한계를 반영해 시간 매개화한다.

최종 완료는 단순히 마지막 waypoint 근처에 도달했다고 즉시 선언하지 않는다. rear-axle 기준 위치, CARLA actor 기준 종·횡오차, yaw와 저속 조건을 검사하고 8 tick 연속 만족해야 완료한다. 실제 주차 실행의 wall-clock timeout은 제거되어 마지막 정렬 전에 조기 종료하지 않는다.

## 4. 보행자 위치·방향 추정

Semantic LiDAR의 `object_idx`로 같은 보행자의 포인트를 프레임 간 연결한다. 각 객체의 이상치가 적은 포인트 중심을 ego 좌표에서 world 좌표로 바꾼 뒤 다음 식으로 속도를 구한다.

```text
measured_velocity = (current_world_center - previous_world_center) / dt

filtered_velocity
  = 0.45 × measured_velocity
  + 0.55 × previous_velocity
```

차량이 움직여도 정지한 보행자에게 가짜 속도가 생기지 않도록 속도는 world 좌표에서 계산하고, 표시와 정책 입력 직전에 현재 ego 좌표로 되돌린다. 0/0.5/1/2초 위치를 `p(t)=p(0)+v×t`로 예측해 BEV에 선과 점으로 표시한다.

실시간 동적 추적 입력은 보행자만 허용한다. CVT가 인식한 차량은 기존 BEV에 유지하지만 LiDAR 차량은 Q-learning 보행자 트랙과 동적 궤적에 넣지 않는다.

## 5. Q-learning Stop Gate

현재 Q-learning은 우회 경로 또는 조향을 만들지 않는다. 기존 CVT·Hybrid A* 제어를 통과시킬지 정지시킬지만 결정한다.

| 액션 | 의미 | 실제 제어 |
|---|---|---|
| `normal` | 강화학습 개입 없음 | 기존 throttle·steer 유지 |
| `stop` | 정지 게이트 | throttle 0, brake 1.0, 기존 steer 유지 |

81차원 연속 관측에서 안전 관련 8개 축을 구간화한다.

```text
TTC 4 × 종방향 거리 4 × 횡방향 위치 5 × 움직임 4
× ego 속도 3 × 전진/후진 2 × 여유 거리 3 × 트랙 수 3
= 17,280 states

17,280 states × 2 actions = 34,560 Q values
```

CARLA 추론에서는 epsilon이 0이며 매 LiDAR 갱신마다 `argmax Q(state, action)`을 사용한다. Q 값은 CARLA 주행 중 갱신하지 않는다.

### 학습 설정과 결과

| 항목 | 값 |
|---|---:|
| 전문가 선학습 | 50,000 steps |
| epsilon-greedy 본 학습 | 250,000 steps |
| alpha / gamma | 0.12 / 0.99 |
| epsilon | 1.0 → 0.03, 첫 80%에서 감소 |
| 위험 정지 재현율 | 99.91% |
| 안전 상태 normal 비율 | 92.60% |
| stop-gate 정확도 | 96.62% |
| 합성 환경 성공 / 충돌 / timeout | 62.8% / 6.0% / 31.2% |

미방문 상태는 0 동률 때문에 무조건 `normal`이 되지 않도록 작은 Q prior 0.05를 갖는다. TTC 3초 이하 또는 진행 통로의 근접 보행자 상태는 `stop`, 안전 상태는 `normal` 쪽에 prior를 둔다. 방문한 상태의 실제 Q 값은 학습 보상으로 갱신된다.

상세한 상태 구간, 리워드, 업데이트 식, 체크포인트 메타데이터는 [Q-learning Stop Gate 문서](Q_LEARNING_STOP_GATE_KR.md)에 기록했다.

## 6. 실행

CARLA Town05 서버와 CVT worker가 준비된 상태에서 다음처럼 실행한다.

```powershell
.\start_latest.ps1
```

별도 규칙 기반 TTC·근접 보행자 safety shield는 제거했다. TTC와 최근접 거리는 Q 상태와 화면·로그용 지표로만 사용되며, 유효한 Q 출력에서는 `normal` 또는 `stop` 결정만 차량 제어에 반영된다.

기본 체크포인트:

```text
checkpoints/dynamic_avoidance_qlearning_stop_gate/best.npz
```

동적 장애물 정책은 Q-learning으로 고정된다. Q 체크포인트가 없으면 추론기 시작을 중단하고, 실행 중 Q 액션이 누락되거나 `normal/stop` 형식이 아니면 브레이크 1.0의 fail-closed 정지를 적용한다. 별도 정책 워커, 규칙 정책 fallback, 정책 전환 키는 사용하지 않는다.

## 7. 조작

| 입력 | 기능 |
|---|---|
| `R` | CVT + LiDAR 동기 추론 |
| BEV 초록 슬롯 클릭 | 해당 슬롯 자동주차 시작 |
| 우클릭 | 가로 방향 ±2m 왕복 보행자 생성 |
| `Alt`+우클릭 | 정지 보행자 생성 |
| 휠 클릭 | 정지 보행자 생성 |
| `Ctrl`+우클릭 | 가까운 클릭 생성 객체 삭제 |
| `W/S/A/D/Space` | 수동 제어 및 자동주차 해제 |

HUD의 `q=normal` 또는 `q=stop`으로 Q 선택을 확인한다. `DYN qlearning STOP`은 Q-table의 stop이 실제 브레이크 명령으로 적용됐다는 뜻이다.

## 8. 주요 로그

- `autopark_control_log.csv`: 경로 추종, Q 상태·액션·값, speed scale, Q stop/fail-closed 상태와 brake
- `dynamic_obstacle_log.csv`: LiDAR frame, 보행자 트랙 ID·위치·속도·방향, tag 보정 수
- `inference_log.csv`: CVT 슬롯·차량 결과와 LiDAR 융합 통계
- `parking_benchmark_episodes.csv`: 목표 pose, 최종 오차, 충돌, 완료 시간

## 9. 한계

- Q-learning은 `normal/stop`만 선택하므로 보행자를 우회할 수 없다.
- 일정 속도 예측이므로 보행자의 급가속과 방향 전환 의도를 예측하지 않는다.
- Q 결과는 합성 보행자 환경에서 학습했으며 CARLA 실차 안전 인증이 아니다.
- 정지 보행자가 계속 경로를 막고 Q가 `stop`을 유지하면 차량도 정지한 채 진행되지 않는다.
- Semantic LiDAR의 actor ID와 tag는 시뮬레이터 메타데이터지만 속도는 actor GT velocity가 아니라 LiDAR 중심점 이동으로 추정한다.

## 10. 구현 파일

| 파일 | 역할 |
|---|---|
| `scripts/run_caa_grid_cvt_parking_inference.py` | Model 5 센서 동기화, Q 정책 적용, 로그, CARLA 제어 |
| `scripts/dynamic_obstacle_avoidance.py` | 보행자 추적, 속도·방향·TTC, 제어 결합 |
| `scripts/dynamic_avoidance_qlearning.py` | 상태 이산화, 2액션 Q-table, prior, 저장·로드 |
| `scripts/train_dynamic_avoidance_qlearning.py` | 리워드 shaping, epsilon-greedy 학습·평가 |
| `scripts/dynamic_avoidance_training_env.py` | 빠른 합성 보행자 주차 환경 |
| `scripts/live_cvt_hybrid_astar.py` | CVT·LiDAR 융합과 Hybrid A* 경로 생성 |
| `scripts/carla_hybrid_path_follower.py` | 시간 경로 추종과 정밀 최종 정렬 |
