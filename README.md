# CARLA Model 5 CVT + Q-learning 자동주차

CARLA `Town05` 주차장에서 전·후·좌·우 카메라로 빈 주차칸과 차량을 찾고, 사용자가 고른 주차칸까지 Hybrid A* 경로를 만들어 자동으로 주차하는 프로젝트입니다. 주차 도중에는 Semantic LiDAR로 보행자를 매 프레임 추적하고, tabular Q-learning이 기존 주차 제어를 계속 통과시킬지 즉시 정지시킬지를 결정합니다.

현재 공개 추론기는 **CVT Model 5 하나**와 **Q-learning `normal/stop` 정책 하나**만 사용합니다. 예전 모델 선택 기능, 다중 행동 Q-learning, 규칙 기반 TTC safety shield는 현재 추론 경로에 없습니다.

![현재 Model 5 + Hybrid A* + Q-learning STOP 실제 실행 화면](docs/assets/live_qlearning_stop_gate.png)

> 2026-07-28 실제 추론기에서 직접 저장한 화면입니다. 뒤 카메라의 보행자가 BEV에 자홍색으로 표시되고, 이동 방향은 주황색 화살표로 예측됩니다. 경로 추종 중 Q-table이 `stop`을 선택해 HUD에 `DYN qlearning STOP`이 표시된 순간입니다.

## 이 프로젝트가 하는 일

| 단계 | 입력 | 결과 |
|---|---|---|
| 주차 공간 인식 | RGB 카메라 4개 | Model 5가 주차칸과 차량을 ego-BEV 폴리곤으로 출력 |
| 목표 선택 | 사용자가 초록색 빈 주차칸 클릭 | 주차칸 중심과 최종 차량 방향 결정 |
| 경로 계획 | 선택 주차칸, 차량 제원, 내부 LiDAR 점유 | Hybrid A*가 전진·후진 경로와 최종 후진 진입 구간 생성 |
| 경로 추종 | 현재 차량 자세와 시간 경로 | 조향, 가속, 브레이크 기본 명령 생성 |
| 보행자 추적 | 128채널 Semantic LiDAR | 보행자 위치·속도·이동 방향·TTC 추정 |
| 동적 정지 판단 | 보행자 상태와 기본 주차 명령 | Q-learning이 `normal` 또는 `stop` 선택 |
| 차량 제어 | 기본 명령 + Q stop gate | `normal`은 그대로 진행, `stop`은 `throttle=0`, `brake=1.0` |

사용자 입장에서의 동작은 간단합니다.

1. 추론기를 실행하고 `R`을 누릅니다.
2. Model 5가 4개 카메라를 읽어 빈 주차칸을 초록색으로 표시합니다.
3. 원하는 초록 주차칸을 클릭합니다.
4. Hybrid A*가 차량 크기와 장애물 점유를 확인해 주차 경로를 만듭니다.
5. 차량이 경로를 따라 전진·후진하며 슬롯 안으로 들어갑니다.
6. 매 LiDAR 프레임마다 보행자를 추적하고 Q-table을 조회합니다.
7. Q가 `stop`을 선택하면 즉시 완전 제동하고, 다시 `normal` 상태가 되면 기존 주차 제어를 이어갑니다.

## 전체 파이프라인

```mermaid
flowchart LR
    CAM["전·후·좌·우 RGB<br/>4 × 400×300"] --> CVT["CVT Model 5<br/>EfficientNet-V2-L"]
    CVT --> BEV["주차칸·차량<br/>ego-BEV"]
    BEV --> CLICK["사용자가<br/>빈 슬롯 선택"]

    LIDAR["128채널<br/>Semantic LiDAR"] --> OCC["정적·차량<br/>내부 점유"]
    CLICK --> PLAN["Hybrid A*<br/>+ 최종 후진 진입"]
    OCC --> PLAN
    PLAN --> FOLLOW["시간 경로 추종<br/>기본 차량 제어"]

    LIDAR --> PED["보행자 분리·추적<br/>위치·속도·방향"]
    PED --> STATE["TTC·거리 등<br/>17,280개 상태"]
    STATE --> Q["Q-table<br/>normal / stop"]

    FOLLOW --> GATE["Q stop gate"]
    Q --> GATE
    GATE --> CONTROL["CARLA<br/>VehicleControl"]
```

여기서 중요한 점은 다음 세 가지입니다.

- Model 5의 신경망 입력은 **RGB 카메라 4개뿐**입니다. LiDAR를 CVT 입력에 섞지 않습니다.
- CVT가 찾은 차량은 계속 BEV에 표시합니다. LiDAR가 본 차량과 정적 물체는 경로 충돌 검사에는 쓰지만 동적 화면 레이어에는 표시하지 않습니다.
- TTC와 최근접 거리는 Q 상태와 HUD를 만드는 값입니다. 별도 규칙이 Q 결정을 덮어쓰지 않습니다.

## 실제 화면 읽는 법

### 1. Model 5가 주차칸을 찾은 직후

![현재 Model 5의 4카메라 입력과 주차칸·차량 BEV](docs/assets/live_model5_inference_overview.png)

왼쪽은 현재 차량의 전·후·좌·우 카메라이고, 오른쪽은 차량 중심 BEV입니다. 이 화면에서 사용자가 초록 주차칸 하나를 클릭하면 자동주차가 시작됩니다.

| 화면 요소 | 의미 |
|---|---|
| 초록 폴리곤 | Model 5가 찾은 비어 있는 주차칸 |
| 빨간 폴리곤 | Model 5가 찾은 차량 |
| 노란 차량 | 현재 ego 차량 |
| 청록·주황 경로 | 전진·후진 구간을 포함한 주차 경로 |
| 자홍색 점·궤적 | LiDAR로 추적한 보행자의 현재·예측 위치 |
| 주황색 화살표 | 프레임 간 LiDAR 중심점으로 추정한 보행자 이동 방향 |
| `q=normal` / `q=stop` | 현재 상태에서 Q 값이 더 큰 행동 |

### 2. 경로가 만들어지는 방식

![8채널 BEV를 사용한 Hybrid A* 경로 생성 예시](docs/assets/hybrid_astar_parking_path.png)

Hybrid A*는 점 하나만 움직이는 것이 아니라 Tesla Model 3의 길이, 폭, wheelbase, 최대 조향각을 반영한 차량 몸체로 충돌을 검사합니다. 경로 끝에는 주차칸 중심으로 곧게 후진하는 terminal dock을 붙입니다. 실행 중에는 경로를 현재 ego 좌표로 다시 투영하고 `TRACK → INSERT → ALIGN → STOP` 순서로 정밀하게 마무리합니다.

주차 완료는 마지막 점에 가까워졌다는 이유로 바로 선언하지 않습니다. 위치·종방향·횡방향·yaw·저속 조건을 8 tick 연속 만족해야 종료하며, 실제 조향이 시작된 뒤의 wall-clock 시간 제한은 제거되어 마지막 정렬 전에 강제로 끝나지 않습니다.

## 어떻게 구현했나

### 카메라와 Model 5

| 항목 | 현재 사양 |
|---|---|
| 카메라 | `front`, `rear`, `left`, `right` RGB 4개 |
| 해상도 / FOV | 카메라별 `400×300`, `100°` |
| 모델 | Model 5, EfficientNet-V2-L, best epoch 22 |
| 학습 입력 | 51,376 samples |
| 검증 입력 | 2,160 samples |
| BEV 범위 | ego 기준 x/y 각각 `-10~10m` |
| BEV 해상도 | `200×200`, `0.1m/pixel` |
| 출력 클래스 | `parking`, `vehicle` |

4개 카메라 특징에 카메라 위치와 ray geometry를 붙이고 cross-view attention으로 `16×16` BEV query를 만듭니다. 이후 segmentation, center, polygon head가 주차칸과 차량의 metric polygon을 출력합니다. 라이브 worker는 Python 3.11/CUDA에서 Model 5를 실행하고 CARLA 제어 프로세스는 Python 3.7에서 센서·차량을 관리합니다.

### Semantic LiDAR와 보행자 방향

| 항목 | 현재 사양 |
|---|---|
| 채널 / 범위 | 128채널, 36m |
| 포인트 | 1,280,000 points/s |
| 주기 | 20Hz (`sensor_tick=0.05s`) |
| 수평 / 수직 FOV | 360° / -50°~8° |

Semantic LiDAR의 `object_idx`와 semantic tag로 같은 보행자의 포인트를 묶습니다. 속도는 CARLA actor의 GT velocity를 그대로 읽지 않고, 연속 프레임의 LiDAR 포인트 중심이 world 좌표에서 얼마나 움직였는지로 계산합니다.

```text
측정 속도 = (현재 world 중심 - 이전 world 중심) / dt

필터 속도 = 0.45 × 측정 속도 + 0.55 × 이전 속도
```

world 좌표에서 속도를 계산하기 때문에 ego 차량이 움직여도 정지 보행자에게 가짜 속도가 생기는 것을 줄일 수 있습니다. 현재 위치와 속도로 0, 0.5, 1, 2초 뒤 위치를 예측하고 BEV에 점·선·화살표로 표시합니다.

Semantic tag와 actor ID는 CARLA 시뮬레이터 메타데이터입니다. 따라서 이 부분은 실제 센서용 point-cloud detector가 아니라 CARLA에서 동적 제어 구조를 검증하기 위한 구현입니다.

### Q-learning Stop Gate

현재 Q-learning은 우회 경로와 조향을 만들지 않습니다. 기존 Hybrid A* 제어를 통과시키거나 완전히 멈추게 하는 두 행동만 갖습니다.

| 행동 | 뜻 | 차량에 적용되는 제어 |
|---|---|---|
| `normal` | 강화학습이 개입하지 않음 | 기존 throttle·steer·brake 유지 |
| `stop` | 정지 게이트 닫힘 | `throttle=0`, `brake=1.0`, 기존 steer 유지 |

`17,280개 상태`는 차량 주변을 17,280개 좌표 칸으로 나눈 뜻이 아닙니다. TTC, 진행 방향 거리, 횡방향 위치와 움직임, ego 속도, 전진/후진, 여유 거리, 보행자 수를 구간화해 만든 **17,280가지 상황 조합**입니다.

```text
TTC 4 × 진행 거리 4 × 횡 위치 5 × 횡 움직임 4
× ego 속도 3 × 전진/후진 2 × 여유 거리 3 × 트랙 수 3
= 17,280 states

17,280 states × 2 actions = 34,560 Q values
```

학습 중에는 epsilon-greedy로 `normal/stop`을 탐색하고 다음 식으로 Q 값을 갱신했습니다.

```text
target = reward + gamma × max Q(next_state)
Q(state, action) ← Q(state, action)
                 + alpha × (target - Q(state, action))
```

| 학습 항목 | 값 |
|---|---:|
| 전문가 선학습 | 50,000 steps |
| epsilon-greedy 본 학습 | 250,000 steps |
| `alpha` / `gamma` | 0.12 / 0.99 |
| epsilon | 1.0 → 0.03, 첫 80%에서 감소 |
| 실제 CARLA 추론 | epsilon 0, `argmax Q(state)` |

핵심 보상은 위험한데 `stop`하면 `+8`, 위험한데 `normal`이면 `-18`, 안전한데 계속 `stop`하면 `-1`, 안전하게 `normal`이면 `+0.15`입니다. 그래서 무조건 멈추는 정책과 위험을 무시하는 정책을 모두 감점합니다. 자세한 상태 구간과 보상은 [Q-learning Stop Gate 문서](docs/Q_LEARNING_STOP_GATE_KR.md)에 정리되어 있습니다.

Q 체크포인트가 없으면 추론기 시작을 중단합니다. 실행 중 Q 출력이 두 액션 형식과 다르면 다른 정책으로 바꾸지 않고 `brake=1.0`의 fail-closed 정지를 적용합니다.

## 학습 데이터

![실제 수집 샘플의 4카메라 입력과 검사용 LiDAR BEV](docs/assets/training_sample_4cam_lidar_bev.png)

Model 5 데이터는 CARLA `Town05`에서 직접 수집했습니다. 한 sample에는 동일 frame ID의 카메라 4장, ego 자세와 제어, 날씨, calibration, 주차칸·차량 polygon label이 들어갑니다. label은 CARLA actor와 검증된 주차장 geometry를 ego 좌표로 변환해 생성합니다.

위 이미지의 LiDAR BEV는 수집·정합 검사용입니다. Model 5 신경망에는 위쪽 RGB 4장만 입력되며, 라이브 Semantic LiDAR는 별도 보행자 추적과 경로 점유 계층에서 사용됩니다.

| 데이터 구성 | sample 수 |
|---|---:|
| 전체 유효 sample | 53,536 |
| train | 51,376 |
| validation | 2,160 |

Clear, Cloudy, Wet, Rain과 Noon, Sunset, Night 조합을 포함하며 검증 split은 12개 날씨에 각 180장씩 균형을 맞췄습니다.

## 잘 구현됐는지 어떻게 확인했나

### 고정 주차 벤치마크

![한 목표 슬롯을 평가하는 6개 시작 자세](docs/assets/benchmark_six_start_poses.png)

16개 목표 주차칸을 각각 6개 시작 자세에서 평가해 총 96 episode를 실행했습니다.

| 지표 | 결과 |
|---|---:|
| End-to-end TSR | **97.917% (94/96)** |
| CVT가 목표를 검출해 planner가 실행된 경우 | **100% (94/94)** |
| Collision / Outbound | **0 / 0** |
| APE / AOE | **0.448m / 1.066°** |
| 평균 주차 시간 APT | **27.029s** |
| 평균 CVT 추론 시간 AIT | **0.067s** |

실패 2회는 경로 추종 실패나 충돌이 아니라 Model 5가 목표 주차칸을 찾지 못한 `target_detection_failure`였습니다. 이 96회 평가는 고정 차량 환경의 주차 성능이며, 움직이는 보행자 Q-learning 성능과는 분리해서 봐야 합니다. 원본 결과와 조건은 [Model 5 고정 96회 결과](docs/results/MODEL5_EPOCH22_TSR_PRIORITY_CORE96_20260721.md)에 있습니다.

### Q-learning 합성 환경 평가

| 지표 | 결과 |
|---|---:|
| 위험 상태 정지 재현율 | **99.91%** |
| 안전 상태 `normal` 비율 | **92.60%** |
| stop-gate 정확도 | **96.62%** |
| 성공 / 충돌 / timeout | **62.8% / 6.0% / 31.2%** |
| 방문한 상태 | 1,807 / 17,280 |

이 결과는 보행자 전용 합성 학습 환경의 500 episode 평가입니다. 우회 액션이 없어 보행자가 계속 경로를 막으면 안전하게 멈춘 채 timeout이 될 수 있습니다. 실제 실행 화면과 영상은 CARLA 통합이 작동한다는 사례이고, 위 합성 수치를 CARLA 안전 성능으로 그대로 해석하면 안 됩니다.

### 자동 테스트와 로그

- 2026-07-28 기준 현재 공개 구성의 추론·LiDAR·planner·Q-learning 테스트 **80개 통과**
- `inference_log.csv`: Model 5 주차칸·차량 결과와 LiDAR 동기 통계
- `autopark_control_log.csv`: 경로 오차, 조향·가감속, Q 상태·액션·값, 실제 stop gate
- `dynamic_obstacle_log.csv`: 보행자 ID, 위치, 속도, 이동 방향
- `parking_benchmark_episodes.csv`: 목표 자세, 최종 오차, 충돌, 완료 시간

## 실제 데모 영상

2026-07-28에 녹화한 원본 6개 영상은 Git 저장소 용량을 늘리지 않도록 [GitHub Release](https://github.com/kang-jun-mo12/Carla-cvt-hybrid-autopark/releases/tag/demo-2026-07-28)에 올렸습니다.

| 길이 | 영상에서 확인할 내용 | 링크 |
|---:|---|---|
| 00:48 | 일반 주차: Model 5 슬롯 선택부터 경로 추종과 완료까지 | [영상 보기 (91.56MB)](https://github.com/kang-jun-mo12/Carla-cvt-hybrid-autopark/releases/download/demo-2026-07-28/Desktop.2026.07.28.-.13.15.05.01.mp4) |
| 01:00 | 움직이는 보행자를 추가한 뒤 주차 | [영상 보기 (115.00MB)](https://github.com/kang-jun-mo12/Carla-cvt-hybrid-autopark/releases/download/demo-2026-07-28/Desktop.2026.07.28.-.13.17.14.02.mp4) |
| 01:05 | 날씨가 바뀔 때 Model 5 CVT 출력 확인 | [영상 보기 (125.15MB)](https://github.com/kang-jun-mo12/Carla-cvt-hybrid-autopark/releases/download/demo-2026-07-28/Desktop.2026.07.28.-.13.19.25.04.mp4) |
| 00:36 | 악천후와 움직이는 보행자가 함께 있는 주차 | [영상 보기 (72.41MB)](https://github.com/kang-jun-mo12/Carla-cvt-hybrid-autopark/releases/download/demo-2026-07-28/Desktop.2026.07.28.-.13.22.05.06.mp4) |
| 00:45 | 평행주차 | [영상 보기 (86.77MB)](https://github.com/kang-jun-mo12/Carla-cvt-hybrid-autopark/releases/download/demo-2026-07-28/Desktop.2026.07.28.-.13.31.41.07.mp4) |
| 00:30 | 전진 구간으로 시작하는 주차 | [영상 보기 (58.85MB)](https://github.com/kang-jun-mo12/Carla-cvt-hybrid-autopark/releases/download/demo-2026-07-28/Desktop.2026.07.28.-.13.58.27.08.mp4) |

## 실행 방법

### 환경

- Windows 10/11
- CARLA 0.9.15 WindowsNoEditor
- CARLA 제어: Python 3.7
- Model 5 worker: Python 3.11, PyTorch, torchvision, CUDA
- 검증 맵: `Town05`
- ego 차량: `vehicle.tesla.model3`

CARLA와 worker Python이 저장소 밖에 있으면 환경 변수를 지정합니다.

```powershell
$env:CARLA_ROOT = 'D:\CARLA_0.9.15'
$env:CARLA_PYTHON_EXE = 'D:\CARLA_0.9.15\.python370\python.exe'
$env:CVT_WORKER_PYTHON = 'D:\venvs\cvt311\Scripts\python.exe'
```

의존성을 각 Python 환경에 설치합니다.

```powershell
.\.python370\python.exe -m pip install -r requirements-carla370.txt
.\.venv-train311\Scripts\python.exe -m pip install -r requirements-worker.txt
```

CARLA 서버가 포트 2000에서 실행 중인 상태에서 다음 명령을 실행합니다.

```powershell
powershell.exe -ExecutionPolicy Bypass -File .\start_latest.ps1
```

`start_latest.ps1`와 `start_model5.ps1`는 모두 Model 5만 실행합니다. `start_latest.ps1 --no-load-world`처럼 뒤에 적은 추가 인자는 추론기로 그대로 전달됩니다.

### 체크포인트

Model 5 가중치는 GitHub 일반 파일 크기 제한 때문에 저장소에 포함하지 않습니다. 아래 위치에 별도로 배치해야 합니다.

```text
checkpoints/caa_grid_cvt_parking_v2l_resnet_polygiou_combined_full_stage3_20260719/best.pt
```

```text
bytes   758035353
sha256  B05B83B66CBB268011A4E704FA2FA9E79BFA85D41A47FCCB14C87F06DCBEC33A
epoch   22
```

Q-table은 작기 때문에 저장소에 포함되어 있습니다.

```text
checkpoints/dynamic_avoidance_qlearning_stop_gate/best.npz
```

자세한 배치 방법은 [checkpoints/README.md](checkpoints/README.md)를 참고하세요.

## 조작법

### 메인 추론 창

| 입력 | 기능 |
|---|---|
| `R` | 차량 정지 후 Model 5 + LiDAR 동기 추론 |
| BEV 초록 슬롯 클릭 | 해당 주차칸으로 자동주차 시작 |
| `L` | Semantic LiDAR 켜기/끄기 |
| `P` | 추론 snapshot 저장 |
| `C` / `Shift+C` | 다음 / 이전 날씨 |
| `W/S/A/D/Space` | 수동 제어, 자동주차 해제 |
| `Esc` | 종료 |

### Top-down 창

| 입력 | 생성 또는 삭제 |
|---|---|
| 우클릭 | 화면 가로 방향으로 ±2m 왕복하는 보행자 |
| `Alt`+우클릭 | 정지 보행자 |
| 휠 클릭 | 정지 보행자 |
| `Shift`+우클릭 | 정지 차량 |
| `Alt+Shift`+우클릭 | 콘 |
| `Alt+Ctrl`+우클릭 | 화분 |
| `Ctrl`+우클릭 | 가장 가까운 클릭 생성 객체 삭제 |

## 저장소 구조

```text
scripts/
  run_caa_grid_cvt_parking_inference.py   전체 라이브 추론과 CARLA 제어
  caa_grid_cvt_parking_inference_worker.py Model 5 CUDA worker
  live_cvt_hybrid_astar.py                CVT·LiDAR 융합과 경로 생성
  carla_hybrid_path_follower.py           경로 추종과 최종 정렬
  dynamic_obstacle_avoidance.py           보행자 추적과 Q 제어 결합
  dynamic_avoidance_qlearning.py          상태 이산화와 Q-table
  train_dynamic_avoidance_qlearning.py    Q-learning 학습·평가
  parking_data_collector.py               4카메라 학습 데이터 수집
tests/                                    추론·planner·Q-learning 테스트
docs/                                     상세 설계와 평가 문서
checkpoints/                              모델 설정과 Q-table
start_latest.ps1                          권장 실행 진입점
```

각 실행의 CSV와 snapshot은 `run-logs/caa_grid_cvt_live_<timestamp>/`에 저장됩니다.

## 현재 한계

- Q-learning 행동은 `normal/stop`뿐이므로 보행자를 돌아서 우회하지 못합니다.
- 보행자가 경로를 계속 막으면 차량도 정지 상태를 유지할 수 있습니다.
- 보행자 예측은 일정 속도 모델이므로 급가속과 갑작스러운 방향 전환 의도를 예측하지 않습니다.
- Q-table은 17,280개 상태 중 1,807개를 학습에서 방문했습니다. 미방문 상태와 sim-to-real 차이가 남아 있습니다.
- Semantic LiDAR의 class와 actor ID는 CARLA 메타데이터이므로 실제 차량 적용에는 별도 3D 보행자 검출기가 필요합니다.
- 별도 규칙 기반 safety shield가 없으므로 Q-learning의 오판이 제어에 직접 반영됩니다.
- 이 저장소는 CARLA 연구·검증용이며 실제 차량의 안전 운용을 보장하지 않습니다.

## 상세 문서

- [최신 통합 추론기 사양](docs/LATEST_INFERENCE_SPEC_KR.md)
- [Q-learning 상태·보상·학습·실시간 적용](docs/Q_LEARNING_STOP_GATE_KR.md)
- [CVT·LiDAR·Hybrid A* 전체 구조](docs/CVT_HYBRID_ASTAR_ROLLING_BEV_AUTOPARK_ARCHITECTURE_KR.md)
- [CVT 후처리와 ego 차량 제원](docs/CVT_INFERENCE_POSTPROCESS_EGO_VEHICLE_SPEC_KR.md)
- [CARLA 주차 벤치마크 프로토콜](docs/PARKING_BENCHMARK_KR.md)
- [Model 5 고정 96회 원본 결과](docs/results/MODEL5_EPOCH22_TSR_PRIORITY_CORE96_20260721.md)
