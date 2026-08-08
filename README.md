# CARLA 다중 플래너 자동주차 연구 플랫폼

이 프로젝트는 CARLA `Town05`에서 네 대의 RGB 카메라로 빈 주차칸과 주변 차량을 인식하고, 사용자가 선택한 주차칸까지 경로를 계획해 자동으로 주차하는 연구용 시스템입니다. 같은 인식 결과와 차량 제원 위에서 최적화 기반 플래너와 강화학습 기반 플래너를 바꿔 실행하고 비교할 수 있습니다.

현재 기본 구성은 **CVT Model 5 + 튜닝된 Hybrid A* + 보행자 Q-learning 정지 게이트**입니다. 실행 중에는 숫자키 `1`~`5`로 Hybrid A*, HJBA*, Li-FTHA 반복 OCP, RL-OGM, HOPE를 선택할 수 있습니다.

![Model 5, Hybrid A*, Q-learning STOP이 함께 동작하는 실제 화면](docs/assets/live_qlearning_stop_gate.png)

> 위 이미지는 2026-07-28 실제 CARLA 추론기에서 저장한 화면입니다. 뒤 카메라에 보이는 보행자를 Semantic LiDAR가 추적하고, Q-table이 `stop`을 선택해 `DYN qlearning STOP`이 표시된 순간입니다.

## 먼저 구분해야 하는 세 가지

이 저장소에는 여러 종류의 신경망과 플래너가 함께 들어 있습니다. 다음 세 층을 분리해서 보면 전체 구조를 쉽게 이해할 수 있습니다.

| 층 | 하는 일 | 현재 구현 |
|---|---|---|
| 인식 | 카메라 영상에서 주차칸과 차량을 찾음 | CVT Model 4 또는 Model 5 |
| 주차 경로 계획 | 현재 자세에서 선택한 주차칸까지 갈 경로를 만듦 | 숫자키 `1`~`5`의 다섯 플래너 |
| 실행 안전 | 경로를 추종하고 보행자가 위험하면 정지함 | 폐루프 추종기 + tabular Q-learning stop gate |

특히 이름이 비슷한 다음 항목은 서로 다른 기능입니다.

- **RL-OGM**은 차량의 주차 경로를 만드는 강화학습 플래너이며 숫자키 `4`입니다.
- **HOPE**도 차량의 주차 경로를 만드는 SAC+Reeds–Shepp 플래너이며 숫자키 `5`입니다.
- **Q-learning stop gate**는 경로 플래너가 아닙니다. 선택된 플래너의 조향 명령을 통과시키거나 보행자 앞에서 완전 제동하는 별도 안전 계층입니다.
- **HOPE Original**은 현재 숫자키 `5`가 사용하는 upstream HOPE 기반 구현입니다.
- `scripts/hope_town05`의 **Reference/Enhanced**는 별도 학습과 ablation을 위한 연구 패키지입니다. 숫자키 `5`가 이 패키지를 직접 실행하는 것은 아닙니다.

## 현재 구현 상태 한눈에 보기

### 실시간 CARLA에서 선택하는 플래너

| 키 | 플래너 | 핵심 방식 | 실행 위치 | 추가로 필요한 것 | 현재 용도 |
|---:|---|---|---|---|---|
| `1` | 튜닝된 Hybrid A* | 자전거 모델 탐색 + Dijkstra 휴리스틱 + RS 연결 | CARLA Python 3.7 | 없음 | **기본·권장 모드** |
| `2` | HJBA* | HJI 도달가능성 + 안전집합 + 양방향 A* | CARLA Python 3.7 | 없음 | 논문식 최적화 비교 |
| `3` | Li-FTHA Iterative OCP | FTHA 유도경로 + 두 원 corridor + CasADi/IPOPT | Python 3.11 worker | `casadi` | 반복 최적화 비교 |
| `4` | RL-OGM | 1채널 OGM + Transformer SAC + RS | Python 3.11 worker | RL-OGM 체크포인트 | 강화학습 비교 |
| `5` | HOPE Original | Semantic BEV·LiDAR·Action Mask SAC + RS | Python 3.11 worker | HOPE 체크포인트 | **주력 학습 기반 모드** |

다섯 모드는 CVT로 선택한 동일한 목표 주차칸과 Tesla Model 3 제원을 사용합니다. 다만 내부 관측과 계산 방식은 서로 다릅니다. 예를 들어 HOPE는 CVT 폴리곤과 LiDAR 점유를 다시 HOPE 학습 형식의 semantic BEV, 120-ray LiDAR, Target-5, ActionMask-42로 변환합니다.

### 저장소에는 있지만 숫자키에 연결되지 않은 연구 코드

| 항목 | 위치 | 용도 |
|---|---|---|
| LA3T* | `scripts/advanced_parking_planners.py` | `--parking-planner la3t_star`로만 선택하는 CLI 비교 모드 |
| HOPE Procedural Reference | `scripts/hope_town05` | 공개 HOPE 계산 구조와 Tesla 제원을 맞춘 재현 실험 |
| HOPE Procedural Enhanced | `scripts/hope_town05` | 차량 상태, 사전학습 encoder, safety shield 등을 추가한 ablation |
| PPO + Curriculum + Action Chunking | `scripts/ppo_parking_*` | ParkBench 기반 별도 강화학습 연구 |
| LA3T neural sampler | `scripts/train_la3t_neural_sampler.py` | 학습 기반 sampling prior 연구 |

## 전체 사용 흐름

사용자가 실제로 하는 일은 다음 일곱 단계입니다.

1. CARLA 서버와 추론기를 실행합니다.
2. 숫자키 `1`~`5`로 플래너를 선택합니다.
3. `R`을 눌러 차량을 정지시키고 최신 카메라·LiDAR 프레임을 요청합니다.
4. CVT가 비어 있다고 판단한 초록색 주차칸을 클릭합니다.
5. 선택한 플래너가 경로 또는 짧은 폐루프 행동을 만듭니다.
6. 추종기가 20 Hz로 조향·가속·브레이크 명령을 계산합니다.
7. Semantic LiDAR와 Q-learning stop gate가 보행자 위험을 매 프레임 확인합니다.

```mermaid
flowchart LR
    CAM["4-camera RGB<br/>front · rear · left · right"] --> CVT["CVT Model 4/5"]
    CVT --> SLOT["주차칸·차량<br/>ego-BEV polygon"]
    SLOT --> CLICK["사용자가<br/>목표 슬롯 선택"]

    LIDAR["Semantic LiDAR"] --> OCC["정적 점유·차량·보행자"]
    CLICK --> PLAN["1 Hybrid A* · 2 HJBA* · 3 Li-FTHA<br/>4 RL-OGM · 5 HOPE"]
    OCC --> PLAN
    PLAN --> FOLLOW["20 Hz 폐루프 경로 추종"]

    LIDAR --> TRACK["보행자 분리·추적"]
    TRACK --> Q["Q-table<br/>normal / stop"]
    FOLLOW --> GATE["동적 장애물 stop gate"]
    Q --> GATE
    GATE --> CTRL["CARLA VehicleControl"]
```

## 빠른 시작

### 1. 실행 환경

- Windows 10/11
- CARLA 0.9.15 WindowsNoEditor
- 검증 맵: `Town05`
- ego 차량: `vehicle.tesla.model3`
- CARLA 제어 프로세스: Python 3.7
- CVT·RL·OCP worker: Python 3.11, PyTorch, CUDA

CARLA 0.9.15의 Python API 제약 때문에 한 프로세스로 모든 기능을 실행하지 않습니다. Python 3.7 프로세스가 CARLA 센서와 차량을 제어하고, Python 3.11 worker가 최신 PyTorch와 CasADi가 필요한 계산을 담당합니다.

### 2. 저장소와 HOPE submodule 준비

처음 clone할 때 submodule까지 함께 받는 것을 권장합니다.

```powershell
git clone --recurse-submodules https://github.com/kang-jun-mo12/Carla-cvt-hybrid-autopark.git
cd .\Carla-cvt-hybrid-autopark
```

이미 clone했다면 다음을 한 번 실행합니다.

```powershell
git submodule update --init --recursive
.\setup_hope_tesla.ps1
```

`third_party/HOPE`는 upstream [jiamiya/HOPE](https://github.com/jiamiya/HOPE) 소스를 고정한 submodule입니다. `setup_hope_tesla.ps1`는 [Tesla Model 3·20m BEV·학습 재개 패치](patches/hope_tesla_model3.patch)를 재현 가능하게 적용합니다.

### 3. Python 환경과 의존성

CARLA와 두 Python 실행 파일이 저장소 밖에 있으면 환경 변수를 지정합니다.

```powershell
$env:CARLA_ROOT = 'D:\CARLA_0.9.15'
$env:CARLA_PYTHON_EXE = 'D:\CARLA_0.9.15\.python370\python.exe'
$env:CVT_WORKER_PYTHON = 'D:\venvs\cvt311\Scripts\python.exe'
```

기본 추론 의존성은 각 환경에 나누어 설치합니다.

```powershell
& $env:CARLA_PYTHON_EXE -m pip install -r .\requirements-carla370.txt
& $env:CVT_WORKER_PYTHON -m pip install -r .\requirements-worker.txt
```

학습 환경을 별도로 만들 경우 필요한 목록은 다음과 같습니다.

| 작업 | requirements |
|---|---|
| CVT worker와 Li-FTHA | `requirements-worker.txt` |
| RL-OGM 학습 | `requirements-rl-ogm.txt` |
| HOPE Reference/Enhanced 학습 | `requirements-hope-town05.txt` |
| PPO 주차 학습 | `requirements-ppo-parking.txt` |

### 4. 체크포인트 배치

대용량 신경망 가중치와 학습 로그는 GitHub에 포함하지 않습니다.

| 기능 | 기본 경로 | Git 포함 여부 |
|---|---|---|
| CVT Model 5 | `checkpoints/caa_grid_cvt_parking_v2l_resnet_polygiou_combined_full_stage3_20260719/best.pt` | 별도 배치 |
| CVT Model 4 | `checkpoints/caa_grid_cvt_parking_v2l_resnet_polygiou_newdata_ext4_ubuntu/best.pt` | 별도 배치 |
| Q-learning stop gate | `checkpoints/dynamic_avoidance_qlearning_stop_gate/best.npz` | 포함 |
| HOPE Original | `third_party/HOPE/src/log/exp/hope_original_pygame_tesla_20m_fast_v2_seed42/SAC_best.pt` | 별도 배치 |
| RL-OGM | 사용자가 `--rl-ogm-checkpoint`로 지정 | 별도 배치 |

현재 권장 CVT Model 5 체크포인트는 다음 파일입니다.

```text
epoch     22
val loss  0.043491
bytes     758035353
sha256    B05B83B66CBB268011A4E704FA2FA9E79BFA85D41A47FCCB14C87F06DCBEC33A
```

### 5. CARLA 서버와 추론기 실행

CARLA 서버를 포트 `2000`에서 먼저 실행한 뒤 저장소 루트에서 다음 명령을 사용합니다.

기본 구성인 Model 5 + Hybrid A*로 시작:

```powershell
.\start_latest.ps1
```

`start_latest.ps1`는 Model 5를 **초기 CVT 모델**로 선택합니다. 대기 상태에서 `M`을 누르면 Model 4와 Model 5를 전환할 수 있습니다.

특정 최적화 플래너로 시작:

```powershell
.\start_latest.ps1 --parking-planner hjba_star
.\start_latest.ps1 --parking-planner li_iterative_ocp
```

RL-OGM 체크포인트를 연결해 시작:

```powershell
.\start_latest.ps1 `
  --parking-planner rl_ogm `
  --rl-ogm-checkpoint .\checkpoints\rl_ogm_static\latest.pt
```

HOPE Original 전용 실행기:

```powershell
.\start_hope_cvt_inference.ps1
```

또는 더블클릭용 명령 파일을 사용할 수 있습니다.

```powershell
.\start_hope_cvt_inference.cmd
```

재현 가능한 평균 정책 행동만 사용하려면 다음 옵션을 추가합니다.

```powershell
.\start_hope_cvt_inference.cmd --hope-live-deterministic
```

## 조작법

### 메인 추론 창

| 입력 | 기능 |
|---|---|
| `1` | Hybrid A* 선택 |
| `2` | HJBA* 선택 |
| `3` | Li-FTHA Iterative OCP 선택 |
| `4` | RL-OGM 선택. 체크포인트가 없으면 선택을 거부함 |
| `5` | HOPE Original 선택. 체크포인트가 없으면 선택을 거부함 |
| `M` | 자동주차와 슬롯 선택이 모두 끝난 대기 상태에서 CVT Model 4/5 전환 |
| `R` | 대기 중에는 최신 CVT·LiDAR 추론 시작, 주차 중에는 현재 자동주차 취소 |
| 초록 슬롯 클릭 | 선택한 주차칸으로 계획과 자동주차 시작 |
| `L` | Semantic LiDAR 켜기/끄기. 기존 경로는 취소되므로 다시 `R`을 눌러야 함 |
| `P` | 현재 추론 snapshot 저장 |
| `C` / `Shift+C` | 다음 / 이전 날씨 |
| `W/S/A/D/Space` | 수동 제어로 전환하고 자동주차 취소 |
| `Esc` | 추론기 종료 |

숫자키를 눌러 플래너를 바꾸면 실행 중이던 경로와 HOPE 상태를 안전하게 취소하고 새 모드를 선택합니다. `R`을 누른 뒤 초록색 슬롯을 클릭해야 새 플래너가 실제로 실행됩니다.

### Top-down 장면 편집 창

| 입력 | 생성 또는 삭제 |
|---|---|
| 우클릭 | 화면 가로 방향으로 왕복하는 보행자 |
| `Alt`+우클릭 | 정지 보행자 |
| 휠 클릭 | 정지 보행자 |
| `Shift`+우클릭 | 정지 차량 |
| `Alt+Shift`+우클릭 | 콘 |
| `Alt+Ctrl`+우클릭 | 화분 |
| `Ctrl`+우클릭 | 클릭 위치에서 가장 가까운 사용자가 생성한 객체 삭제 |

## 인식: CVT Model 4/5

### CVT가 출력하는 것

CVT는 전·후·좌·우 RGB 영상을 하나의 ego 중심 bird's-eye view, 즉 차량 위에서 내려다본 좌표계로 바꿉니다. 신경망 입력은 **RGB 카메라 네 장뿐**이며 Semantic LiDAR를 CVT 신경망에 넣지 않습니다.

![현재 Model 5의 4카메라 입력과 주차칸·차량 BEV](docs/assets/live_model5_inference_overview.png)

| 화면 요소 | 의미 |
|---|---|
| 초록 폴리곤 | CVT가 비어 있다고 판단한 주차칸 |
| 빨간 폴리곤 | CVT가 찾은 주변 차량 |
| 노란 차량 | ego 차량 |
| 청록·주황 경로 | 전진·후진 주차 경로 |
| 자홍색 점과 궤적 | Semantic LiDAR로 추적한 보행자의 현재·예측 위치 |

CVT가 찾은 초록색 칸은 “점유 차량이 없는 슬롯 후보”라는 뜻입니다. 실제 플래너를 시작하기 전에는 Tesla 차체가 목표 자세에 들어가는지, CVT·LiDAR 장애물과 충돌하지 않는지를 별도로 확인합니다.

### Model 5 내부 구조

```mermaid
flowchart LR
    RGB["동일 frame RGB 4장<br/>4 × 3 × 300 × 400"] --> BACK["공유 EfficientNet-V2-L<br/>endpoint 3 · 5"]
    CAL["카메라 intrinsic · extrinsic"] --> GEO["ray geometry +<br/>camera embedding"]
    BACK --> ATT["cross-view attention"]
    GEO --> ATT
    QUERY["16 × 16 BEV query"] --> ATT
    ATT --> DENSE["200 × 200<br/>segmentation · center"]
    ATT --> POLY["16 × 16<br/>object · class · corners"]
    DENSE --> OUT["metric parking/vehicle polygons"]
    POLY --> OUT
```

네 카메라에 별도 backbone을 두지 않고 ImageNet으로 사전학습된 EfficientNet-V2-L 가중치를 공유합니다. 각 영상 특징에 카메라 calibration과 시점 정보를 결합하고, `16×16` BEV query가 cross-view attention으로 네 시점에서 필요한 특징을 가져옵니다.

| 출력 head | 예측 내용 | 사용 목적 |
|---|---|---|
| dense head | `200×200` parking/vehicle segmentation과 중심 heatmap | 물체 영역과 중심을 안정적으로 찾음 |
| polygon head | objectness, 클래스, 네 corner offset, corner visibility | 실제 미터 단위 주차칸·차량 폴리곤 복원 |

### Model 5 데이터와 학습 설정

![Model 5 학습 split의 실제 4카메라 입력과 정답 BEV](docs/assets/cvt_model5_actual_training_sample.png)

위 이미지는 설명용 가상 장면이 아니라 학습 manifest의 `train[9202]` 샘플입니다. 왼쪽 네 장이 신경망 입력이고 오른쪽 BEV 폴리곤이 모델이 맞혀야 하는 정답입니다.

| 항목 | 현재 사양 |
|---|---|
| 카메라 | `front`, `rear`, `left`, `right` RGB |
| 카메라별 해상도 / FOV | `400×300` / `100°` |
| backbone | ImageNet pretrained EfficientNet-V2-L, endpoint `3,5` |
| BEV attention | `16×16` query, hidden 264, 6 heads |
| BEV 범위 | ego 기준 x/y 각각 `-10~10m` |
| BEV 해상도 | `200×200`, `0.1m/cell` |
| 전체 / train / validation | 53,536 / 51,376 / 2,160 samples |
| optimizer | AdamW, weight decay `1e-4` |
| learning rate | OneCycle, `1.5e-4 → 3e-4 → 1.5e-5` |
| 안정화 | BF16 AMP, gradient clip `1.0`, early stopping patience 10 |

한 sample은 같은 sensor frame의 네 RGB 이미지, 카메라 calibration, ego 자세, 주차 슬롯 geometry, CARLA 차량 footprint로 만듭니다. world 좌표의 정답을 현재 ego 좌표로 변환한 뒤 `20m×20m` 밖의 물체를 제외하고 dense raster와 detection-grid label을 저장합니다.

현재 Model 5는 epoch 22의 validation loss가 가장 낮았던 체크포인트입니다. validation loss는 모델 선택 지표이고, 실제 주차 성공률은 별도의 CARLA closed-loop benchmark로 측정합니다.

## 공통 실행 계층

### 목표 자세와 점유 지도

사용자가 주차칸을 클릭하면 슬롯 polygon과 최종 차량 자세를 월드 좌표로 고정합니다. 차량이 움직이더라도 목표가 ego 차량과 함께 이동하지 않으며, 각 최신 관측에서 현재 ego 좌표로 다시 투영합니다.

정적 충돌 검사는 다음 정보를 결합합니다.

- CVT가 찾은 차량 polygon
- Semantic LiDAR가 보완한 정적 물체 점유
- Tesla Model 3의 실제 직사각형 차체와 후륜축 기준 운동학
- `20m×20m`, `200×200`, `0.1m/cell` ego 중심 안전 지도

CVT raster 경계는 프레임마다 1~2 cell 흔들릴 수 있어 목표 슬롯 containment에는 `0.20m` 경계 tolerance를 사용합니다. 이 허용값은 슬롯 경계 오검출만 완화하며 실제 차량·LiDAR 장애물 충돌 허용치를 느슨하게 만들지 않습니다.

### 경로 추종과 재계획

플래너가 만든 상태열은 CARLA 추종기가 20 Hz로 실행합니다. 추종기는 현재 위치와 경로 오차를 보고 조향, throttle, brake를 계속 다시 계산하며 `TRACK → INSERT → ALIGN → STOP` 상태로 최종 정렬과 정지를 관리합니다.

HOPE의 짧은 SAC 행동은 0.5초 receding-horizon 구간으로 실행합니다. 충돌 없는 RS suffix가 선택되면 해당 시퀀스를 추종 완료, 이탈, 새 장애물로 인한 무효화 중 하나가 발생할 때까지 유지합니다.

## 플래너 1~5

### 1. 튜닝된 Hybrid A*

현재 프로젝트에서 CARLA 주차 성공률과 추종 안정성을 기준으로 가장 오래 튜닝한 기본 플래너입니다.

1. 상태를 `[rear_x, rear_y, yaw, direction, steer]`로 둡니다.
2. bicycle model로 가능한 전진·후진 motion primitive만 확장합니다.
3. obstacle-aware Dijkstra 휴리스틱과 Reeds–Shepp analytic connection을 사용합니다.
4. 멀거나 막힌 장면에는 topology, clearance, shape-rescue 탐색을 적용합니다.
5. 기어 전환과 급격한 조향을 줄이는 trackability refinement를 수행합니다.
6. 마지막에는 조향이 0인 직선 후진 terminal dock으로 정렬합니다.

따라서 교과서적인 Hybrid A* 그대로가 아니라 실제 CARLA 차량이 따라가기 쉬운 경로와 충분한 clearance를 우선하도록 보강한 버전입니다.

### 2. HJBA*

HJBA*는 Hamilton–Jacobi 도달가능성과 connected-state bidirectional A* 구조를 재현한 비교 플래너입니다.

- `41×41×72` goal-relative 격자에서 위치 `0.5m`, yaw `5°`, 시간 범위 `8초`의 backward reachable tube를 계산하고 캐시합니다.
- Tesla 직사각형과 장애물 cell 사이 signed distance로 안전집합을 만듭니다.
- 안전한 connected state를 최대 20개 샘플링합니다.
- 시작 쪽 forward search와 목표 쪽 backward search를 최대 12개 분기로 병렬 수행합니다.
- 각 확장에서 Reeds–Shepp 연결을 검사하고 가장 짧은 성공 경로를 선택합니다.

자세한 수치해석과 논문 대비 구현 범위는 [HJBA* 논문 재현형 구현](docs/HJBA_PAPER_FAITHFUL_IMPLEMENTATION_KR.md)에 있습니다.

### 3. Li-FTHA Iterative OCP

Li-FTHA는 제한 시간 탐색과 반복 최적화를 결합합니다.

1. 제한 시간 Hybrid A*의 best-so-far와 2D A*를 연결해 FTHA 유도경로를 만듭니다.
2. Tesla 차체를 전·후 두 원으로 덮습니다.
3. 각 원 중심 주변에 충돌 없는 axis-aligned local corridor를 만듭니다.
4. CasADi/IPOPT로 상태, 조향, 가감속, 총 시간을 최적화합니다.
5. 이전 해를 warm start로 사용해 corridor와 OCP를 반복 갱신합니다.
6. 최종 결과를 Tesla 실제 직사각형으로 다시 조밀 충돌 검사합니다.

이 모드는 Python 3.11 worker에서 동작하며 `requirements-worker.txt`의 CasADi가 필요합니다. OCP가 정확한 종점을 직접 최적화하므로 Hybrid A*와 같은 별도 직선 terminal dock을 추가하지 않습니다.

자세한 구현은 [Li-FTHA 반복 OCP 구현](docs/LI_ITERATIVE_OCP_IMPLEMENTATION_KR.md)에 있습니다.

### 4. RL-OGM

RL-OGM은 occupancy grid map을 직접 읽어 짧은 주행 행동을 선택하고, 기하학적으로 연결 가능한 시점에는 Reeds–Shepp으로 목표에 연결하는 SAC 플래너입니다.

| 입력 | 현재 계약 |
|---|---|
| OGM | `1×200×200` uint8, `0=free`, `127=unknown`, `255=occupied` |
| 상태 vector | 목표와 차량 상태를 나타내는 16차원 vector |
| obstacle distance | 120방향 거리 |
| action envelope | 전진·후진 조향 후보의 허용 범위 |

OGM은 작은 CNN으로 `64×64` 네트워크 입력에 맞춰 처리하고, OGM·상태·거리·action envelope 네 modality token을 1-layer Transformer로 결합합니다. Actor는 연속 행동을 출력하고 twin Q head와 target critic을 사용하는 SAC로 학습합니다. 현재 RL-OGM twin critic은 하나의 observation encoder를 공유하고 Q1/Q2 head가 나뉘는 구조입니다.

기본 학습 설정은 batch 128, replay 150,000, transition 10개마다 update 1회, policy delay 2입니다. 초기 RS 연결만으로 끝나는 쉬운 장면과 자세 조정이 필요한 장면을 curriculum으로 섞습니다.

상세 설계와 시나리오 생성은 [RL-OGM 구현 문서](docs/RL_OGM_STATIC_IMPLEMENTATION_KR.md)에 있습니다.

### 5. HOPE Original

숫자키 `5`는 upstream HOPE의 Pygame/Tactics2D 학습 환경과 SAC+RS 구조를 Tesla Model 3 제원에 맞춰 다시 학습한 체크포인트를 사용합니다.

![HOPE Original의 Normal·Complex·Extrem 절차적 주차 장면](docs/assets/hope_original_scenarios_by_difficulty.png)

| 관측 | CARLA 라이브에서 만드는 방법 |
|---|---|
| Semantic RGB BEV | 최신 CVT 차량 polygon과 LiDAR 정적 점유를 HOPE 색 규칙으로 렌더링한 `20m×20m`, `200×200 → 3×64×64` 영상 |
| LiDAR | 같은 geometry에서 ray casting한 120개 정규화 거리, 최대 10m |
| Target-5 | 정규화 목표 거리, bearing cos/sin, 상대 goal yaw cos/sin |
| ActionMask-42 | 전진 21개·후진 21개 조향 후보의 안전 속도 또는 허용 범위 |

CVT 카메라 RGB를 HOPE CNN에 직접 넣지 않습니다. CVT가 출력한 metric polygon과 Semantic LiDAR를 먼저 현재 장면 geometry로 만들고, 여기서 학습 때와 같은 HOPE semantic 관측을 재생성합니다.

HOPE가 활성화된 동안에는 CARLA simulation time `0.5초`마다 다음 폐루프를 반복합니다.

```text
최신 4-camera RGB와 Semantic LiDAR
  → CVT 주차칸·차량 polygon과 정적 점유
  → 현재 ego 중심 HOPE 관측 재생성
  → SAC 행동 또는 충돌 없는 RS suffix 선택
  → 독립 Tesla polygon validator
  → 20 Hz로 0.5초 행동 실행
  → 다음 최신 프레임에서 다시 판단
```

처음 선택한 목표 슬롯은 월드 좌표로 고정하고 매 decision에서 현재 ego 좌표로 다시 투영합니다. 따라서 차량이 이동해도 BEV 중심은 항상 현재 차량이며 목표가 화면 밖의 과거 중심에 고정되지 않습니다.

HOPE의 원본 2D 최종 평가는 Normal `100.00%`, Complex `99.95%`, Extrem `99.85%`였습니다. 이 수치는 원본 2D 시뮬레이터의 SAC+RS 결과이며 CARLA 성공률로 해석하면 안 됩니다.

CARLA 통합 계약과 안전 판정은 [HOPE Original + CARLA CVT 통합 문서](docs/HOPE_ORIGINAL_CARLA_CVT_INTEGRATION_KR.md)에 있습니다.

### 별도 CLI 모드: LA3T*

LA3T*는 숫자키에는 배정하지 않았지만 다음 명령으로 시작할 수 있습니다.

```powershell
.\start_latest.ps1 --parking-planner la3t_star
```

현재 구현은 장애물 기반 corridor prior와 uniform sampling을 섞고, 실제 확장 성공 여부로 sampling 신뢰도를 갱신하는 anytime RRT* 계열입니다. neural sampler 학습 코드는 별도로 보존돼 있습니다.

## 동적 보행자 안전: Q-learning stop gate

Q-learning은 다섯 플래너 위에 공통으로 적용되는 이진 정지 정책입니다. 새로운 우회 경로를 만들지 않고 현재 경로 추종 명령을 진행할지 멈출지만 결정합니다.

| 행동 | 실제 차량 제어 |
|---|---|
| `normal` | 플래너 추종기가 만든 throttle·steer·brake를 그대로 전달 |
| `stop` | `throttle=0`, `brake=1.0`, 현재 조향 유지 |

Semantic LiDAR 사양은 128채널, 36m, 1.28M points/s, 20 Hz, 360°입니다. 프레임 간 같은 보행자 `object_idx`의 world 중심 이동으로 속도를 추정하고 TTC, 진행방향 거리, 횡방향 위치, ego 속도, 전진/후진 등의 값을 구간화합니다.

```text
4 TTC bins × 4 진행거리 bins × 5 횡위치 bins × 4 횡이동 bins
× 3 ego-speed bins × 2 gear bins × 3 clearance bins × 3 track-count bins
= 17,280 states

17,280 states × 2 actions = 34,560 Q values
```

학습은 전문가 정책 50,000 step과 epsilon-greedy 250,000 step으로 구성했고 `alpha=0.12`, `gamma=0.99`, epsilon `1.0→0.03`을 사용했습니다. 실제 CARLA 추론에서는 Q 값을 갱신하지 않고 완전 greedy `argmax Q(state)`만 사용합니다.

이 계층은 보행자가 계속 경로를 막으면 계속 정지할 수 있습니다. 동적 장애물 주위의 새 우회 경로를 만드는 정책은 아닙니다. 상태·보상·실행 계약은 [Q-learning Stop Gate 문서](docs/Q_LEARNING_STOP_GATE_KR.md)에 있습니다.

HOPE 모드에는 Q-table과 별도로 최신 CVT·LiDAR geometry validator와 20 Hz raw LiDAR 긴급 정지도 적용됩니다. Q-learning은 동적 보행자 상황에서 `normal/stop`을 선택하는 학습 계층이고, validator와 긴급 정지는 충돌이 임박한 명령을 실행하지 않는 기하학적 fail-safe입니다.

## 강화학습과 사전학습 코드

이 절의 명령은 실시간 추론기를 켜는 명령이 아니라 새 체크포인트를 만드는 학습 명령입니다.

### HOPE Original Pygame/Tactics2D + Tesla

현재 숫자키 `5`와 가장 직접적으로 대응하는 학습 경로입니다.

```powershell
.\train_hope_original_tesla.ps1
```

기본 설정은 다음과 같습니다.

- 원본 HOPE Tactics2D/Pygame 절차적 `Normal`, `Complex`, `Extrem` 장면
- DLP scenario bank 비활성화: `HOPE_INCLUDE_DLP=0`
- Tesla 길이 `4.7917795m`, 폭 `2.16345m`, wheelbase `3.004647m`
- `20m×20m`, `200×200 → 64×64` BEV
- 12,000개 encoder 사전학습 sample, 20 epoch, batch 256
- SAC 최대 100,000 episode
- direct ego render와 closed-form kinematics 고속 경로

학습 상태 재개 인자와 Pygame 표시 옵션도 launcher에 포함돼 있습니다. 상세 내용은 [HOPE Original Pygame Tesla 문서](docs/HOPE_ORIGINAL_PYGAME_TESLA_KR.md)를 참고하세요.

### HOPE Procedural Reference와 Enhanced

`scripts/hope_town05`라는 디렉터리 이름은 과거 이름입니다. 현재 이 패키지는 Town05 GT route나 DLP bank를 읽지 않고 HOPE식 2D 절차적 장면만 생성합니다.

Reference는 공개 HOPE에 가까운 비교 기준입니다.

```powershell
.\pretrain_and_train_hope_paper.ps1
```

- semantic BEV `64×64`, LiDAR 120, Target-5, ActionMask-42의 네 modality
- 공개 HOPE 4/8-channel CNN과 1-layer 8-head attention
- 완전히 독립적인 Q1/Q2 encoder·action Transformer·head
- replay 10,240, batch 32, transition 10개마다 SAC update 1회
- 단일 환경, 최대 100,000 episode
- 장면 reset에서 RS·Hybrid A*·lattice·RRT 전체경로 인증을 하지 않음

Enhanced는 성능 개선 ablation입니다.

```powershell
.\pretrain_and_train_hope_town05.ps1
```

- 9차원 Markov vehicle state 추가
- semantic autoencoder 사전학습과 초기 encoder 동결·후반 unfreeze
- rate-limited vehicle dynamics와 강화된 safety shield
- prioritized replay, AMP, 최대 8개 환경 worker
- historical intervention auxiliary와 여러 stochastic 후보 비교

Reference와 Enhanced는 같은 절차적 `Normal`, `Complex`, `Extreme` scene family를 사용하지만 네트워크와 학습 계약이 다릅니다. 자세한 차이는 [패키지 내부 README](scripts/hope_town05/README.md)에 있습니다.

### RL-OGM

```powershell
.\prepare_and_train_rl_ogm.ps1
```

기본값은 500,000 environment step, batch 128, 10 transition당 1 update, policy delay 2, scenario worker 최대 8개입니다. `-Resume`, `-ActorInit`, `-PretrainedEncoder`, `-ParkingMap`으로 재개 또는 초기 가중치와 지도를 지정할 수 있습니다.

학습 상태를 보기 위한 간단한 모니터는 다음 명령으로 엽니다.

```powershell
.\open_rl_ogm_monitor.cmd
```

### PPO + Curriculum + Action Chunking

이 경로는 “Adapting Reinforcement Learning for Path Planning in Constrained Parking Scenarios” 방식의 별도 연구 구현이며 실시간 숫자키 1~5에는 연결돼 있지 않습니다. ParkBench 데이터 위치가 필수입니다.

```powershell
.\prepare_and_train_ppo_parking.ps1 -ParkBenchDir D:\datasets\ParkBench
```

기본 vehicle profile은 `carla-tesla-model3`이며 curriculum stage와 action chunking을 사용합니다. 상세 계약은 [PPO 구현 문서](docs/PPO_CURRICULUM_ACTION_CHUNKING_IMPLEMENTATION_KR.md)에 있습니다.

## 평가 결과

### Model 5 + Hybrid A* 고정 96회 CARLA 평가

16개 목표 주차칸을 각각 6개 시작 자세에서 실행한 closed-loop 결과입니다.

![96회 평가에 사용한 6개 시작 자세](docs/assets/benchmark_six_start_poses.png)

| 지표 | 결과 |
|---|---:|
| End-to-end target success rate | **97.917% (94/96)** |
| CVT가 목표를 찾은 뒤 planner 성공 | **100% (94/94)** |
| Collision / Outbound | **0 / 0** |
| APE / AOE | **0.448m / 1.066°** |
| 평균 주차 시간 APT | **27.029s** |
| 평균 CVT 추론 시간 AIT | **0.067s** |

실패 2회는 경로 탐색이나 충돌이 아니라 CVT `target_detection_failure`였습니다. 이 결과는 고정 차량 장면의 Model 5 + Hybrid A* 평가이며 HOPE, RL-OGM, 보행자 Q-learning 성능을 뜻하지 않습니다.

원본 조건과 episode 결과는 [Model 5 고정 96회 결과](docs/results/MODEL5_EPOCH22_TSR_PRIORITY_CORE96_20260721.md)에 있습니다.

### Hybrid A*와 HJBA* 진단 비교

동일한 CARLA episode 4개에서 Hybrid A*는 `4/4`, HJBA*는 `3/4` 성공했습니다. HJBA*의 평균 전체 계획시간은 약 35% 짧았지만 1회 충돌했고, Hybrid A*가 더 큰 clearance와 적은 기어 전환을 보였습니다. 표본이 4개뿐이므로 전체 분포에 대한 통계적 결론이 아니라 구현 진단 결과로 봐야 합니다.

상세 수치는 [플래너 실험 결과](docs/PARKING_PLANNER_EXPERIMENT_RESULT_KR.md)에 있습니다.

### Hybrid A*와 Li-FTHA planner-only 비교

같은 양옆 차량 직각주차 장면을 5회 반복했을 때의 중앙값입니다.

| 지표 | Hybrid A* | Li-FTHA |
|---|---:|---:|
| 전체 플래너 시간 | **2.236s** | 2.909s |
| 반환 경로 길이 | 15.181m | **6.977m** |
| 기어 전환 | 3회 | **1회** |
| 최소 clearance | **0.283m** | 0.117m |

다섯 geometry를 각각 3회 실행한 회귀에서는 Hybrid A* `15/15`, Li-FTHA `9/15`였습니다. Li-FTHA의 짧은 경로는 해당 장면에서 완전히 수렴한 OCP 해가 아니라 validator를 통과한 FTHA guide fallback이었습니다.

전체 조건은 [Hybrid A*와 Li-FTHA 속도 비교](docs/PLANNER_SPEED_BENCHMARK_20260803_KR.md)에 있습니다.

### Q-learning 합성 평가

| 지표 | 결과 |
|---|---:|
| 위험 상태 정지 재현율 | **99.91%** |
| 안전 상태 `normal` 비율 | **92.60%** |
| stop-gate 정확도 | **96.62%** |
| 성공 / 충돌 / timeout | **62.8% / 6.0% / 31.2%** |
| 방문 상태 | 1,807 / 17,280 |

이 값은 보행자 전용 합성 학습 환경의 500 episode 평가입니다. 실제 CARLA 또는 실제 차량 안전 성능으로 해석하면 안 됩니다.

### 자동 테스트

최신 전체 검증은 Python 3.11에서 `152 passed, 3 skipped`였고 CARLA 모듈이 필요한 두 test module은 Python 3.7 CARLA 환경에서 추가로 `62 passed`였습니다. 합계는 **214 passed, 3 skipped**입니다.

Python 3.11 테스트:

```powershell
& ..\.venv-train311\Scripts\python.exe -m unittest discover -s tests -v
```

CARLA API가 필요한 테스트는 `run_carla_python370.ps1`로 실행합니다.

```powershell
.\run_carla_python370.ps1 -m unittest `
  tests.test_cvt_camera_storage `
  tests.test_random_parked_vehicle_collection -v
```

## 로그와 결과 파일

각 실시간 실행은 `run-logs/caa_grid_cvt_live_<timestamp>/` 아래에 CSV와 snapshot을 저장합니다.

| 파일 | 주요 내용 |
|---|---|
| `inference_log.csv` | CVT 주차칸·차량 출력, 모델 번호, LiDAR 동기 상태 |
| `autopark_control_log.csv` | 플래너, 경로 오차, 조향·가감속, Q 상태·행동·값 |
| `dynamic_obstacle_log.csv` | 보행자 ID, 위치, 추정 속도, 이동 방향 |
| `parking_benchmark_episodes.csv` | 목표 자세, 계획시간, 최종 오차, 충돌, 완료시간 |

학습 로그는 각 launcher의 `-OutputDir` 또는 `RunName` 아래에 저장합니다. 체크포인트와 replay는 크기가 클 수 있으므로 Git에 자동 포함되지 않습니다.

## 실제 데모 영상

2026-07-28에 녹화한 원본 6개 영상은 저장소 용량을 늘리지 않도록 [GitHub Release](https://github.com/kang-jun-mo12/Carla-cvt-hybrid-autopark/releases/tag/demo-2026-07-28)에 올렸습니다.

| 길이 | 영상에서 확인할 내용 | 링크 |
|---:|---|---|
| 00:48 | Model 5 슬롯 선택부터 경로 추종과 완료까지 | [영상 보기](https://github.com/kang-jun-mo12/Carla-cvt-hybrid-autopark/releases/download/demo-2026-07-28/Desktop.2026.07.28.-.13.15.05.01.mp4) |
| 01:00 | 움직이는 보행자를 추가한 뒤 주차 | [영상 보기](https://github.com/kang-jun-mo12/Carla-cvt-hybrid-autopark/releases/download/demo-2026-07-28/Desktop.2026.07.28.-.13.17.14.02.mp4) |
| 01:05 | 날씨 변화에서 CVT 출력 확인 | [영상 보기](https://github.com/kang-jun-mo12/Carla-cvt-hybrid-autopark/releases/download/demo-2026-07-28/Desktop.2026.07.28.-.13.19.25.04.mp4) |
| 00:36 | 악천후와 움직이는 보행자가 함께 있는 주차 | [영상 보기](https://github.com/kang-jun-mo12/Carla-cvt-hybrid-autopark/releases/download/demo-2026-07-28/Desktop.2026.07.28.-.13.22.05.06.mp4) |
| 00:45 | 평행주차 | [영상 보기](https://github.com/kang-jun-mo12/Carla-cvt-hybrid-autopark/releases/download/demo-2026-07-28/Desktop.2026.07.28.-.13.31.41.07.mp4) |
| 00:30 | 전진 구간으로 시작하는 주차 | [영상 보기](https://github.com/kang-jun-mo12/Carla-cvt-hybrid-autopark/releases/download/demo-2026-07-28/Desktop.2026.07.28.-.13.58.27.08.mp4) |

## 저장소 구조

```text
carla-cvt-hybrid-autopark/
├─ scripts/
│  ├─ run_caa_grid_cvt_parking_inference.py  CARLA 실시간 추론과 UI
│  ├─ caa_grid_cvt_parking_inference_worker.py
│  │                                           CVT·RL·OCP Python 3.11 worker
│  ├─ live_cvt_hybrid_astar.py                CVT·LiDAR 점유와 경로 요청
│  ├─ advanced_parking_planners.py            플래너 레지스트리와 비교 모드
│  ├─ carla_hybrid_path_follower.py           20 Hz 경로 추종과 최종 정지
│  ├─ dynamic_obstacle_avoidance.py           보행자 추적과 stop gate 결합
│  ├─ dynamic_avoidance_qlearning.py          상태 이산화와 Q-table
│  ├─ hope_original/                          HOPE Original CARLA adapter
│  ├─ hope_town05/                            Procedural Reference/Enhanced 연구
│  └─ rl_ogm/                                 RL-OGM 환경·모델·SAC
├─ third_party/HOPE/                          upstream HOPE submodule
├─ patches/hope_tesla_model3.patch            upstream 재현 패치
├─ tests/                                     인식·플래너·RL·통합 테스트
├─ docs/                                      상세 설계와 실험 문서
├─ checkpoints/                               작은 Q-table과 체크포인트 경로
├─ start_latest.ps1                           기본 실시간 실행기
├─ start_hope_cvt_inference.ps1               HOPE 전용 실시간 실행기
└─ train_*.ps1 / prepare_and_train_*.ps1       학습 진입점
```

## 현재 한계와 해석 주의사항

- 검증 환경은 CARLA 0.9.15 `Town05`와 Tesla Model 3입니다. 다른 맵과 차량으로 일반화된다는 보장은 없습니다.
- CVT Model 4/5, HOPE, RL-OGM의 대용량 체크포인트는 Git에 포함되지 않으므로 별도로 준비해야 합니다.
- HOPE와 RL-OGM은 현재 정적 장애물 주차 정책입니다. 움직이는 보행자에 대해서는 우회 경로를 새로 만들지 않고 Q-learning과 긴급 validator가 정지시킵니다.
- 보행자 속도 예측은 최근 LiDAR 중심점의 일정 속도 가정이므로 급가속과 갑작스러운 방향 전환 의도를 예측하지 않습니다.
- Semantic LiDAR의 class와 actor ID는 CARLA GT 메타데이터입니다. 실제 차량 적용에는 별도의 3D 객체 검출·추적기가 필요합니다.
- HJBA와 Li-FTHA 비교 결과는 제한된 진단 표본입니다. 논문 수준의 결론에는 동일 고정 episode를 여러 seed로 반복한 paired 평가가 필요합니다.
- 원본 HOPE 2D 성공률, Q-learning 합성 성공률, CARLA closed-loop 성공률은 서로 다른 지표이므로 직접 비교하면 안 됩니다.
- 이 저장소는 연구·검증용이며 실제 차량의 기능 안전이나 무인 운행을 보장하지 않습니다.

## 상세 문서 안내

### 처음 읽을 문서

- [최신 통합 추론기 사양](docs/LATEST_INFERENCE_SPEC_KR.md)
- [CVT·LiDAR·Hybrid A* 전체 구조](docs/CVT_HYBRID_ASTAR_ROLLING_BEV_AUTOPARK_ARCHITECTURE_KR.md)
- [플래너 전체 비교](docs/PARKING_PLANNER_COMPARISON_KR.md)

### 플래너와 학습

- [HJBA* 논문 재현형 구현](docs/HJBA_PAPER_FAITHFUL_IMPLEMENTATION_KR.md)
- [Li-FTHA 반복 OCP 구현](docs/LI_ITERATIVE_OCP_IMPLEMENTATION_KR.md)
- [RL-OGM 구현](docs/RL_OGM_STATIC_IMPLEMENTATION_KR.md)
- [HOPE Original Pygame Tesla 학습](docs/HOPE_ORIGINAL_PYGAME_TESLA_KR.md)
- [HOPE Original + CARLA CVT 통합](docs/HOPE_ORIGINAL_CARLA_CVT_INTEGRATION_KR.md)
- [HOPE 전체 소스 검토](docs/HOPE_CARLA_COMPLETE_SOURCE_REVIEW.md)
- [PPO Curriculum + Action Chunking](docs/PPO_CURRICULUM_ACTION_CHUNKING_IMPLEMENTATION_KR.md)
- [LA3T neural sampler 학습](docs/LA3T_NEURAL_SAMPLER_TRAINING_KR.md)

### 평가와 차량 계약

- [CARLA 주차 벤치마크 프로토콜](docs/PARKING_BENCHMARK_KR.md)
- [Model 5 고정 96회 원본 결과](docs/results/MODEL5_EPOCH22_TSR_PRIORITY_CORE96_20260721.md)
- [Hybrid A*·HJBA* 진단 결과](docs/PARKING_PLANNER_EXPERIMENT_RESULT_KR.md)
- [Hybrid A*·Li-FTHA 속도 비교](docs/PLANNER_SPEED_BENCHMARK_20260803_KR.md)
- [CVT 후처리와 ego 차량 제원](docs/CVT_INFERENCE_POSTPROCESS_EGO_VEHICLE_SPEC_KR.md)
- [Q-learning 상태·보상·실시간 적용](docs/Q_LEARNING_STOP_GATE_KR.md)
