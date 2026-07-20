# CARLA CVT + Semantic LiDAR Hybrid A* Auto Parking

CARLA `Town05`에서 전·후·좌·우 카메라 영상을 CVT로 BEV 표현으로 변환하고, semantic LiDAR 장애물 계층과 결합해 사용자가 선택한 빈 주차 슬롯까지 Hybrid A* 경로를 생성·추종하는 자동주차 추론기입니다.

이 저장소는 2026-07-21 기준 라이브 추론 코드와 문서를 정리한 공개용 패키지입니다. 권장 실행 모델은 전체 날씨 통합 데이터로 학습한 Model 5입니다.

## 주요 기능

- 4카메라 CAA-grid CVT 주차 슬롯·차량 인식
- 실행 중 `1/2/3/4/5` 키로 체크포인트 즉시 전환
- Model 5 전체 날씨 통합 체크포인트 지원
- 128채널 CARLA semantic LiDAR 동기화
- 정적 구조물·차량·보행자·동적 객체를 구분한 LiDAR BEV 표시
- CVT 차량 폴리곤과 LiDAR 실측 차량 표면·비차량 장애물을 결합한 경로 계획
- LiDAR 점유에 따른 빈 슬롯 재판정
- BEV의 초록색 빈 슬롯을 클릭해 목표 선택
- Tesla Model 3 물리 제원 기반 Hybrid A* 경로 생성
- 전진/후진 기어 구간과 정밀 terminal reverse docking
- 매 tick 현재 ego-BEV로 경로를 재투영하는 폐루프 추종
- Pure Pursuit, 계획 조향 feed-forward, yaw 보정 결합
- 곡률·기어·가속·감속을 반영한 시간 매개화 trajectory
- 종단 `TRACK → INSERT → ALIGN → STOP` 제어
- 실행 중 CARLA 날씨 변경과 정지 객체 생성·삭제
- 4카메라, CVT BEV, LiDAR 객체, 경로 및 제어 로그 저장

## 저장소 구성

```text
.
├─ scripts/
│  ├─ run_caa_grid_cvt_parking_inference.py
│  ├─ evaluate_caa_grid_cvt_parking_benchmark.py
│  ├─ summarize_parking_benchmark.py
│  ├─ caa_grid_cvt_parking_inference_worker.py
│  ├─ lidar_static_bev.py
│  ├─ live_cvt_hybrid_astar.py
│  ├─ hybrid_astar_8ch_bev.py
│  ├─ carla_hybrid_path_follower.py
│  └─ ...
├─ tests/                            # 추론·LiDAR·플래너 회귀 테스트
├─ docs/                             # 전체 구조와 CARLA 차량 명세
├─ config/lidar_collection.json      # 128채널 semantic LiDAR 설정
├─ checkpoints/                      # 설정 파일과 가중치 배치 안내
├─ start_latest.ps1                  # 권장: Model 5 실행
├─ start_model5.ps1
├─ start_model4.ps1
├─ run_caa_grid_cvt_parking_inference.ps1
├─ run_paper_benchmark.ps1           # 논문식 96/384회 자동 평가
├─ run_carla_python370.ps1
├─ requirements-carla370.txt
└─ requirements-worker.txt
```

## 모델 슬롯

| 키 | 모델 | 체크포인트 디렉터리 |
|---:|---|---|
| `1` | V2L base | `caa_grid_cvt_parking_v2l_pretrained_ubuntu` |
| `2` | ResNet Stage 2 | `caa_grid_cvt_parking_v2l_resnet_decoder_ubuntu` |
| `3` | ResNet + polygon GIoU | `caa_grid_cvt_parking_v2l_resnet_polygiou_fixed_ubuntu` |
| `4` | New-data Stage 3 | `caa_grid_cvt_parking_v2l_resnet_polygiou_newdata_ext4_ubuntu` |
| `5` | Full-weather Stage 3 | `caa_grid_cvt_parking_v2l_resnet_polygiou_combined_full_stage3_20260719` |

`start_latest.ps1`과 `start_model5.ps1`은 Model 5로 시작합니다. 실행 중 다른 슬롯 키를 누르면 해당 체크포인트를 워커가 다시 로드합니다.

## 전체 파이프라인

```mermaid
flowchart LR
    A["전·후·좌·우 RGB<br/>4 × 400×300"] --> B["EfficientNet-V2-L<br/>다중 스케일 특징"]
    B --> C["카메라·기하 임베딩<br/>Cross-view attention"]
    C --> D["BEV tokens<br/>16×16×264"]
    D --> E["Segmentation·Center·Polygon heads"]
    E --> F["주차 슬롯·차량 후처리<br/>빈 슬롯 판정"]
    G["128채널 Semantic LiDAR"] --> H["비차량 장애물<br/>점유 계층"]
    F --> I["CVT + LiDAR 융합"]
    H --> I
    I --> J["Hybrid A* + Reeds-Shepp"]
    J --> K["속도 궤적 + 폐루프 추종"]
    K --> L["CARLA VehicleControl"]
```

CVT 신경망의 입력은 4개 RGB 카메라입니다. Semantic LiDAR는 신경망 입력이 아니라 CVT 후처리 결과와 결합되는 별도 안전·점유 계층이며, CVT 차량 폴리곤의 경계를 실측 표면으로 보강하고 보행자와 정적·동적 비차량 장애물을 경로 계획에 반영합니다.

## Model 5 상세

현재 권장 모델인 Model 5는 4개 카메라의 다중 시점 특징을 기하 임베딩과 cross-view attention으로 결합해 ego 중심 BEV를 생성합니다.

| 항목 | Model 5 설정 |
|---|---|
| 입력 | `front`, `rear`, `left`, `right` RGB, 카메라별 `400×300`, FOV `100°` |
| 백본 | ImageNet 사전학습 `EfficientNet-V2-L`, feature endpoint `3,5` |
| Cross-view 표현 | pinhole-ray 기하 임베딩 + camera/level embedding + multi-head attention |
| BEV query | `16×16` queries, `d_model=264`, attention heads `6`, FFN `1056` |
| BEV 범위 | ego 기준 X/Y 각각 `-10~10m`, 총 `20×20m` |
| 출력 BEV | `200×200`, `0.1m/pixel` |
| 출력 클래스 | `parking`, `vehicle` 2클래스 sigmoid |
| Dense heads | 2채널 segmentation + 2채널 center heatmap |
| Polygon head | `1 anchor × 15 channels × 16×16` |
| Polygon decoder | 264채널 ResNet decoder, 3 blocks |
| 학습 파라미터 | `126,517,115`개, 약 `126.5M` |

Polygon head의 15개 채널은 objectness 1개, class 2개, 네 꼭짓점 offset 8개, 꼭짓점 visibility 4개로 구성됩니다. 현재 Model 5 체크포인트는 2클래스 모델입니다. 코드와 smoke test는 보행자를 포함한 3클래스 스키마 및 구형 체크포인트 전환을 지원하지만, 라이브 보행자 장애물 처리는 현재 semantic LiDAR 계층이 담당합니다.

## 학습 설정

아래 값은 Model 5 `best.pt`의 체크포인트 메타데이터와 함께 저장된 설정을 기준으로 합니다.

| 항목 | 값 |
|---|---:|
| 학습 샘플 | 51,376 |
| 검증 샘플 | 2,160 |
| 데이터 구성 | 전체 날씨 통합 manifest + 날씨 균형 검증 split |
| Batch size | 6 |
| 목표 epoch | 40 |
| 현재 best epoch | 22 |
| Optimizer | AdamW |
| Learning rate | start `1.5e-4`, max `3.0e-4`, final `1.5e-5` |
| Scheduler | OneCycle, warm-up 비율 `0.1` |
| Weight decay | `1.0e-4` |
| Mixed precision | CUDA BF16 AMP |
| Gradient clipping | `1.0` |
| Seed | 42 |

Stage 3의 `val_loss`는 segmentation focal+dice, center heatmap, objectness, class, corner Smooth L1, polygon GIoU, visibility loss를 합한 가중 복합 손실입니다. 주요 가중치는 segmentation `1.0`, center `0.1`, objectness `0.75`, class `0.00625`, corner `0.05`, polygon GIoU `0.05`, visibility `0.003`입니다.

### 모델 발전 및 체크포인트 결과

| 슬롯 | 핵심 변경 | 학습/검증 샘플 | Best epoch | 저장된 `val_loss` |
|---:|---|---:|---:|---:|
| 1 | EfficientNet-V2-L 기본 decoder, Stage 2 | 3,519 / 885 | 39 | 0.112790 |
| 2 | 3-block ResNet polygon decoder, Stage 2 | 3,519 / 885 | 19 | 0.134236 |
| 3 | Polygon GIoU·visibility를 포함한 Stage 3 | 3,519 / 885 | 40 | 0.117928 |
| 4 | 확장 데이터셋 Stage 3 | 8,448 / 2,198 | 34 | 0.087127 |
| 5 | 전체 날씨 통합·균형 검증 Stage 3 | 51,376 / 2,160 | 22 | **0.043491** |

슬롯별 데이터셋과 활성화된 loss 항목이 다르므로 위 `val_loss`를 동일 벤치마크의 순위처럼 직접 비교하면 안 됩니다. 이 표는 모델의 발전 과정과 각 체크포인트에 저장된 최적화 상태를 보여주기 위한 것입니다.

## 성능 및 검증 결과

### 공식 폐루프 결과

| 모델 | 프로토콜 | 에피소드 | TSR | CR | APE | AOE | APT | 상태 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| 최종 Model 5 | 고정 16 슬롯 × 6 초기 자세 | 96 | **82.29%** | **3.13%** | **0.455m** | **1.006°** | **26.33s** | 1회 고정 기준선 완료 |

epoch 22 `best.pt`로 2026-07-21에 실행한 고정 96회 결과입니다. 79회가 목표 슬롯 성공, 12회가 timeout, 3회가 collision, 2회가 주차영역 이탈이었습니다. TFR와 비목표 슬롯 성공·실패는 모두 0%였습니다. 성공 주행의 최대 위치 오차는 0.676m, 최대 yaw 오차는 3.985°였으며, 위치 오차는 횡·종 성분을 따로 판정하므로 유클리드 거리가 0.6m보다 클 수 있습니다.

이 96회는 고정 프로토콜의 1회 기준선입니다. 논문식 최종 안정성 수치는 같은 96개 과제를 4회 반복한 384회 시험이 추가로 필요합니다. 원본 결과와 자세별 분석은 [Model 5 epoch 22 고정 96회 결과](docs/results/MODEL5_EPOCH22_CORE96_20260721.md)에 보존했습니다.

### 탐색·종단 시간 최적화

- 라이브 플래너의 기본 전역 탐색 제한을 12초에서 8초로 줄이고, 모든 정밀·detour·fallback 탐색이 하나의 전역 deadline을 공유하게 했습니다.
- 라이브에서는 먼저 찾은 충돌 없는 경로를 짧은 예산에서 다시 품질 탐색하지 않습니다. 같은 `lot0_front_03/far_left` 성공 사례에서 경로 계획시간이 **8.451초 → 5.116초**, 즉 **39.5% 감소**했고 최종 위치 오차는 `0.529m → 0.527m`, yaw 오차는 `1.504° → 1.798°`로 유지됐습니다.
- 공식 96회 중 성공한 79회의 경로 계획시간은 평균 **2.078초**, 중앙값 **1.026초**, p95 **5.097초**, 최대 **5.117초**였습니다.
- 종단 삽입 속도는 `2.0km/h`, yaw 정렬 속도는 `1.4km/h`로 높였고 완료 판정은 위치 `0.30m`, yaw `7.5°`, 20Hz 기준 안정 상태 20 frame(1초)로 조정했습니다. 공식 성공 허용 yaw `10°`보다 엄격한 내부 기준은 유지합니다.

수동 추론에서 대부분 잘 주차됐던 관찰과 공식 TSR의 차이도 확인했습니다. 일반적인 `middle_left/near_left/near_right/middle_right` 시작 자세는 **60/64회(93.75%)** 성공했지만, 가장 먼 `far_left/far_right` 자세는 **19/32회(59.38%)** 성공했습니다. 전체 실패 17건 중 8건은 8초 planner deadline, 3건은 목표 슬롯 탐지 실패, 3건은 주변 차량과의 충돌, 2건은 영역 이탈, 1건은 40초 주행 timeout이었습니다.

### 논문식 고정 시험

[E2E Parking Dataset v2](https://arxiv.org/html/2504.10812)와 [CAA-Policy](https://arxiv.org/html/2509.11090)의 폐루프 평가 구조를 다음과 같이 적용했습니다.

- 고정 목표 슬롯 16개 × 고정 초기 자세 6개 = 날씨당 96개 에피소드
- 최종 모델은 동일한 96개 과제를 4회 반복 = 384개 에피소드
- 전진·후진 최대 속도 7.5km/h, 에피소드 제한 40초
- 목표 슬롯 좌표계 기준 횡 오차 `≤0.6m`, 종 오차 `≤1.0m`, yaw 오차 `≤10°`
- CARLA collision sensor, 차량 중심의 주차영역 이탈, 목표/비목표 슬롯과 timeout을 상호 배타적으로 기록
- TSR, TFR, NTSR, NTFR, CR, OR, TR, APE, AOE, APT, AIT 자동 집계

96회 기본 시험:

```powershell
powershell.exe -ExecutionPolicy Bypass -File .\run_paper_benchmark.ps1 `
  -StartCarla -WeatherSet core -Repeats 1
```

최종 384회 시험:

```powershell
powershell.exe -ExecutionPolicy Bypass -File .\run_paper_benchmark.ps1 `
  -StartCarla -WeatherSet core -Repeats 4
```

Same/Mild/Large 날씨 일반화 시험은 `-WeatherSet ood`로 실행합니다. 매 에피소드의 진행 상황과 결과가 터미널에 즉시 출력되고 원본 CSV가 `run-logs/caa_grid_cvt_benchmark_<timestamp>/`에 저장됩니다.

```powershell
python scripts\summarize_parking_benchmark.py `
  run-logs\caa_grid_cvt_benchmark_<timestamp> --format markdown
```

이 저장소는 실제 배포 환경인 CARLA `0.9.15` `Town05`를 사용합니다. 참고 논문의 CARLA `0.9.11` `Town04/Town04-Opt`와 지표·반복 구조는 맞췄지만 맵과 simulator 버전이 다르므로 논문 leaderboard의 직접 재현 또는 순위 비교로 표기하지 않습니다. 고정 좌표, seed, 날씨 값과 판정 순서는 [CARLA 논문식 주차 벤치마크](docs/PARKING_BENCHMARK_KR.md)에 기록했습니다.

### 학습 및 지연시간 참고값

| 항목 | 결과 | 측정 범위 |
|---|---:|---|
| Model 5 best validation loss | **0.0434913214** | epoch 22, 2,160개 검증 샘플의 Stage 3 복합 손실 |
| Model 5 epoch 18 live worker warm latency | median **91.7ms**, p95 **97.4ms**, mean **90.5ms** | RTX 5070 Ti 16GB, warm 32회, 전처리·forward·후처리 포함 |
| 첫 요청 warm-up latency | 389.4ms | 같은 live 세션의 CUDA 초기화 포함 첫 요청 |

`val_loss`는 mAP, IoU 또는 실제 주차 성공률이 아니라 학습에 사용한 가중 복합 손실입니다. 지연시간도 epoch 18 개발 세션의 공학 참고값이며 최종 체크포인트의 공식 AIT가 아닙니다.

### 관련 CARLA 주차 연구와 참고 비교

| 시스템 | 평가 조건 | TSR | CR | APE | AOE | APT | AIT |
|---|---|---:|---:|---:|---:|---:|---:|
| [E2E Parking Gen2B](https://arxiv.org/html/2504.10812) | CARLA 0.9.11, 384회, 7.5km/h | 85.156% | 2.865% | 0.237m | 0.335° | 22.08s | 0.079s |
| [CAA-Policy](https://arxiv.org/html/2509.11090) | CARLA 0.9.11, Town04-Opt, 40초 | 87.5% | 3.5% | 미보고 | 미보고 | 미보고 | 미보고 |
| [Dino-Diffusion DDP-seg](https://arxiv.org/html/2510.20335) | Town04, Same/Mild/Large | 100% | 0% | 0.28~0.30m | 0.87~1.02° | 21.24~21.47s | 0.11~0.12s |
| 이 저장소 최종 Model 5 | CARLA 0.9.15, Town05, 고정 96회 | **82.29%** | **3.13%** | **0.455m** | **1.006°** | **26.33s** | **0.089s** |

위 논문 수치는 원 논문의 보고값이며 서로도 실험 환경이 완전히 같지 않습니다. 이 저장소 수치는 96회 1반복 기준선이고, CARLA 버전·맵·주차장 배치·모델 입력이 다르므로 논문 수치와 직접적인 순위 비교로 해석하지 않습니다.

## 체크포인트

모든 `.pt` 파일은 GitHub 일반 파일 제한을 초과하므로 Git 추적에서 제외됩니다. 각 `best.pt`는 아래 형식으로 별도 배치해야 합니다.

```text
checkpoints/<모델 디렉터리>/best.pt
```

현재 Model 5 배포 기준:

```text
filename  best.pt
bytes     758035353
sha256    B05B83B66CBB268011A4E704FA2FA9E79BFA85D41A47FCCB14C87F06DCBEC33A
epoch     22
val_loss  0.04349132139339215
backbone  efficientnet_v2_l
```

가중치는 Git LFS 또는 GitHub Release asset으로 별도 배포하십시오. 자세한 슬롯별 경로는 [checkpoints/README.md](checkpoints/README.md)를 참고하십시오.

## 실행 환경

검증 대상:

- Windows 10/11
- CARLA 0.9.15 WindowsNoEditor
- CARLA 제어 프로세스: Python 3.7
- CVT 워커: Python 3.11, PyTorch, torchvision, CUDA
- CARLA world: `Town05`
- Ego actor: `vehicle.tesla.model3`

CARLA와 Python 환경이 저장소 밖에 있다면 다음 환경 변수를 지정합니다.

```powershell
$env:CARLA_ROOT = 'D:\CARLA_0.9.15'
$env:CARLA_PYTHON_EXE = 'D:\CARLA_0.9.15\.python370\python.exe'
$env:CVT_WORKER_PYTHON = 'D:\venvs\cvt311\Scripts\python.exe'
```

환경 변수를 생략하면 저장소 루트의 `.python370\python.exe`, `.venv370\Scripts\python.exe`, `.venv-train311\Scripts\python.exe`를 순서대로 탐색합니다.

## 의존성

CARLA 제어 환경:

```powershell
.\.python370\python.exe -m pip install -r requirements-carla370.txt
```

CVT 워커 환경은 CUDA 버전에 맞는 PyTorch와 torchvision을 먼저 설치한 뒤:

```powershell
.\.venv-train311\Scripts\python.exe -m pip install -r requirements-worker.txt
```

## 실행

CARLA 서버를 `Town05`로 먼저 실행한 뒤 권장 최신 모델을 시작합니다.

```powershell
powershell.exe -ExecutionPolicy Bypass -File .\start_latest.ps1
```

Model 4로 시작하려면:

```powershell
powershell.exe -ExecutionPolicy Bypass -File .\start_model4.ps1
```

추가 추론 옵션은 실행기에 그대로 전달할 수 있습니다.

```powershell
.\start_latest.ps1 --no-load-world --hybrid-path-time-ms 15000
```

## 고정 폐루프 벤치마크

논문식 16개 슬롯 × 6개 초기 자세는 별도 비대화형 실행기로 평가합니다. 로컬 경로를 자동 탐색하며, 기본 위치가 아닌 경우에만 환경 변수를 지정합니다.

```powershell
$env:CARLA_ROOT = 'D:\CARLA_0.9.15'
$env:CARLA_PYTHON_EXE = 'D:\CARLA_0.9.15\.python370\python.exe'
$env:CVT_WORKER_PYTHON = 'D:\venvs\cvt311\Scripts\python.exe'

powershell.exe -ExecutionPolicy Bypass -File .\run_paper_benchmark.ps1 `
  --manifest-only
```

Model 5의 96개 `ClearNoon` 평가:

```powershell
powershell.exe -ExecutionPolicy Bypass -File .\run_paper_benchmark.ps1 `
  -StartCarla -WeatherSet core -Repeats 1
```

`--weather-set ood`는 Dino-Diffusion 논문과 같은 `Same/Mild/Large` 날씨값에서 288개 에피소드를 실행합니다. 최종 체크포인트 안정성 확인은 `--repeats 4 --weather-set core`로 384개 에피소드를 실행합니다. GPU 메모리를 많이 사용하는 학습과 동시에 실행하지 마십시오.

각 에피소드의 목표 슬롯, 초기 자세, seed, 충돌, timeout, 최종 오차와 시간은 `benchmark_episodes.csv`에 저장되고 `benchmark_summary.json`이 자동 생성됩니다.

## 조작

Pygame 추론 창:

- `R`: 차량을 정지시키고 CVT + LiDAR 동기 추론
- BEV의 초록색 슬롯 클릭: 선택 슬롯 자동주차 시작
- `1`~`5`: 모델 슬롯 변경
- `L`: semantic LiDAR 켜기/끄기
- `P`: 스냅샷 저장
- `C` / `Shift+C`: 다음/이전 날씨 프리셋
- `W/S/A/D/Space`: 수동 조작 및 자동주차 해제
- `Esc`: 종료

Top-down 창 우클릭:

- 우클릭: 정지 보행자 생성
- `Shift` + 우클릭: 정지 차량 생성
- `Alt` + 우클릭: 박스 생성
- `Alt+Shift` + 우클릭: 콘 생성
- `Alt+Ctrl` + 우클릭: 화분 생성
- `Ctrl` + 우클릭: 가장 가까운 클릭 생성 객체 삭제

## 기본 추종 속도

| 구간 | 목표 속도 |
|---|---:|
| 전진 접근 | 7.5 km/h |
| 후진 접근 | 5.0 km/h |
| 종단 삽입 | 2.0 km/h |
| 종단 yaw 정렬 | 1.4 km/h |

최종 정지는 남은 경로, 위치 오차, yaw 오차와 속도 조건을 모두 만족할 때만 수행합니다.

## 로그

각 실행은 `run-logs/caa_grid_cvt_live_<timestamp>/`에 다음 결과를 저장합니다.

- `args.json`
- `inference_log.csv`
- `autopark_control_log.csv`
- `parking_benchmark_episodes.csv`
- `snapshots/*.png`
- CVT 워커 stdout/stderr 로그

추론 로그에는 현재 모델, 날씨, CVT 검출 수, LiDAR 프레임·객체/셀 수·분류별 점 수·차단 슬롯 수와 제어 상태가 기록됩니다. `parking_benchmark_episodes.csv`에는 선택한 목표 좌표, 최종 오차, 충돌, timeout, AIT와 planner 시간이 에피소드별로 기록됩니다.

벤치마크 실행 결과를 다시 집계하려면:

```powershell
python scripts\summarize_parking_benchmark.py run-logs --format markdown
```

## 테스트

추론·LiDAR·플래너 회귀 테스트는 CARLA API 경로가 설정된 Python 3.7 환경에서 실행합니다.

```powershell
$env:CARLA_ROOT = 'D:\CARLA_0.9.15'
$env:CARLA_PYTHON_EXE = 'D:\CARLA_0.9.15\.python370\python.exe'

powershell.exe -NoProfile -ExecutionPolicy Bypass `
  -File .\run_carla_python370.ps1 `
  -m unittest `
  tests.test_cvt_camera_storage `
  tests.test_live_cvt_hybrid_autopark `
  tests.test_hybrid_astar_8ch_bev -v
```

CVT 구형 2클래스 및 확장 3클래스 스키마 CPU smoke test:

```powershell
.\.venv-train311\Scripts\python.exe `
  -m tests.test_cvt_three_class_schema
```

2026-07-21 기준 CARLA 경로가 설정된 Python 3.7에서 자동 테스트 **62개**가 통과했습니다.

## 문서

- [전체 추론·LiDAR·경로 생성·추종 구조](docs/CVT_HYBRID_ASTAR_ROLLING_BEV_AUTOPARK_ARCHITECTURE_KR.md)
- [CVT 후처리 및 CARLA Ego 차량 통합 명세](docs/CVT_INFERENCE_POSTPROCESS_EGO_VEHICLE_SPEC_KR.md)
- [CARLA 폐루프 주차 성능 평가·논문 지표·현재 결과](docs/PARKING_BENCHMARK_KR.md)

## 데이터와 보안

Git 추적 대상에는 학습 데이터셋, CARLA 바이너리, 실행 로그, 스냅샷, 가상환경과 모델 가중치를 포함하지 않습니다. 워커의 기본 `authkey`는 localhost 프로세스 간 연결 식별용이며 외부 서비스 비밀키가 아닙니다.
