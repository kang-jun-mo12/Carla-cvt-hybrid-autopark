# CARLA CVT + Semantic LiDAR Hybrid A* Auto Parking

CARLA `Town05`에서 전·후·좌·우 카메라 영상을 CVT로 BEV 표현으로 변환하고, semantic LiDAR 장애물 계층과 결합해 사용자가 선택한 빈 주차 슬롯까지 Hybrid A* 경로를 생성·추종하는 자동주차 추론기입니다.

이 저장소는 2026-07-21 기준 라이브 추론 코드와 문서를 정리한 공개용 패키지입니다. 권장 실행 모델은 전체 날씨 통합 데이터로 학습한 Model 5입니다.

## 주요 기능

- 4카메라 CAA-grid CVT 주차 슬롯·차량 인식
- 실행 중 `1/2/3/4/5` 키로 체크포인트 즉시 전환
- Model 5 전체 날씨 통합 체크포인트 지원
- 128채널 CARLA semantic LiDAR 동기화
- 정적 구조물·차량·보행자·동적 객체를 구분한 LiDAR BEV 표시
- LiDAR 비차량 장애물과 CVT 차량 표현을 결합한 경로 계획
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

CVT 신경망의 입력은 4개 RGB 카메라입니다. Semantic LiDAR는 신경망 입력이 아니라 CVT 후처리 결과와 결합되는 별도 안전·점유 계층이며, 보행자와 정적·동적 비차량 장애물을 경로 계획에 반영합니다.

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
| 현재 best epoch | 21 |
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
| 5 | 전체 날씨 통합·균형 검증 Stage 3 | 51,376 / 2,160 | 21 | **0.043875** |

슬롯별 데이터셋과 활성화된 loss 항목이 다르므로 위 `val_loss`를 동일 벤치마크의 순위처럼 직접 비교하면 안 됩니다. 이 표는 모델의 발전 과정과 각 체크포인트에 저장된 최적화 상태를 보여주기 위한 것입니다.

## 성능 및 검증 결과

| 항목 | 결과 | 측정 범위 |
|---|---:|---|
| Model 5 best validation loss | **0.0438754910** | epoch 21, 2,160개 검증 샘플의 Stage 3 복합 손실 |
| Model 5 계열 live worker warm latency | median **91.7ms**, p95 **97.4ms**, mean **90.5ms** | RTX 5070 Ti 16GB, warm 32회, 전처리·forward·후처리 포함 |
| 첫 요청 warm-up latency | 389.4ms | 같은 live 세션의 CUDA 초기화 포함 첫 요청 |
| 폐루프 자동주차 완료 시간 | 약 **9.25초** | rolling-BEV bicycle-model 폐루프 시뮬레이션 |
| 최고 후진 속도 | **4.81km/h** | 같은 폐루프 시뮬레이션 |
| 최종 위치 오차 | 약 **0.14m** | 같은 폐루프 시뮬레이션 |
| 자동 테스트 | 회귀 테스트 **51개** + 3클래스 schema smoke test 통과 | 카메라 저장, LiDAR, Hybrid A*, 추종, 날씨, 체크포인트 전환 |

Live latency는 `2026-07-20 13:41:51` 세션의 Model 5 계열 체크포인트로 기록한 값입니다. 첫 요청을 제외한 32회의 범위는 `84.1~98.7ms`였으며, 선택한 실행 옵션에 따라 스냅샷 생성 비용이 포함됩니다. GPU, CUDA/PyTorch 버전, worker 모드, 시각화 및 다른 GPU 작업에 따라 달라질 수 있습니다.

`val_loss`는 mAP, IoU 또는 실제 주차 성공률이 아니라 학습에 사용한 가중 복합 손실입니다. 아직 동일한 고정 평가셋의 클래스별 IoU/mAP, 날씨별 end-to-end 주차 성공률, 충돌률은 공개 벤치마크로 산출하지 않았습니다. 따라서 현재 수치는 모델 학습 상태와 시스템 회귀 검증을 설명하는 근거로 사용하고, 실제 차량 성능을 보장하는 지표로 해석하지 않아야 합니다.

## 체크포인트

모든 `.pt` 파일은 GitHub 일반 파일 제한을 초과하므로 Git 추적에서 제외됩니다. 각 `best.pt`는 아래 형식으로 별도 배치해야 합니다.

```text
checkpoints/<모델 디렉터리>/best.pt
```

현재 Model 5 배포 기준:

```text
filename  best.pt
bytes     758035353
sha256    C570B0921E7F55CF5D91508EBBCD91B704D2982A269CE98562A89BED0489AFDA
epoch     21
val_loss  0.043875491003402406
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
| 종단 삽입 | 1.5 km/h |
| 종단 yaw 정렬 | 1.0 km/h |

최종 정지는 남은 경로, 위치 오차, yaw 오차와 속도 조건을 모두 만족할 때만 수행합니다.

## 로그

각 실행은 `run-logs/caa_grid_cvt_live_<timestamp>/`에 다음 결과를 저장합니다.

- `args.json`
- `inference_log.csv`
- `autopark_control_log.csv`
- `snapshots/*.png`
- CVT 워커 stdout/stderr 로그

추론 로그에는 현재 모델, 날씨, CVT 검출 수, LiDAR 프레임·객체/셀 수·분류별 점 수·차단 슬롯 수와 제어 상태가 기록됩니다.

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

2026-07-21 기준 회귀 테스트 51개와 3클래스 forward/backward·구형 체크포인트 전환 smoke test가 통과했습니다.

## 문서

- [전체 추론·LiDAR·경로 생성·추종 구조](docs/CVT_HYBRID_ASTAR_ROLLING_BEV_AUTOPARK_ARCHITECTURE_KR.md)
- [CVT 후처리 및 CARLA Ego 차량 통합 명세](docs/CVT_INFERENCE_POSTPROCESS_EGO_VEHICLE_SPEC_KR.md)

## 데이터와 보안

Git 추적 대상에는 학습 데이터셋, CARLA 바이너리, 실행 로그, 스냅샷, 가상환경과 모델 가중치를 포함하지 않습니다. 워커의 기본 `authkey`는 localhost 프로세스 간 연결 식별용이며 외부 서비스 비밀키가 아닙니다.
