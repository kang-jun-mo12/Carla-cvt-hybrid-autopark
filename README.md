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
