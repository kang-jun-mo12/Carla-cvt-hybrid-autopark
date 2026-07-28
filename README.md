# CARLA CVT + Semantic LiDAR Hybrid A* Auto Parking

CARLA `Town05`에서 전·후·좌·우 카메라 영상을 CVT로 BEV 표현으로 변환하고, semantic LiDAR 장애물 계층과 결합해 사용자가 선택한 빈 주차 슬롯까지 Hybrid A* 경로를 생성·추종하는 자동주차 추론기입니다.

이 저장소는 2026-07-28 기준 라이브 추론 코드와 문서를 정리한 공개용 패키지입니다. 권장 CVT 모델은 전체 날씨 통합 데이터로 학습한 Model 5이며, 최신 추론기는 Semantic LiDAR 보행자 추적과 Q-learning 정지 게이트를 함께 지원합니다.

## 최종 결과 한눈에 보기

| 항목 | 최종 결과 |
|---|---:|
| 모델 | Model 5, EfficientNet-V2-L, best epoch 22 |
| 학습 / 검증 데이터 | 51,376 / 2,160 samples |
| 고정 폐루프 시험 | CARLA 0.9.15, Town05, 16 slots × 6 poses = 96 episodes |
| End-to-end TSR | **97.917% (94/96)** |
| 검출 후 경로·주차 성공률 | **100% (94/94)** |
| Collision / Outbound | **0 / 0** |
| APE / AOE | **0.448m / 1.066°** |
| APT / AIT | **27.029s / 0.067s** |

> `94/94`는 CVT가 목표 슬롯을 검출해 planner가 실제로 호출된 경우만 본 진단 수치입니다. 공식 end-to-end TSR은 검출 실패 2회를 포함한 `94/96`입니다.

![실제 Model 5 라이브 추론 화면](docs/assets/live_cvt_semantic_lidar_inference.png)

위 이미지는 저장된 실제 라이브 추론 snapshot입니다. 상단은 동기화된 전·후·좌·우 RGB 입력이고, 하단은 ego 중심 Prediction BEV입니다. 초록 폴리곤은 빈 주차 슬롯, 빨강은 차량, 주황 점은 semantic LiDAR가 확인한 차량 표면입니다.

## 실제 추론 데모 영상

2026-07-28에 녹화한 CARLA 라이브 추론 영상 6개를 [데모 영상 Release](https://github.com/kang-jun-mo12/Carla-cvt-hybrid-autopark/releases/tag/demo-2026-07-28)에 공개했습니다. 저장소를 복제할 때 대용량 영상까지 내려받지 않도록 영상 원본은 Git 커밋이 아닌 Release 자산으로 제공합니다.

| 녹화 시각 | 길이 | 영상 내용 | 원본 영상 |
|---|---:|---|---|
| 13:15:05 | 00:48 | 일반 주차 | [MP4 (91.56MB)](https://github.com/kang-jun-mo12/Carla-cvt-hybrid-autopark/releases/download/demo-2026-07-28/Desktop.2026.07.28.-.13.15.05.01.mp4) |
| 13:17:14 | 01:00 | 움직이는 보행자 추가 후 주차 | [MP4 (115.00MB)](https://github.com/kang-jun-mo12/Carla-cvt-hybrid-autopark/releases/download/demo-2026-07-28/Desktop.2026.07.28.-.13.17.14.02.mp4) |
| 13:19:25 | 01:05 | 날씨 변화 환경에서 CVT 성능 확인 | [MP4 (125.15MB)](https://github.com/kang-jun-mo12/Carla-cvt-hybrid-autopark/releases/download/demo-2026-07-28/Desktop.2026.07.28.-.13.19.25.04.mp4) |
| 13:22:05 | 00:36 | 악천후와 움직이는 보행자가 함께 존재할 때 주차 | [MP4 (72.41MB)](https://github.com/kang-jun-mo12/Carla-cvt-hybrid-autopark/releases/download/demo-2026-07-28/Desktop.2026.07.28.-.13.22.05.06.mp4) |
| 13:31:41 | 00:45 | 평행주차 | [MP4 (86.77MB)](https://github.com/kang-jun-mo12/Carla-cvt-hybrid-autopark/releases/download/demo-2026-07-28/Desktop.2026.07.28.-.13.31.41.07.mp4) |
| 13:58:27 | 00:30 | 전진으로 시작하는 주차 | [MP4 (58.85MB)](https://github.com/kang-jun-mo12/Carla-cvt-hybrid-autopark/releases/download/demo-2026-07-28/Desktop.2026.07.28.-.13.58.27.08.mp4) |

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
- Semantic LiDAR actor ID를 이용한 보행자 프레임 간 추적과 이동 방향·속도 추정
- 0/0.5/1/2초 등속도 보행자 궤적과 TTC 위험을 BEV에 표시
- `17,280 상태 × 2 행동(normal/stop)` tabular Q-learning 정지 게이트
- Q-learning `stop` 선택 시 평활화 없이 `throttle=0`, `brake=1.0` 적용
- 실행 중 CARLA 날씨 변경과 이동·정지 보행자 및 정적 객체 생성·삭제
- 4카메라, CVT BEV, LiDAR 객체, 경로 및 제어 로그 저장

## 저장소 구성

```text
.
├─ scripts/
│  ├─ run_caa_grid_cvt_parking_inference.py
│  ├─ evaluate_caa_grid_cvt_parking_benchmark.py
│  ├─ summarize_parking_benchmark.py
│  ├─ parking_data_collector.py
│  ├─ train_caa_grid_cvt_parking.py
│  ├─ caa_grid_cvt_parking_inference_worker.py
│  ├─ lidar_static_bev.py
│  ├─ live_cvt_hybrid_astar.py
│  ├─ hybrid_astar_8ch_bev.py
│  ├─ carla_hybrid_path_follower.py
│  ├─ dynamic_obstacle_avoidance.py
│  ├─ dynamic_avoidance_qlearning.py
│  ├─ dynamic_avoidance_training_env.py
│  ├─ train_dynamic_avoidance_qlearning.py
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

## 데이터 수집과 라벨 생성

학습 데이터는 CARLA `Town05` 주차장에서 `scripts/parking_data_collector.py`로 직접 수집했습니다. 시뮬레이터를 20 FPS로 진행하면서 동일한 CARLA frame ID의 전·후·좌·우 RGB를 묶어 한 샘플로 저장합니다. 카메라는 모두 `400×300`, FOV `100°`이고, 차량 고정 extrinsic과 pinhole intrinsic을 샘플 calibration에 함께 기록합니다. CARLA 서버를 Town05로 실행한 뒤 수집기는 다음처럼 시작할 수 있습니다.

```powershell
.\.python370\python.exe scripts\parking_data_collector.py
```

수집 UI에서 `R`은 연속 기록 시작/종료, `P`는 one-shot sample, `C`/`Shift+C`는 날씨 전환, `1`/`2`는 좌·우 수집 side 지정에 사용됩니다.

수집은 다음 순서로 이루어집니다.

1. Town05 주차장에 ego Tesla Model 3와 여러 종류의 정지 차량을 배치하고, 위치·방향·빈 슬롯·주변 장애물 구성을 바꿉니다.
2. `R` 연속 기록 또는 `P` one-shot 캡처로 4개 RGB, 차량 pose/control, 날씨, collision 상태와 sensor frame ID를 동기 저장합니다.
3. CARLA actor bounding box와 수동 검증한 Town05 슬롯 geometry를 ego 좌표계로 변환해 `parking`/`vehicle` 폴리곤을 생성합니다. 따라서 학습 라벨은 사람이 이미지에 직접 박스를 그린 값이 아니라 simulator ground truth에서 자동 생성된 metric BEV 라벨입니다.
4. 각 폴리곤을 `20×20m`, `0.1m/pixel` BEV와 `16×16` detection grid에 rasterize해 segmentation, center heatmap, objectness, class, corner offset, corner visibility target을 만듭니다.
5. Clear/Cloudy/Wet/Rain과 Noon/Sunset/Night 조합을 순환해 재수집하고, 고정 calibration 검사와 유효 target 검사를 통과한 샘플만 최종 manifest에 넣습니다.

샘플 하나의 저장 구조는 다음과 같습니다.

```text
<scene>/
├─ images/{front,rear,left,right}/000000.png
├─ targets/000000.npz                 # 학습용 dense/polygon tensors
├─ labels/000000.json                 # ego-BEV polygon과 원본 객체 정보
├─ calib/sensor_config.json           # 카메라/LiDAR intrinsic·extrinsic
├─ calib/{camera_intrinsics,camera_extrinsics,lidar_extrinsic}.json
└─ slot_map/parking_slots.json
```

![실제 학습 샘플: 4개 RGB와 LiDAR BEV](docs/assets/training_sample_4cam_lidar_bev.png)

위 이미지는 실제 수집 sample을 읽어 만든 검수 화면입니다. Model 5 신경망에는 4개 RGB만 입력되며, 가운데 아래 LiDAR BEV는 센서 정합과 장애물 라벨을 사람이 확인하기 위한 시각화입니다. 라이브 시스템에서도 semantic LiDAR는 CVT 입력이 아니라 별도의 점유·안전 계층으로 사용됩니다.

### 최종 데이터셋 구성

| 구성 | 샘플 수 | 사용 방식 |
|---|---:|---|
| 기존 normal-color 수집분 | 10,672 | train에 통합 |
| 연속 full-weather 수집분 | 42,864 | weather-balanced split |
| 전체 유효 샘플 | **53,536** | calibration/target 검증 통과 |
| 최종 train | **51,376** | 최적화 |
| 최종 validation | **2,160** | 12개 날씨 × 각 180장 |

검증 날씨는 `ClearNight`, `ClearNoon`, `ClearSunset`, `CloudyNight`, `CloudySunset`, `HardRainNight`, `HardRainNoon`, `MidRainyNight`, `WetCloudyNight`, `WetCloudySunset`, `WetNight`, `WetSunset`이며 각각 정확히 180장입니다. 원본 데이터와 대용량 manifest는 용량 때문에 저장소에 포함하지 않습니다. 학습 하이퍼파라미터, manifest 이름과 카메라/BEV 명세는 Model 5의 [config.json](checkpoints/caa_grid_cvt_parking_v2l_resnet_polygiou_combined_full_stage3_20260719/config.json)에 고정했고, 최종 split 수는 이 README에 기록했습니다.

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

### 실제 추론과 주차 동작

1. 사용자가 `R`을 누르면 차량을 잠시 정지시키고 동일 frame의 4개 RGB와 semantic LiDAR를 확보합니다.
2. Python 3.11 CUDA worker가 RGB를 정규화해 Model 5를 실행하고, segmentation/center/polygon 출력을 metric ego-BEV의 주차 슬롯과 차량 폴리곤으로 decode합니다.
3. 라이브 프로세스가 LiDAR 점유와 CVT 결과를 융합합니다. 차량 표면은 LiDAR로 보강하고, 보행자·구조물·동적 물체가 겹친 슬롯은 선택 불가로 바꿉니다.
4. 사용자가 초록 슬롯을 클릭하면 목표 pose와 진입 edge를 정하고, Tesla Model 3의 wheelbase·track·조향 한계를 반영한 Hybrid A* 후보를 탐색합니다.
5. analytic expansion/Reeds–Shepp 연결, 충돌 검사, 주차장 경계 guard와 terminal reverse docking으로 후보를 검증합니다. 쉬운 장면은 빠르게 끝내고, far/경계 장면만 단계적 recovery를 사용합니다.
6. 최종 경로를 기어·곡률에 따라 시간 매개화하고, 매 CARLA tick 현재 ego pose로 다시 투영해 Pure Pursuit와 조향 feed-forward로 추종합니다.
7. `TRACK → INSERT → ALIGN → STOP` 상태를 지나 목표 슬롯 기준 횡·종·yaw 오차가 모두 허용치에 들면 주차를 종료합니다.

![실제 8채널 BEV Hybrid A* 경로 생성 결과](docs/assets/hybrid_astar_parking_path.png)

위 그림은 실제 수집 장면에서 생성한 경로 검수 결과입니다. 왼쪽 큰 BEV에서 청록은 ego 시작 차체, 노랑은 목표 차체, 파랑/주황은 전진/후진 경로, 자홍 원은 기어 전환점입니다. 오른쪽은 planner가 받은 8개 BEV 채널을 분리해 보여줍니다. 이 화면은 경로의 차체 sweep, clearance와 최종 정렬을 회귀 검증할 때 사용했습니다.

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

## 학습 방법과 설정

아래 값은 Model 5 `best.pt`의 체크포인트 메타데이터와 함께 저장된 설정을 기준으로 합니다.

학습기는 manifest의 train/validation 목록을 그대로 읽고, 첫 샘플의 calibration을 기준으로 모든 샘플의 camera intrinsic/extrinsic 오차가 `1e-4` 안인지 먼저 검사합니다. 4개 RGB를 ImageNet mean/std로 정규화한 뒤 공유 EfficientNet-V2-L에 통과시키고, 각 카메라 ray geometry와 feature level embedding을 더해 `16×16` BEV query가 cross-attention하도록 학습합니다. Dense segmentation/center head와 polygon head는 한 번의 forward에서 함께 최적화됩니다.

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

실제 Model 5 설정과 동등한 학습 명령은 다음과 같습니다. 전체 옵션의 기준값은 체크인된 [Model 5 config](checkpoints/caa_grid_cvt_parking_v2l_resnet_polygiou_combined_full_stage3_20260719/config.json)입니다.

```bash
python scripts/train_caa_grid_cvt_parking.py \
  --sessions-root /mnt/c/CARLA_DATA/manual_cvt_samples/sessions \
  --manifest reports/caa_grid_cvt_manifest_combined_full_weather_balanced_val_20260719_wsl.json \
  --out-dir checkpoints/caa_grid_cvt_parking_v2l_resnet_polygiou_combined_full_stage3_20260719 \
  --backbone efficientnet_v2_l --backbone-endpoints 3,5 \
  --class-names parking,vehicle --num-classes 2 --num-anchors 1 \
  --class-activation sigmoid --poly-resnet-decoder \
  --loss-stage 3 --loss-polygon-giou 0.05 \
  --batch-size 6 --num-workers 12 --epochs 40 \
  --resume checkpoints/caa_grid_cvt_parking_v2l_resnet_polygiou_combined_full_stage3_20260719/last.pt
```

학습은 `last.pt`에서 optimizer와 OneCycle scheduler 상태까지 복원할 수 있게 구현했습니다. 이번 최종 run은 epoch 19 체크포인트에서 재개해 epoch 22 validation에서 `0.04349132139339215`로 새 `best.pt`를 저장했습니다. 이후 epoch 23 초반에 중단되었지만 validation을 끝낸 더 나은 체크포인트가 아니므로 공개 추론기는 epoch 22 `best.pt`를 사용합니다.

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

| 지표 | 의미 | 실제 결과 |
|---|---|---:|
| TSR | 목표 슬롯 성공률 | **97.917% (94/96)** |
| TFR | 목표 슬롯 실패율 | 0% |
| NTSR / NTFR | 비목표 슬롯 성공 / 실패율 | 0% / 0% |
| CR | 충돌률 | **0% (0/96)** |
| OR | 주차영역 이탈률 | **0% (0/96)** |
| TR | 시간초과율 | **2.083% (2/96)** |
| APE | 성공 episode 평균 위치 오차 | **0.4480835m** |
| AOE | 성공 episode 평균 방향 오차 | **1.0664776°** |
| APT | 성공 episode 평균 주차 시간 | **27.0287238s** |
| AIT | 전체 episode 평균 CVT 추론 시간 | **0.0670090s** |

epoch 22 `best.pt`와 TSR 우선 경로 생성기로 2026-07-21에 실행한 최종 고정 96회 결과입니다. 목표 슬롯 성공 94회, CVT 목표 검출 timeout 2회였고 collision과 주차영역 이탈은 모두 0회였습니다. CVT가 목표를 검출해 planner가 실행된 94회에서는 **94/94회 성공(조건부 경로 TSR 100%)**했으며 planner 실패, collision, outbound, 주행 timeout은 없었습니다. 이 조건부 수치와 달리 공식 end-to-end TSR은 전체 96회를 분모로 한 **94/96 = 97.92%**입니다.

성공 주행의 최대 위치 오차는 `0.672m`, 최대 yaw 오차는 `3.767°`였습니다. 위치 오차는 횡·종 성분을 따로 판정하므로 유클리드 거리가 `0.6m`보다 클 수 있습니다. 원본 결과, 자세별 분석과 checksum은 [Model 5 epoch 22 TSR 우선 고정 96회 결과](docs/results/MODEL5_EPOCH22_TSR_PRIORITY_CORE96_20260721.md)에 보존했습니다. 이전 82.29% 기준선도 [개선 전 결과](docs/results/MODEL5_EPOCH22_CORE96_20260721.md)로 남겨 비교할 수 있습니다.

| 초기 자세 | 성공/전체 | TSR | 실패 원인 |
|---|---:|---:|---|
| `far_left` | 15/16 | 93.75% | CVT 목표 검출 실패 1 |
| `middle_left` | 15/16 | 93.75% | CVT 목표 검출 실패 1 |
| `near_left` | 16/16 | 100% | 없음 |
| `near_right` | 16/16 | 100% | 없음 |
| `middle_right` | 16/16 | 100% | 없음 |
| `far_right` | 16/16 | 100% | 없음 |

실패는 episode 31(`lot0_back_05/far_left`)과 74(`lot2_front_03/middle_left`)의 `target_detection_failure` 두 건뿐이며, 둘 다 planner 호출 전에 종료됐습니다. 성공 episode의 실행시간 범위는 `23.05–34.35s`입니다.

이 96회는 고정 프로토콜의 1회 최종 평가입니다. 같은 96개 과제를 4회 반복하는 384회 안정성 평가는 아직 추가로 필요합니다.

### TSR 우선 경로 생성 최적화

- 실제 Town05 주차장 폴리곤을 planner에 전달하고 경계 위험 경로에만 center guard를 적용합니다. near 경로는 약 `0.80m` 중심 여유, far 경로는 물리 차체와 `0.35m` 추종 여유를 보존합니다.
- far 경로는 물리 clearance topology, 제한적인 `0.10m` raster-shell recovery와 접근 방향별 고조향 안전 여유(`0.50m` right, `0.41m` left)를 사용합니다.
- 고조향 대체 경로가 실제 주차장 폴리곤을 벗어나면 채택하지 않으며, gear-switch cost를 `12.0`으로 높여 40초 안에 끝나지 않는 multi-cusp 경로를 억제합니다.
- terminal dock 순서, cusp 정지 허용치와 gear-change hold를 경로 형태에 맞게 조정했습니다.
- 최종 성공 94회의 planner 시간은 평균 **4.304초**, 중앙값 **2.576초**, p95 **13.746초**, 최대 **23.591초**였습니다. 최대 30초 탐색 예산은 모든 장면에 쓰는 고정 지연이 아니라 어려운 far/경계 장면의 복구 상한입니다.

이전 고정 기준선 대비 목표 성공은 `79 → 94회`, TSR은 `82.292% → 97.917%(+15.625%p)`로 증가했고 collision은 `3 → 0회`, outbound는 `2 → 0회`, timeout은 `12 → 2회`로 감소했습니다. APE는 `0.455m → 0.448m`로 유지·개선됐고, AOE는 `1.006° → 1.066°`, APT는 `26.332s → 27.029s`로 변화 폭이 작았습니다.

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
| 이 저장소 최종 Model 5 | CARLA 0.9.15, Town05, 고정 96회 | **97.92%** | **0%** | **0.448m** | **1.066°** | **27.03s** | **0.067s** |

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
.\start_latest.ps1 --no-load-world --hybrid-path-time-ms 30000
```

Q-learning 정지 게이트를 시작부터 선택하고, 별도 규칙 안전 실드 없이 Q-table의 결정만 확인하려면 다음과 같이 실행합니다.

```powershell
.\start_latest.ps1 `
  --dynamic-policy-mode qlearning `
  --no-dynamic-safety-shield
```

기본 Q 체크포인트는 `checkpoints/dynamic_avoidance_qlearning_stop_gate/best.npz`입니다. 실행 중 `Q` 키로 사용 가능한 `SAC → Q-learning → rule` 정책을 순환할 수 있습니다.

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
- `Q`: SAC / Q-learning / TTC 규칙 정책 순환
- `L`: semantic LiDAR 켜기/끄기
- `P`: 스냅샷 저장
- `C` / `Shift+C`: 다음/이전 날씨 프리셋
- `W/S/A/D/Space`: 수동 조작 및 자동주차 해제
- `Esc`: 종료

Top-down 창 마우스 조작:

- 우클릭: 화면 가로 방향으로 ±2m를 왕복하는 이동 보행자 생성
- `Alt` + 우클릭: 정지 보행자 생성
- 휠 클릭: 정지 보행자 생성
- `Shift` + 우클릭: 정지 차량 생성
- `Alt+Shift` + 우클릭: 콘 생성
- `Alt+Ctrl` + 우클릭: 화분 생성
- `Ctrl` + 우클릭: 가장 가까운 클릭 생성 객체 삭제

## 기본 추종 속도

| 구간 | 목표 속도 |
|---|---:|
| 전진 접근 | 7.5 km/h |
| 후진 접근 | 5.0 km/h |
| 종단 삽입 | 2.8 km/h 이하 |
| 종단 yaw 정렬 | 2.2 km/h 이하 |

최종 정지는 남은 경로, 위치 오차, yaw 오차와 속도 조건을 모두 만족할 때만 수행합니다.

## 로그

각 실행은 `run-logs/caa_grid_cvt_live_<timestamp>/`에 다음 결과를 저장합니다.

- `args.json`
- `inference_log.csv`
- `autopark_control_log.csv`
- `parking_benchmark_episodes.csv`
- `dynamic_obstacle_log.csv`
- `snapshots/*.png`
- CVT 워커 stdout/stderr 로그

추론 로그에는 현재 모델, 날씨, CVT 검출 수, LiDAR 프레임·객체/셀 수·분류별 점 수·차단 슬롯 수와 제어 상태가 기록됩니다. `parking_benchmark_episodes.csv`에는 선택한 목표 좌표, 최종 오차, 충돌, timeout, AIT와 planner 시간이 에피소드별로 기록됩니다.

`autopark_control_log.csv`에는 `dynamic_q_state`, `dynamic_q_action`, `dynamic_q_value`, `dynamic_speed_scale`, safety-shield 상태가 추가로 기록됩니다. `dynamic_obstacle_log.csv`에는 LiDAR가 추정한 보행자 위치·속도·진행 방향과 semantic-tag 보정 결과가 저장됩니다.

벤치마크 실행 결과를 다시 집계하려면:

```powershell
python scripts\summarize_parking_benchmark.py run-logs --format markdown
```

## 테스트

추론·LiDAR·플래너 회귀 테스트는 CARLA API 경로가 설정된 Python 3.7 환경에서 실행합니다.

```powershell
$env:CARLA_ROOT = 'D:\CARLA_0.9.15'
$env:CARLA_PYTHON_EXE = 'D:\CARLA_0.9.15\.python370\python.exe'

powershell.exe -NoProfile -ExecutionPolicy Bypass -Command `
  "& '.\run_carla_python370.ps1' -PythonArgs @('-m','unittest','discover','-s','tests','-v')"
```

CVT 구형 2클래스 및 확장 3클래스 스키마 CPU smoke test:

```powershell
.\.venv-train311\Scripts\python.exe `
  -m tests.test_cvt_three_class_schema
```

2026-07-28 기준 라이브·플래너·벤치마크 테스트 78개와 동적 추적·Q-learning·SAC 테스트 20개, 총 **98개**가 통과했습니다. Torch가 필요한 테스트는 Python 3.11 학습 환경에서 분리해 실행합니다.

## 문서

- [2026-07-28 최신 통합 추론기 사양](docs/LATEST_INFERENCE_SPEC_KR.md)
- [Q-learning Stop Gate 구현·보상·학습 결과](docs/Q_LEARNING_STOP_GATE_KR.md)
- [전체 추론·LiDAR·경로 생성·추종 구조](docs/CVT_HYBRID_ASTAR_ROLLING_BEV_AUTOPARK_ARCHITECTURE_KR.md)
- [CVT 후처리 및 CARLA Ego 차량 통합 명세](docs/CVT_INFERENCE_POSTPROCESS_EGO_VEHICLE_SPEC_KR.md)
- [CARLA 폐루프 주차 성능 평가·논문 지표·현재 결과](docs/PARKING_BENCHMARK_KR.md)
- [Model 5 epoch 22 최종 고정 96회 결과와 원본 checksum](docs/results/MODEL5_EPOCH22_TSR_PRIORITY_CORE96_20260721.md)

## 데이터와 보안

Git 추적 대상에는 원본 학습 데이터셋, CARLA 바이너리, 전체 실행 로그, 가상환경과 대용량 신경망 가중치를 포함하지 않습니다. 재현 가능한 21KB tabular Q-learning 체크포인트만 예외적으로 포함합니다. `docs/assets/`와 `docs/cvt_inference_assets/`에는 README와 기술 문서 설명에 필요한 검수 이미지만 선별해 포함했습니다. 워커의 기본 `authkey`는 localhost 프로세스 간 연결 식별용이며 외부 서비스 비밀키가 아닙니다.
