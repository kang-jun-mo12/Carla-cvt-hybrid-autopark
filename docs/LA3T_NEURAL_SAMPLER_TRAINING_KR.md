# LA3T* neural sampler 학습 준비

## 현재 상태

현재 숫자키 `3`은 target tree와 Adaptive RRT*를 사용하지만 neural sampler checkpoint는 아직 읽지 않습니다. 기존 동작을 건드리지 않고 다음 학습 파이프라인을 별도로 준비했습니다.

```text
epoch 34 CVT 8채널 BEV
          +
734개 성공 주차 trajectory
          ↓
경로 heatmap·yaw·전후진 label
          ↓
LA3T neural sampler 학습
          ↓
best.pt 검증 후에만 3번 planner에 연결
```

원 논문의 LA3T*는 학습 분포의 신뢰도에 따라 learned sample 비율을 조절하고 target tree와 RRT*를 결합합니다. 논문은 [Robust Real-time Sampling-based Motion Planner for Autonomous Vehicles in Narrow Environments](https://doi.org/10.1109/TASE.2025.3574262)입니다.

## 1. 고정한 학습 데이터

사용자 결정에 따라 현재 Model 5로 BEV를 다시 만들지 않고 기존 epoch 34 cache를 그대로 사용합니다.

| 항목 | 값 |
|---|---:|
| raw 주차 세션 | 735개 |
| 정상 주차 세션 | 734개 |
| 제외 세션 | `20260710_205302` 1개 |
| 전체 cache frame | 148,468개 |
| train session / sample | 587개 / 111,058개 |
| validation session / sample | 147개 / 27,868개 |
| 목표 주차칸 | 19종 |
| waypoint label | frame당 32개 |

train과 validation은 frame 단위가 아니라 기존 epoch 34의 **session 단위 split**을 유지합니다. 따라서 같은 주차 경로의 인접 frame이 양쪽에 들어가는 누수를 막습니다.

입력 BEV:

```text
C:\CARLA_DATA_CVT_RECORDINGS_20260705_124057\policy_cache
  \targetbev8_image20_widebev_act_deterministic_v3
  \target_bev_packed.npy
```

채널 순서:

1. ego vehicle mask
2. ego vehicle outline
3. CVT vehicle segmentation
4. CVT vehicle polygon
5. parking segmentation
6. free parking polygon
7. target goal segmentation
8. target goal polygon

모든 채널은 차량 기준 `20m×20m`, `200×200`, `0.1m/cell`이고 bit-packed 상태로 저장돼 있습니다. 학습 dataset이 필요한 sample만 즉시 unpack합니다.

## 2. trajectory label 생성

각 세션의 `state/<frame>.json`에는 차량 world 위치, yaw, 속도, 조향과 전후진이 저장돼 있습니다. 미래 차량 자세를 현재 actor 좌표계로 변환하고, Tesla rear axle offset `-1.386417m`를 적용합니다.

```text
label waypoint = [rear_x, rear_y, sin(relative_yaw), cos(relative_yaw), direction]
```

정지 시간이 길다고 label이 한곳에 몰리지 않도록 시간 간격이 아니라 남은 경로의 누적 거리 기준으로 최대 20m를 32개 waypoint로 균일 재표본화합니다.

생성된 label cache:

```text
C:\CARLA_DATA_CVT_RECORDINGS_20260705_124057\policy_cache
  \la3t_neural_sampler_epoch34_v1
  ├─ waypoints.npy
  ├─ waypoint_valid.npy
  ├─ remaining_path_length_m.npy
  ├─ train_indices.npy
  ├─ val_indices.npy
  └─ metadata.json
```

전체 생성과 검증은 완료됐습니다.

```text
frames=148468
train=111058
validation=27868
waypoints=32
source_cvt_epoch=34
```

## 3. sampler network

경량 U-Net 계열 구조를 사용합니다.

```text
8×200×200 epoch34 BEV
        ↓ stride 2
32×100×100
        ↓ stride 2
64×50×50 ─────────┐
        ↓ stride 2 │ skip connection
128×25×25          │
        ↓ upsample ┘
64×50×50
  ├─ path heatmap: 1×50×50
  ├─ yaw class: 36×50×50, 10°/bin
  ├─ direction: 2×50×50, reverse/forward
  └─ confidence: scalar
```

출력 50×50은 `0.4m/cell`입니다. 신경망은 차량 제어나 최종 경로를 직접 출력하지 않고 RRT*가 우선 뽑을 sample 분포만 예측합니다.

손실은 다음을 함께 사용합니다.

- positive-weighted path BCE
- soft Dice loss
- 경로 cell의 yaw classification loss
- 경로 cell의 전진/후진 classification loss
- 예측 Dice와 confidence의 calibration loss

confidence는 현재 입력에서 neural path 분포가 실제 경로와 얼마나 맞을지 예측하도록 학습합니다. 이후 planner에서는 confidence가 낮을수록 uniform·target-tree sample 비율을 늘릴 수 있습니다.

## 4. 실행 방법

CARLA 서버는 필요하지 않습니다. epoch 34 cache와 Python 3.11/CUDA만 사용합니다.

### label cache만 검증

```powershell
..\.venv-train311\Scripts\python.exe `
  .\scripts\prepare_la3t_sampler_dataset.py `
  --verify-only
```

### 짧은 전체 연결 확인

```powershell
.\prepare_and_train_la3t_sampler.ps1 -SmokeTest
```

### BEV와 경로 label 겹쳐 보기

```powershell
..\.venv-train311\Scripts\python.exe `
  .\scripts\visualize_la3t_sampler_dataset.py `
  --split val --count 8
```

흰색은 ego, 빨간색은 CVT 차량 점유, 청록색은 목표 슬롯, 노란 선은 미래 rear-axle 경로입니다. 초록 점은 전진, 주황 점은 후진 waypoint입니다.

### 본 학습

```powershell
.\prepare_and_train_la3t_sampler.ps1 `
  -Epochs 40 `
  -BatchSize 16 `
  -Workers 2
```

체크포인트 출력:

```text
checkpoints/la3t_neural_sampler_epoch34/
├─ best.pt
├─ last.pt
├─ config.json
└─ metrics.csv
```

`best.pt`는 validation Dice가 가장 높은 epoch를 저장합니다. checkpoint에는 `la3t_neural_sampler_v1` format, 모델 가중치, source epoch, BEV 크기, 출력 크기와 yaw bin 계약이 같이 저장됩니다.

## 5. 완료한 검증

- packed 8채널 BEV의 bit 순서와 복원 확인
- world trajectory를 현재 ego의 rear-axle 경로로 변환 확인
- 경로 heatmap, yaw, 전후진 label 확인
- 모델 출력 shape와 전체 loss의 finite 값 확인
- train/validation session 누수 없음 확인
- 734개, 148,468프레임 전체 label cache 정합성 확인
- 실제 epoch 34 full cache에서 CUDA 1-epoch 축소 학습과 `best.pt` 저장 확인

축소 학습의 Dice 값은 배선 확인용이며 실제 성능값으로 사용하지 않습니다.

## 6. 아직 하지 않은 것

현재 숫자키 `3`에는 checkpoint를 아직 연결하지 않았습니다. 다음 단계는 본 학습을 완료한 뒤 validation 결과와 held-out session의 sampling hit rate를 확인하고, 그 다음 `learned / target-tree / informed / uniform` 비율에 confidence를 연결하는 것입니다. 이 순서를 지켜야 학습이 덜 된 checkpoint가 기존 Adaptive RRT* 성능을 낮추는 것을 막을 수 있습니다.
