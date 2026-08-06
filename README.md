# CARLA CVT + Hybrid A* · HJBA* · Li-FTHA OCP · HOPE + Q-learning 자동주차

CARLA `Town05` 주차장에서 전·후·좌·우 카메라로 빈 주차칸과 차량을 찾고, 사용자가 고른 주차칸까지 자동으로 주차하는 프로젝트입니다. 숫자키 `1`~`5`로 Hybrid A*, HJBA*, Li-FTHA 반복 OCP, RL-OGM, HOPE를 선택해 같은 조건에서 비교할 수 있습니다. 주차 도중에는 Semantic LiDAR로 보행자를 매 프레임 추적하고, tabular Q-learning이 현재 주차 제어를 통과시킬지 즉시 정지시킬지를 결정합니다.

현재 공개 추론기는 **전환 가능한 CVT Model 4/5**, **5개 주차 planner 모드**, **Q-learning `normal/stop` 정책**으로 구성됩니다.

![현재 Model 5 + Hybrid A* + Q-learning STOP 실제 실행 화면](docs/assets/live_qlearning_stop_gate.png)

> 2026-07-28 실제 추론기에서 직접 저장한 화면입니다. 뒤 카메라의 보행자가 BEV에 자홍색으로 표시되고, 이동 방향은 주황색 화살표로 예측됩니다. 경로 추종 중 Q-table이 `stop`을 선택해 HUD에 `DYN qlearning STOP`이 표시된 순간입니다.

## 이 프로젝트가 하는 일

| 단계 | 입력 | 결과 |
|---|---|---|
| 주차 공간 인식 | RGB 카메라 4개 | Model 5가 주차칸과 차량을 ego-BEV 폴리곤으로 출력 |
| 목표 선택 | 사용자가 초록색 빈 주차칸 클릭 | 주차칸 중심과 최종 차량 방향 결정 |
| 경로 계획 | 선택 주차칸, 차량 제원, 내부 LiDAR 점유 | 선택한 Hybrid A*·HJBA*·Li-FTHA OCP·RL-OGM·HOPE가 전진·후진 경로 생성 |
| 경로 추종 | 현재 차량 자세와 시간 경로 | 조향, 가속, 브레이크 기본 명령 생성 |
| 보행자 추적 | 128채널 Semantic LiDAR | 보행자 위치·속도·이동 방향·TTC 추정 |
| 동적 정지 판단 | 보행자 상태와 기본 주차 명령 | Q-learning이 `normal` 또는 `stop` 선택 |
| 차량 제어 | 기본 명령 + Q stop gate | `normal`은 그대로 진행, `stop`은 `throttle=0`, `brake=1.0` |

사용자 입장에서의 동작은 간단합니다.

1. 추론기를 실행하고 `1`~`5` 중 하나로 planner를 고른 뒤 `R`을 누릅니다.
2. Model 5가 4개 카메라를 읽어 빈 주차칸을 초록색으로 표시합니다.
3. 원하는 초록 주차칸을 클릭합니다.
4. 선택한 planner가 차량 크기와 장애물 점유를 확인해 주차 경로를 만듭니다.
5. 차량이 경로를 따라 전진·후진하며 슬롯 안으로 들어갑니다.
6. 매 LiDAR 프레임마다 보행자를 추적하고 Q-table을 조회합니다.
7. Q가 `stop`을 선택하면 즉시 완전 제동하고, 다시 `normal` 상태가 되면 현재 경로 추종 제어를 이어갑니다.

## 전체 파이프라인

```mermaid
flowchart LR
    CAM["전·후·좌·우 RGB<br/>4 × 400×300"] --> CVT["CVT Model 5<br/>EfficientNet-V2-L"]
    CVT --> BEV["주차칸·차량<br/>ego-BEV"]
    BEV --> CLICK["사용자가<br/>빈 슬롯 선택"]

    LIDAR["128채널<br/>Semantic LiDAR"] --> OCC["정적·차량<br/>내부 점유"]
    CLICK --> PLAN["1 Hybrid A* · 2 HJBA* · 3 Li-FTHA OCP<br/>4 RL-OGM · 5 HOPE"]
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
| `Hybrid A*` / `HJBA*` / `Li-FTHA Iterative OCP` / `RL-OGM` / `HOPE` | 숫자키로 현재 선택한 경로 계획기 |

## 어떻게 구현했나

### 1. CVT: 4개 카메라를 하나의 BEV로 바꾸는 방법

CVT는 차량 주변의 카메라 영상을 위에서 내려다본 좌표계로 바꾸는 인식 모델입니다. 이 프로젝트에서는 전·후·좌·우 영상을 한 번에 보고, 빈 주차칸과 차량을 **ego 차량 기준 실제 미터 좌표의 폴리곤**으로 예측하도록 Model 5를 학습했습니다.

#### 실제 학습 데이터 한 장을 보면

![Model 5 학습 split의 실제 4카메라 입력과 정답 BEV](docs/assets/cvt_model5_actual_training_sample.png)

위 이미지는 설명용 가상 장면이 아니라 Model 5 학습 manifest의 `train[9202]`에 실제로 들어간 샘플입니다.

- scene ID: `continuous_20260719_010212_058578_000728`
- CARLA sensor frame: `294941`
- 날씨: `ClearNoon`
- 왼쪽: 같은 시각에 저장된 `front`, `rear`, `left`, `right` 원본 RGB 이미지
- 오른쪽: 같은 frame의 정답 주차칸 6개와 차량 6개를 ego-BEV로 옮긴 결과

여기서 왼쪽 4장만 신경망 입력입니다. 오른쪽 폴리곤은 학습할 때 모델이 맞혀야 하는 정답이며, Semantic LiDAR 영상은 CVT 입력으로 사용하지 않습니다.

#### 수집한 장면을 학습 sample로 만드는 과정

한 sample을 만드는 과정은 다음과 같습니다.

1. CARLA에서 `400×300`, FOV `100°`인 RGB 카메라 4장을 동일 sensor frame에 저장합니다.
2. 각 카메라의 intrinsic·extrinsic calibration, ego 자세, 날씨를 함께 기록합니다.
3. Town05 주차장의 검증된 슬롯 geometry와 CARLA 차량 actor의 차체 footprint를 world 좌표에서 가져옵니다.
4. 모든 정답을 현재 ego 차량 좌표로 변환하고, `x/y=-10~10m` 범위 밖의 물체를 제외합니다.
5. 차량 footprint와 겹치는 슬롯은 occupied, 겹치지 않는 슬롯은 free로 판정합니다.
6. 폴리곤을 `200×200` dense 정답과 `16×16` detection-grid 정답으로 변환해 `.npz`에 저장합니다.

따라서 모델은 화면의 색만 외우는 것이 아니라, 서로 다른 카메라에 나뉘어 보이는 선과 차량을 **같은 ego 좌표의 주차장 구조**로 맞추는 문제를 학습합니다.

#### 모델 안에서 처리되는 순서

```mermaid
flowchart LR
    I["동일 frame RGB 4장<br/>4 × 3 × 300 × 400"] --> B["공유 EfficientNet-V2-L<br/>endpoint 3·5 특징"]
    K["카메라 intrinsic·extrinsic"] --> G["ray geometry +<br/>camera embedding"]
    B --> A["cross-view attention"]
    G --> A
    Q["16 × 16 BEV query"] --> A
    A --> D["200 × 200<br/>segmentation·center"]
    A --> P["16 × 16<br/>object·class·4 corners"]
    D --> O["주차칸·차량<br/>metric polygon"]
    P --> O
```

네 카메라마다 별도 모델을 두지 않고 **ImageNet으로 사전학습된 EfficientNet-V2-L 하나의 가중치를 공유**합니다. backbone의 중간 특징에 다음 정보를 붙입니다.

- 이미지 안에서 해당 feature가 어느 픽셀에 있는지
- calibration으로 계산한 카메라 광선이 ego 좌표의 어느 방향을 보는지
- 전·후·좌·우 중 어느 카메라에서 온 특징인지

그다음 `16×16`개의 BEV query가 cross-view attention으로 네 시점에서 필요한 특징을 가져옵니다. 쉽게 말하면 각 BEV 칸이 “나를 설명하는 영상 정보가 네 카메라 중 어디에 있는가?”를 찾아 모으는 과정입니다.

마지막에는 두 종류의 head를 사용합니다.

| 출력 head | 학습하는 내용 | 최종 용도 |
|---|---|---|
| dense head | `200×200` parking/vehicle segmentation과 중심 heatmap | 물체가 있을 영역과 중심을 안정적으로 찾음 |
| polygon head | objectness, 클래스, 네 corner offset, corner visibility | 주차칸과 차량을 실제 미터 단위 사각 폴리곤으로 복원 |

#### 실제 학습 설정

| 항목 | 현재 사양 |
|---|---|
| 카메라 | `front`, `rear`, `left`, `right` RGB 4개 |
| 해상도 / FOV | 카메라별 `400×300`, `100°` |
| backbone | ImageNet pretrained EfficientNet-V2-L, endpoint `3,5` |
| BEV attention | query `16×16`, hidden `264`, 6 heads |
| BEV 범위 | ego 기준 x/y 각각 `-10~10m` |
| BEV 해상도 | `200×200`, `0.1m/pixel` |
| 출력 클래스 | `parking`, `vehicle` |
| 전체 / train / validation | 53,536 / 51,376 / 2,160 samples |
| batch / 목표 epoch | 6 / 40 |
| optimizer | AdamW, weight decay `1e-4` |
| learning rate | OneCycle, `1.5e-4 → 3e-4 → 1.5e-5` |
| 안정화 | BF16 AMP, gradient clip `1.0`, early stopping patience 10 |
| 재현 설정 | seed 42 |

이미지는 `0~1` 범위로 바꾼 뒤 ImageNet mean/std로 정규화합니다. 같은 장면의 카메라 4장은 `[4, 3, 300, 400]` tensor로 묶어 모델에 전달합니다.

학습 손실은 “영역, 중심, 종류, 네 꼭짓점”을 동시에 잘 맞히도록 구성했습니다.

| 손실 | 쉬운 의미 | 가중치 |
|---|---|---:|
| segmentation focal + Dice | parking/vehicle 영역을 픽셀 단위로 맞춤 | 1.0 |
| center focal | 물체 중심이 어디인지 맞춤 | 0.1 |
| objectness focal | 해당 BEV grid에 물체가 있는지 맞춤 | 0.75 |
| class BCE | parking인지 vehicle인지 맞춤 | 0.00625 |
| corner Smooth L1 | 네 꼭짓점 좌표 오차를 줄임 | 0.05 |
| polygon GIoU | 예측 폴리곤과 정답 폴리곤의 겹침을 높임 | 0.05 |
| visibility BCE | 각 corner가 유효하게 보이는지 맞춤 | 0.003 |

한 epoch마다 train 학습 후 validation을 수행하고, validation total loss가 가장 낮아질 때 `best.pt`를 갱신합니다. 현재 Model 5는 **epoch 22, validation loss 0.043491** 체크포인트입니다. validation 2,160장은 Clear·Cloudy·Wet·Rain과 Noon·Sunset·Night의 12개 날씨 조합에 각 180장씩 배치해 특정 날씨만 잘 맞는 모델이 선택되는 것을 줄였습니다.

이 validation loss는 학습 중 체크포인트를 고르는 기준입니다. 실제 주차 성공 여부는 뒤의 96회 CARLA closed-loop benchmark로 따로 확인했습니다.

라이브 실행에서는 Python 3.11/CUDA worker가 Model 5를 계산하고, Python 3.7 CARLA 프로세스가 센서와 차량 제어를 담당합니다. 이 분리 덕분에 CARLA 0.9.15의 Python 환경을 유지하면서 최신 PyTorch GPU 추론을 사용할 수 있습니다.

### 2. 다섯 경로 계획 모드: 같은 주차 문제를 서로 다른 방식으로 푼다

| 키 | Planner | 핵심 탐색 방식 |
|---:|---|---|
| `1` | Hybrid A* | 차량 motion lattice + obstacle heuristic + Reeds–Shepp |
| `2` | HJBA* | HJI level-set BRT + QP 안전집합 + parallel bidirectional A* |
| `3` | Li-FTHA Iterative OCP | fault-tolerant Hybrid A* + two-disc corridor + 반복 IPOPT |
| `4` | RL-OGM | OGM 기반 SAC + action mask + Reeds–Shepp |
| `5` | HOPE Original | semantic BEV·LiDAR SAC + Reeds–Shepp suffix |

모든 모드는 CVT 출력, LiDAR 점유, Tesla 차체와 최종 독립 충돌검사를 공유합니다. `3`번은 논문 OCP가 정확한 종점을 직접 최적화하므로 별도 직선 terminal dock을 붙이지 않고, `5`번은 주차 중 0.5초마다 새 CVT 관측을 사용합니다.

HJBA*의 논문 재현형 수치해석·안전집합·양방향 탐색은 [HJBA* 논문 재현형 구현 문서](docs/HJBA_PAPER_FAITHFUL_IMPLEMENTATION_KR.md), 3번의 FTHA·두 원 corridor·반복 box OCP는 [Li-FTHA 반복 OCP 구현 문서](docs/LI_ITERATIVE_OCP_IMPLEMENTATION_KR.md)에서 확인할 수 있습니다.

현재 논문 재현형 HJBA*와 Hybrid A*를 Town05 동일 4개 episode에서 실제 closed-loop로 다시 측정했습니다. Hybrid A*는 4/4 성공, HJBA*는 3/4 성공과 1회 충돌이었고, HJBA*의 평균 계획시간은 약 35% 짧았습니다. 조건·episode별 원인·과거 LA3T* 기록은 [3개 planner 실제 비교실험 결과](docs/PARKING_PLANNER_EXPERIMENT_RESULT_KR.md)에 정리했습니다.

#### 2-1. Hybrid A*: 정밀 motion lattice 탐색

![8채널 BEV를 사용한 Hybrid A* 경로 생성 예시](docs/assets/hybrid_astar_parking_path.png)

사용자가 CVT가 찾은 초록 슬롯을 클릭하면 먼저 슬롯 장축과 통로 방향을 이용해 **주차 완료 위치와 최종 차량 yaw**를 계산합니다. 목표는 차량 앞부분이 통로를 향하는 후진주차 자세 하나로 확정합니다.

경로 계획에 사용하는 장애물은 두 계층을 합칩니다.

- CVT의 vehicle segmentation과 명시적 차량 polygon
- Semantic LiDAR에서 높이·작은 component를 거른 정적 물체와 차량 점유

선택한 빈 슬롯 안으로 번진 segmentation은 지우되, 명시적으로 검출된 차량 polygon과 실제 LiDAR 물체는 다시 채웁니다. 이 결과는 화면 장식이 아니라 planner의 충돌 검사에 쓰이는 내부 BEV입니다.

Hybrid A*의 한 상태는 다음과 같습니다.

```text
state = [rear_x, rear_y, yaw, direction, steer]
```

일반적인 2D A*가 점을 상하좌우로 옮기는 것과 달리, 이 planner는 후륜축 bicycle model로 전진·후진하면서 실제로 만들 수 있는 조향 궤적만 확장합니다.

```text
curvature = tan(steer) / wheelbase
yaw_next  = yaw + signed_distance × curvature
```

Tesla Model 3의 길이 `4.791780m`, 폭 `2.163450m`, wheelbase `3.004647m`, 조향 한계를 사용하고, 각 후보 경로를 0.1m 간격으로 적분해 전체 차체가 장애물이나 BEV 경계를 침범하는지 검사합니다. 경로 비용에는 거리뿐 아니라 후진, 기어 전환, 큰 조향, 급격한 조향 변화, 장애물 근접 패널티가 들어갑니다.

탐색 속도와 도착 정밀도를 함께 확보하기 위해 다음을 결합했습니다.

1. 장애물을 반영한 2D Dijkstra 거리로 목표에 유리한 상태를 먼저 탐색합니다.
2. 목표 근처에서는 Reeds–Shepp analytic expansion으로 전진·후진 곡선을 직접 연결합니다.
3. 마지막에는 조향각 0, 목표 yaw 고정, R 기어인 **직선 terminal dock**을 붙여 슬롯 중심으로 후진합니다.
4. 완성된 기하 경로에 곡률·기어 전환·가감속 한계를 반영해 각 점의 목표 속도를 만듭니다.

실행 중에는 처음 만든 경로를 현재 ego 좌표로 계속 재투영하고, 추종기가 `TRACK → INSERT → ALIGN → STOP` 단계로 조향·가속·브레이크 명령을 계산합니다. 마지막 점에 한 번 가까워졌다는 이유로 완료하지 않고, 위치·종방향·횡방향·yaw·저속 조건을 **8 tick 연속** 만족해야 주차 완료로 판정합니다. 경로 추종이 시작된 뒤에는 고정된 주행 종료 시간 대신 이 최종 정렬 조건을 만족할 때까지 계속 제어합니다.

#### 2-2. HJBA*: HJ 도달가능성과 연결 상태를 사용하는 양방향 탐색

현재 mode 2는 역방향 primitive 트리를 BRT라고 부르던 근사 구현이 아닙니다. 논문의 `(x,y,θ)` Dubins 시스템과 HJI variational inequality를 3차원 level-set 격자에서 직접 풀어 목표 기준 backward reachable tube를 만듭니다. 격자는 `41×41×72`, 위치 `0.5m`, yaw `5°`, 시간 범위 `8초`이며, 단조 semi-Lagrangian 방식으로 계산한 BRT는 목표 자세가 바뀌어도 회전·이동해 재사용합니다.

현재 BEV의 장애물 픽셀은 각각 볼록 사각형으로 보고 Tesla 직사각형 차체와의 최소 signed distance를 계산합니다. 이는 논문의 두 convex polytope 거리 QP와 같은 문제를 사각형 전용 폐형식으로 푼 것입니다. `BRT ∩ signed-distance>0`에서 논문과 같이 최대 20개 connected state를 균일 샘플링합니다.

각 connected state마다 시작점 쪽 forward search와 목표점 쪽 backward search를 수행합니다. 두 탐색 모두 connected state를 향하고 매 확장마다 collision-free Reeds–Shepp 연결을 시도합니다. forward search는 전진 primitive가 모두 막힌 경우에만 최대 조향 후진을 사용하고, backward search는 좁은 목표 주변을 위해 전·후진을 모두 사용합니다. 비용은 별도의 후진·조향·기어 패널티 없이 누적 primitive 길이만, 휴리스틱은 논문의 diagonal distance만 사용합니다. 최대 12개 스레드로 20개 연결 상태 분기를 계산하고 가장 짧은 성공 경로를 선택합니다.

CARLA의 센서 점유맵은 매번 변하므로 동역학에만 의존하는 BRT는 캐시하고, 장애물에 의존하는 안전집합 교집합은 현재 BEV마다 다시 계산합니다. 공통 직선 terminal dock과 폐루프 추종기는 planner 바깥의 CARLA 실행 어댑터로 유지합니다.

#### 2-3. Li-FTHA Iterative OCP: 유도 경로와 corridor를 함께 개선하는 최적화

숫자키 `3`은 먼저 제한 시간 Hybrid A*를 수행합니다. 성공하지 못해도 goal-to-go가 가장 작은 best-so-far까지의 경로를 보존하고, 거기서 목표까지 팽창 지도 위 2D A*를 연결해 논문의 fault-tolerant Hybrid A* 유도 경로를 만듭니다.

Tesla 차체는 논문 식대로 전·후 두 원으로 덮고, 각 원 반지름만큼 장애물을 팽창합니다. 유도 경로의 매 waypoint에서 전·후 원 중심을 포함하는 축정렬 local box를 생성합니다. 상태·제어·두 원 중심·총 시간을 최적화하되 자전거 운동학과 차체 기하 관계를 외부 페널티로 옮겨, 각 intermediate OCP에는 corridor를 포함한 box constraint만 남깁니다.

CasADi/IPOPT로 구한 해를 다음 반복의 warm start로 사용하고 그 해를 따라 corridor를 다시 만듭니다. 수렴한 결과는 5cm 간격으로 조밀화해 Tesla 실제 직사각형과 장애물 셀을 다시 검사한 후에만 CARLA 추종기로 전달합니다. 기존 LA3T* 코드는 `--parking-planner la3t_star`로 별도 선택할 수 있습니다.

동일 Tesla 자세·목표·장애물에서 5회 반복한 planner-only 측정에서는 Hybrid A*가 전체 플래너 단계 중앙값 `2.236초`, Li-FTHA가 `2.909초`였습니다. Li-FTHA는 더 짧은 안내 경로를 만들었지만 복잡한 우회 장면의 성공률과 계산시간은 현재 Hybrid A*가 우세했습니다. 조건과 실패를 포함한 결과는 [Hybrid A*와 Li-FTHA 동일 자세 속도 비교](docs/PLANNER_SPEED_BENCHMARK_20260803_KR.md)에 정리했습니다.

### 3. Q-learning: 보행자를 보고 주차 제어를 멈추는 방법

#### 먼저 LiDAR로 보행자 상태를 만든다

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

Semantic tag와 actor ID는 CARLA 시뮬레이터 메타데이터입니다. 따라서 이 부분은 실제 센서용 point-cloud detector가 아니라 CARLA에서 동적 정지 제어 구조를 검증하기 위한 구현입니다. 차량·정적 물체는 공통 planner 점유에는 사용하지만 Q-learning 동적 track에는 보행자만 전달합니다.

#### Q-table이 `normal`과 `stop` 중 하나를 고른다

현재 Q-learning은 선택한 planner의 기본 경로 추종 제어를 진행할지 결정하는 이진 stop gate입니다.

| 행동 | 뜻 | 차량에 적용되는 제어 |
|---|---|---|
| `normal` | 강화학습이 개입하지 않음 | 현재 경로 추종기의 throttle·steer·brake 유지 |
| `stop` | 정지 게이트 닫힘 | `throttle=0`, `brake=1.0`, 현재 조향 유지 |

`17,280개 상태`는 차량 주변을 17,280개 좌표 칸으로 나눈 뜻이 아닙니다. TTC, 진행 방향 거리, 횡방향 위치와 움직임, ego 속도, 전진/후진, 여유 거리, 보행자 수를 구간화해 만든 **17,280가지 상황 조합**입니다.

```text
TTC 4 × 진행 거리 4 × 횡 위치 5 × 횡 움직임 4
× ego 속도 3 × 전진/후진 2 × 여유 거리 3 × 트랙 수 3
= 17,280 states

17,280 states × 2 actions = 34,560 Q values
```

연속된 LiDAR 추적 결과는 81차원 observation으로 정리한 뒤 위 구간 조합의 상태 번호 하나로 바꿉니다. 학습 중에는 epsilon-greedy로 `normal/stop`을 탐색하고 다음 식으로 Q 값을 갱신했습니다.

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

식의 의미는 간단합니다. 현재 행동의 Q 값을 `이번에 받은 보상 + 다음 상태에서 얻을 수 있는 가장 큰 미래 Q 값` 쪽으로 `alpha=0.12`만큼 이동합니다. `gamma=0.99`이므로 바로 다음 순간뿐 아니라 이후의 안전한 진행도 중요하게 봅니다.

핵심 보상은 위험한데 `stop`하면 `+8`, 위험한데 `normal`이면 `-18`, 안전한데 계속 `stop`하면 `-1`, 안전하게 `normal`이면 `+0.15`입니다. 그래서 위험한 진행과 불필요한 정지를 모두 감점합니다. 학습 초기에 TTC 기반 전문가 step 50,000개로 Q-table을 먼저 채우고, 이어서 epsilon-greedy 250,000 step으로 탐색했습니다. 이 전문가는 초기 학습 신호를 만드는 역할이고, 저장된 Q-table의 실제 추론 행동은 `argmax Q(state)`가 정합니다.

CARLA 추론 중에는 Q 값을 다시 업데이트하거나 무작위 탐색하지 않습니다. 현재 상태에서 Q 값이 큰 행동을 완전 greedy하게 선택하며, 결과가 `stop`이면 다음과 같이 최종 제어를 바꿉니다.

```text
선택 planner의 경로 추종 기본 명령: throttle, steer, brake

Q = normal  → 기본 명령 그대로 VehicleControl에 전달
Q = stop    → throttle = 0, brake = 1.0, steer = 기본 조향 유지
```

보행자가 지나가 상태가 안전한 구간으로 바뀌고 `normal`의 Q 값이 다시 커지면, 정지 전에 따라가던 경로 제어를 이어갑니다. 자세한 상태 구간과 보상은 [Q-learning Stop Gate 문서](docs/Q_LEARNING_STOP_GATE_KR.md)에 정리되어 있습니다.

Q 체크포인트가 없으면 추론기 시작을 중단합니다. 실행 중 Q 출력이 두 액션 형식과 다르면 `brake=1.0`의 fail-closed 정지를 적용합니다.

## 잘 구현됐는지 어떻게 확인했나

### 고정 주차 벤치마크

아래 96회 수치는 기준 모드인 `1=Hybrid A*`로 측정한 기존 대규모 결과입니다. 현재 HJBA*는 대표 4개 episode에서 진단 비교했으며, LA3T*와 현재 HJBA*의 96회 규모 평가는 아직 별도로 수행하지 않았습니다.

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

이 결과는 보행자 전용 합성 학습 환경의 500 episode 평가입니다. 보행자가 계속 경로를 막아 `stop` 상태가 유지되면 timeout이 될 수 있습니다. 실제 실행 화면과 영상은 CARLA 통합이 작동한다는 사례이고, 위 합성 수치를 CARLA 안전 성능으로 그대로 해석하면 안 됩니다.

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

HOPE 원본 Pygame/Tactics2D 소스는 upstream submodule로 고정하고, 이 저장소의 Tesla Model 3·20m BEV·학습 재개·고속 렌더링 변경은 재현 가능한 patch로 관리합니다. 처음 clone한 뒤 다음을 한 번 실행합니다.

```powershell
git submodule update --init --recursive
.\setup_hope_tesla.ps1
```

학습 체크포인트와 실행 로그는 GitHub에 포함하지 않습니다. README의 체크포인트 경로에 별도로 배치한 뒤 학습 또는 추론을 시작합니다.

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

- 보행자가 경로를 계속 막으면 차량도 정지 상태를 유지할 수 있습니다.
- 보행자 예측은 일정 속도 모델이므로 급가속과 갑작스러운 방향 전환 의도를 예측하지 않습니다.
- Q-table은 17,280개 상태 중 1,807개를 학습에서 방문했습니다. 미방문 상태와 sim-to-real 차이가 남아 있습니다.
- Semantic LiDAR의 class와 actor ID는 CARLA 메타데이터이므로 실제 차량 적용에는 별도 3D 보행자 검출기가 필요합니다.
- 이 저장소는 CARLA 연구·검증용이며 실제 차량의 안전 운용을 보장하지 않습니다.

## 상세 문서

- [최신 통합 추론기 사양](docs/LATEST_INFERENCE_SPEC_KR.md)
- [Q-learning 상태·보상·학습·실시간 적용](docs/Q_LEARNING_STOP_GATE_KR.md)
- [CVT·LiDAR·Hybrid A* 전체 구조](docs/CVT_HYBRID_ASTAR_ROLLING_BEV_AUTOPARK_ARCHITECTURE_KR.md)
- [CVT 후처리와 ego 차량 제원](docs/CVT_INFERENCE_POSTPROCESS_EGO_VEHICLE_SPEC_KR.md)
- [CARLA 주차 벤치마크 프로토콜](docs/PARKING_BENCHMARK_KR.md)
- [Model 5 고정 96회 원본 결과](docs/results/MODEL5_EPOCH22_TSR_PRIORITY_CORE96_20260721.md)
