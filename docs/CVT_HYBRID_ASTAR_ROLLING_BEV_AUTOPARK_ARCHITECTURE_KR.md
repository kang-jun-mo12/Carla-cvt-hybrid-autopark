# CVT 추론 기반 Hybrid A* Rolling-BEV 자동주차 구조

작성 기준일: 2026-07-28
대상 월드: CARLA `Town05`  
대상 차량: `vehicle.tesla.model3`  
실행기: `scripts/run_caa_grid_cvt_parking_inference.py`

## 1. 목적

이 시스템은 CARLA 차량의 전·후·좌·우 카메라로 빈 주차 슬롯과 주변 차량을 인식하고, 사용자가 BEV 화면에서 선택한 슬롯까지 Hybrid A* 궤적을 생성한 뒤, 생성된 궤적을 현재 ego 기준 rolling-BEV 상대좌표로 추종해 자동주차한다. Semantic LiDAR 보행자 트랙은 2액션 Q-learning 정지 게이트에 입력된다.

핵심 원칙은 다음과 같다.

- CVT 추론과 주차 경로 생성은 서로 분리한다.
- 사용자가 클릭한 `free_slot`만 목표로 사용한다.
- 궤적은 추론 순간의 상대좌표 `BEV₀`에 보관한다.
- CARLA 월드 경로 배열을 추종 기준으로 저장하지 않는다.
- 매 20Hz tick에 `BEV₀` 궤적을 현재 ego BEV로 다시 투영한다.
- 실제 차량 오차를 매 tick 보정하는 폐루프 추종을 사용한다.
- 동적 장애물 제어는 Q-learning의 `normal/stop`만 사용하고 별도 규칙 기반 safety shield는 두지 않는다.

## 2. 전체 구조

```mermaid
flowchart TD
    A[CARLA Tesla Model 3] --> B[전·후·좌·우 RGB 카메라]
    B --> C[CAA-grid CVT 추론 워커]
    C --> D[주차/차량 segmentation]
    C --> E[주차 슬롯/차량 polygon]
    E --> F[free_slots 판정]
    F --> G[사용자가 BEV에서 초록 슬롯 클릭]
    D --> H[선택 슬롯 기준 장애물 BEV]
    E --> H
    G --> H
    H --> I[정밀 Hybrid A*]
    I --> J[정렬 접근 자세]
    J --> K[직선 후진 도킹]
    I -. 정렬 도킹 실패 .-> L[선택 슬롯 직접 연결 fallback]
    K --> M[BEV₀ 궤적]
    L --> M
    M --> N[현재 ego BEV로 매 tick 재투영]
    N --> O[Pure Pursuit + 계획 조향 + yaw 보정]
    O --> P[Ackermann/CARLA steer 변환]
    N --> Q[곡률 기반 속도·기어 제어]
    A --> S[128채널 Semantic LiDAR]
    S --> T[보행자 추적·TTC·상태 이산화]
    T --> U[Q-table normal / stop]
    P --> V[Q stop gate]
    Q --> V
    U --> V
    V --> R[VehicleControl]
    R --> A
```

## 3. 실행 프로세스

기본 실행 명령은 다음과 같다.

```powershell
powershell.exe -ExecutionPolicy Bypass -File `
  .\run_caa_grid_cvt_parking_inference.ps1 `
  --worker-mode windows
```

실행 시 두 프로세스가 동작한다.

1. CARLA Python 3.7 메인 프로세스
   - 센서 생성
   - Pygame UI
   - 키·마우스 입력
   - 경로 계획
   - 경로 추종
   - `carla.VehicleControl` 적용
2. Python 3.11 CVT 워커
   - GPU 체크포인트 로드
   - 4카메라 전처리
   - CVT 순전파
   - segmentation 및 polygon 후처리

워커 기본 포트는 `127.0.0.1:47673`이다. Python 실행기와 워커의 기본 체크포인트는 모두 Model 5로 고정하며 UI에서 다른 모델로 전환하지 않는다. Model 5는 전체 날씨 통합 데이터로 학습한 `caa_grid_cvt_parking_v2l_resnet_polygiou_combined_full_stage3_20260719/best.pt`이고, 현재 배포 기준 저장 epoch는 22, 검증 손실은 `0.0434913214`이다.

## 4. 사용자 입력 상태 흐름

### 4.1 `R` 입력

`R`을 누르면 차량을 먼저 제동한다.

```text
throttle = 0
brake    = 1
steer    = 0
```

차량이 정지된 기준 자세에서 최신 4카메라 프레임을 워커로 전송한다. 이때 아직 경로를 생성하지 않는다.

### 4.2 CVT 추론 완료

CVT가 반환한 `free_slots`를 오른쪽 BEV 패널에 밝은 초록색으로 표시한다. 화면에는 다음 안내가 표시된다.

```text
CLICK A GREEN FREE SLOT
```

선택 대기 중에도 브레이크를 유지한다. 따라서 추론 시점과 슬롯 클릭 시점 사이에 차량 기준 좌표가 달라지는 것을 막는다.

### 4.3 슬롯 선택

사용자가 초록 polygon 내부를 왼쪽 클릭하면 픽셀 좌표를 BEV 좌표로 변환한다.

```text
x = x_max - (pixel_y - top) / height × (x_max - x_min)
y = y_min + (pixel_x - left) / width × (y_max - y_min)
```

클릭점이 포함된 `free_slot`을 선택한다. polygon 경계에서 클릭하기 어려운 경우 중심점 0.65m 이내까지 허용한다.

점유 슬롯 fallback은 자동주차에서 금지한다. 가장 가까운 슬롯을 자동으로 선택하지 않으며 클릭된 슬롯 객체가 경로 생성기의 `target_slot`으로 직접 전달된다.

### 4.4 실행 중 날씨 변경

`C`를 누르면 CARLA 0.9.15에서 제공되는 다음 날씨 프리셋으로, `Shift+C`를 누르면 이전 프리셋으로 이동한다. 맑음, 흐림, 젖은 노면, 약·중·폭우, 일몰, 야간, 먼지폭풍 프리셋을 지원한다.

날씨 변경은 `world.set_weather()`로 즉시 적용하며 진행 중인 경로와 제어기 상태는 유지한다. 현재 프리셋 이름은 Pygame CVT 창, top-down 창, `inference_log.csv`의 `weather` 열에 기록된다. 날씨 변경 후 `R`을 누르면 변경된 카메라 영상으로 CVT를 추론한다.

### 4.5 Top-down 우클릭 객체 생성·삭제

Top-down OpenCV 창에서 마우스 오른쪽 버튼을 누르면 클릭 픽셀을 현재 top-down 카메라 transform과 FOV로 월드 ray로 변환한다. 도로·차선·보도·지면·terrain raycast 결과로 동일한 `(x, y)`의 지면 높이를 보정한 뒤 입력 modifier에 맞는 actor를 생성한다.

| 입력 | 동작 |
|---|---|
| 우클릭 | 화면 가로 방향 ±2m 왕복 보행자 |
| `Alt` + 우클릭 | 정지 보행자 |
| 휠 클릭 | 정지 보행자 |
| `Shift` + 우클릭 | 정지 차량 |
| `Alt+Shift` + 우클릭 | 콘 |
| `Alt+Ctrl` + 우클릭 | 화분 |
| `Ctrl` + 우클릭 | 가장 가까운 클릭 생성 객체 삭제 |

이동 보행자는 `controller.ai.walker` 대신 `WalkerControl`을 사용하며 클릭 지점을 중심으로 짧은 선분 양 끝에서 방향을 반전한다. 정지 보행자는 속도를 0으로 유지한다. 생성 차량과 prop도 목표 속도를 비활성화한다. 생성 객체는 top-down 화면의 actor 표식으로 확인할 수 있으며 추론기 종료 시 모두 제거된다. 클릭 위치가 다른 actor 또는 구조물과 충돌하면 위치를 옮겨 생성하지 않고 `spawn position is blocked`를 표시한다.

### 4.6 추론 성능을 보존하는 표시 전용 색상 보정

기존 수집·학습·추론 파이프라인은 CARLA BGRA 프레임을 역사적으로 RGB 순서의 배열에 저장하면서 변수와 API에서는 BGR로 취급해 왔다. 현재 Model 5는 이 채널 관례로 생성된 학습 이미지와 동일한 live 전처리를 사용하므로 `preprocess_images_bgr()`의 입력 변환은 변경하지 않는다.

사람이 보는 출력만 `camera_color_display.py`에서 분리해 보정한다.

- Pygame 4카메라와 PIL 스냅샷 패널: legacy 배열을 RGB로 직접 표시
- OpenCV Top-down: legacy RGB 배열을 BGR로 변환한 후 표시
- CVT worker 입력: 기존 채널 순서 유지

따라서 서버 화면과 추론기 화면의 빨강·파랑 반전을 제거하면서 체크포인트의 입력 분포는 바꾸지 않는다.

### 4.7 동기 semantic LiDAR

`L` 키로 128채널 semantic ray-cast LiDAR를 켜거나 끈다. 켜진 상태에서 `R`을 누르면 CVT 카메라 프레임과 같은 CARLA frame 이상의 LiDAR 샘플을 기다린 뒤 ego 좌표계 `200×200`, `0.1m/pixel` BEV로 변환한다.

LiDAR 점은 semantic tag와 actor ID를 함께 사용해 `static`, `vehicle`, `pedestrian`, `dynamic`으로 분류한다. Town 환경의 차량 반환점과 정적·비차량 점유는 경로 계획 내부 계층에 남기되, 사용자 BEV에는 보행자만 자홍색으로 표시한다. ego 차체 내부 점, 바닥·도로·차선·하늘·물은 장애물 계층에서 제외한다.

## 5. CVT 출력

CVT 워커는 다음 정보를 반환한다.

- `seg_mask[0]`: 주차 영역 segmentation
- `seg_mask[1]`: 차량 segmentation
- `raw_detections`: 원시 polygon 검출
- `detections`: 후처리된 polygon 검출
- `slots`: 주차 슬롯 목록
- `vehicles`: 차량 목록
- `free_slots`: 점유되지 않은 슬롯 목록
- 각 객체의 `center_xy`, `polygon_xy`, `score`, `yaw_deg`, `length`, `width`

라이브 BEV 규격은 다음과 같다.

| 항목 | 값 |
|---|---:|
| 크기 | `200 × 200` |
| x 범위 | `[-10m, +10m]` |
| y 범위 | `[-10m, +10m]` |
| 해상도 | `0.1m/pixel` |
| x축 | ego 전방 |
| y축 | ego 오른쪽 |
| yaw=0 | ego 전방 |

오프라인 데이터의 packed 8채널 BEV와 좌표·차량 표현은 같지만, 라이브 경로 생성기는 packed cache를 읽지 않는다. 라이브 CVT의 차량 segmentation·polygon과 동기 semantic LiDAR의 비차량 객체 계층, 선택 슬롯 polygon으로 필요한 장애물·목표 계층을 즉시 구성한다.

## 6. 장애물 BEV 생성

경로 계획 장애물은 두 계층을 합성한다.

1. CVT `seg_mask[1]`과 명시적 차량 polygon
2. 동기 semantic LiDAR의 내부 점유와 보행자 객체

BEV 화면에는 CVT 차량 polygon만 표시하고 LiDAR 차량 반환점은 그리지 않는다. LiDAR 차량 category는 내부 필터링·점유 합성과 통계에만 유지하며, Q-learning의 동적 트랙 입력에는 보행자만 전달한다.

### 6.1 ego self-mask 제거

CVT가 ego 차량을 차량 segmentation으로 예측할 수 있으므로 시작 차량 주변 영역은 제거한다.

### 6.2 선택 free-slot 내부 segmentation halo 제거

인접 차량의 dense segmentation이 빈 슬롯 안으로 몇 픽셀 번지는 경우가 있다. 선택 슬롯이 `free_slot`이면 슬롯 내부의 dense vehicle mask를 먼저 지운다.

그 후 명시적으로 검출된 모든 차량 polygon을 다시 장애물로 채운다.

```text
vehicle segmentation
→ 선택 free-slot 내부 halo 제거
→ 명시적 vehicle polygon 복원
→ ego self-mask 제거
```

따라서 segmentation 노이즈는 줄이지만 실제 검출 차량 polygon은 삭제하지 않는다.

### 6.3 LiDAR 필터·팽창과 슬롯 재판정

LiDAR 점은 높이 범위와 connected-component 최소 점 수를 적용한 뒤 안전 여유만큼 원형 팽창한다. 선택 가능한 슬롯 내부에 설정된 최소 LiDAR cell 수 이상의 비차량 객체가 있으면 해당 슬롯을 `occupied_by_lidar_object=true`로 바꾸고 `free_slots`에서 제거한다.

선택 슬롯의 CVT vehicle halo를 지우는 처리는 LiDAR 합성보다 먼저 수행한다. 따라서 슬롯 내부에 실제 보행자나 prop이 있으면 CVT halo 정리 과정에서 삭제되지 않는다.

### 6.4 안전 경로와 물리 여유 복구 경로

기본 탐색은 팽창된 LiDAR 비차량 장애물 계층을 사용한다. 이 계층으로 경로가 없을 때만 실제 차량 외곽을 유지한 채 LiDAR 인공 팽창을 제거한 `physical_clearance_detour` 복구 탐색을 수행한다.

라이브 차량 모델에는 별도의 차체 팽창을 더하지 않고 실제 Tesla Model 3 외곽, 9개 collision circle과 raster cell 반대각선의 50%를 사용한다. 복구 탐색은 물리 차량 크기를 줄이지 않는다.

## 7. Tesla Model 3 기하

경로 계획과 추종은 후륜축 기준 bicycle model을 사용한다.

| 항목 | 값 |
|---|---:|
| 차체 길이 | `4.791780m` |
| 차체 폭 | `2.163450m` |
| 휠베이스 | `3.004647m` |
| 후륜축 local x | `-1.386417m` |
| 후륜축에서 bbox 중심 | `1.415637m` |
| 트랙 폭 | `1.666828m` |
| 앞바퀴 최대 조향 | `70°` |
| 계획 bicycle 최대 조향 | 약 `56.21°` |
| 최소 후륜축 회전반경 | 약 `2.01m` |

경로 state의 `(x, y)`는 차량 중심이 아니라 후륜축 좌표다.

## 8. 목표 자세 후보 생성

선택 슬롯 polygon의 장축으로 목표 yaw를 계산한다. 장축의 `yaw`와 `yaw+π` 중 슬롯 중심에서 현재 ego 위치, 즉 통로 쪽을 향하는 방향 하나만 차량의 최종 전방으로 확정한다. 반대 방향은 전면주차 자세이므로 경로 품질 경쟁과 fallback에서 모두 제외한다.

```text
aisle_vector = ego_center - slot_center
reverse_goal_yaw = argmax(dot([cos(yaw), sin(yaw)], aisle_vector))
```

결과에는 `reverse_parking_enforced=true`, 선택 방향의 `reverse_aisle_score_m`, 제외한 `rejected_front_in_yaw_deg`를 기록한다.

목표 중심은 기본적으로 선택 슬롯 중심이다. 라이브 검출 오차와 BEV 경계 슬롯을 처리하기 위해 다음 후보도 사용한다.

- 차체가 BEV 경계를 넘으면 중심을 경계 안쪽으로 clamp
- 슬롯 횡방향 `±0.12m`
- 슬롯 종방향 `±0.15m`

원래 슬롯 중심과 가까운 후보를 우선한다. 결과에는 다음 값을 기록한다.

- `selected_slot_center_xy`: 사용자가 클릭한 슬롯 중심
- `goal_center_xy`: 실제 경로가 향하는 보정 목표 중심
- `goal_offset_m`: 두 중심 사이의 거리

선택 슬롯이 차량보다 작아도 슬롯 크기만으로 경로를 거부하지 않는다.

```text
slot_fit_enforced = false
vehicle_inside_selected_slot = 실제 포함 여부 기록값
```

## 9. Hybrid A* 궤적 생성

### 9.1 상태

Hybrid A* 상태는 다음과 같다.

```text
state = [rear_x, rear_y, yaw, direction, bicycle_steer]
```

- `direction = +1`: 전진
- `direction = -1`: 후진
- 위치 단위: m
- yaw·steer 단위: rad

### 9.2 운동 모델

각 motion primitive는 exact bicycle integration을 사용한다.

```text
curvature = tan(steer) / wheelbase
yaw_next  = yaw + signed_distance × curvature
```

직선과 곡선 구간을 0.1m 간격으로 적분한다.

### 9.3 탐색 설정

| 설정 | 값 |
|---|---:|
| XY 해상도 | `0.25m` |
| yaw 해상도 | `5°` |
| primitive 길이 | `0.60m` |
| 적분 간격 | `0.10m` |
| 조향 샘플 | `7` |
| 최대 expansion | `80,000` |
| 라이브 계획 시간 | `6.0s` |

비용에는 다음 항목이 포함된다.

- 이동 거리
- 후진 가중치
- 기어 전환 비용
- 조향 크기
- 조향 변화량
- 장애물 근접 비용

장애물-aware 2D Dijkstra heuristic과 Reeds–Shepp analytic expansion을 함께 사용한다.

## 10. 종단 정렬과 직선 후진 도킹

목표 중심에 한 번에 연결하지 않고 다음 두 단계로 나눈다.

1. Hybrid A*로 목표 yaw와 같은 정렬 접근 자세까지 이동
2. 조향 0, yaw 고정, R 기어로 목표까지 직선 후진

라이브 도킹 거리 후보는 다음과 같다.

```text
2.40m, 2.00m, 1.60m, 1.20m, 0.90m, 0.70m
```

최소 허용 연속 후진 도킹 길이는 1.15m다. 따라서 0.90m와 0.70m 후보는 실제 성공 경로로 채택되지 않는다. 각 후보의 접근 자세부터 목표까지 전체 차체 충돌을 먼저 확인하고, 긴 도킹 후보부터 시도한다.

### 10.1 선택 슬롯 직접 연결 fallback

정렬 접근 자세를 찾지 못하면 선택 슬롯이 권위 있는 목표라는 조건에 따라 직접 Hybrid A*/Reeds–Shepp 연결을 추가로 시도한다.

이 fallback은 다음을 완화한다.

- 마지막 직선 후진 형식

fallback도 다음 후진주차 조건은 반드시 만족해야 한다.

- 최종 차량 전방이 통로 쪽인 단일 목표 yaw
- 최종 state의 기어가 R
- 마지막 연속 후진 구간이 1.15m 이상

다음은 완화하지 않는다.

- 명시적 차량 충돌
- BEV 외부 경계 충돌
- 차량 조향 한계

fallback 결과의 `terminal_dock.mode`는 `reverse_only_selected_slot_fallback`이다. 조건을 만족하는 후진 경로가 없으면 전면주차 경로를 대신 반환하지 않고 계획 실패를 반환한다.

## 11. 생성 궤적 표현

성공한 궤적은 추론 순간의 `BEV₀` 좌표로 보관한다.

```text
bev0_states = [
  [rear_x, rear_y, yaw, direction, steer],
  ...
]
```

경로 추종기는 다음 세 항목만 보관한다.

- `bev0_states`
- `bev0_target_polygon`
- `bev0_origin_pose`: 추론 순간 CARLA ego pose

월드 좌표로 변환한 경로점 배열은 보관하지 않는다.

## 12. BEV₀에서 현재 ego BEV로 재투영

추론 순간 차량 자세를 `B₀`, 현재 차량 자세를 `Bₜ`라고 한다.

CARLA pose 차이로 현재 차량의 `BEV₀` 상대 이동을 구한다.

```text
Δp₀ = R(-ψ₀) × (p_W,t - p_W,0)
Δψ  = wrap(ψ_W,t - ψ_W,0)
```

`BEV₀` 경로점 `p₀`를 현재 ego BEV로 변환한다.

```text
p_t   = R(-Δψ) × (p₀ - Δp₀)
yaw_t = wrap(yaw₀ - Δψ)
```

전개하면 다음과 같다.

```text
dx = path_x_BEV0 - Δx
dy = path_y_BEV0 - Δy

path_x_current =  cos(Δψ) × dx + sin(Δψ) × dy
path_y_current = -sin(Δψ) × dx + cos(Δψ) × dy
```

현재 ego BEV에서 차량 actor 원점과 yaw는 항상 `(0, 0, 0)`이다. 따라서 후륜축은 매 tick 다음 고정 좌표를 사용한다.

```text
current_rear = (-1.386417m, 약 0m, 0rad)
```

이 고정 후륜축과 재투영된 경로 사이의 오차로 제어한다.

## 13. 경로 구간과 기어

경로 state의 `direction`이 바뀌는 지점을 기준으로 구간을 나눈다.

```text
segment 1: D
segment 2: R
segment 3: D
...
```

각 tick에서 현재 구간 내부의 가장 가까운 경로 index를 찾는다. 진행 index는 뒤로 돌아가지 않으며 기어 전환점을 건너뛰지 않는다. 경로가 서로 가까워지는 지점에서 먼 미래 index로 건너뛰지 않도록 현재 진행점의 뒤 3개 state와 앞쪽 누적 경로 길이 2.0m 안에서만 검색한다.

기어 전환점 0.38m 이내에 도달하면 다음 순서로 동작한다.

1. throttle 0
2. brake 1
3. 속도 0.35km/h 이하 확인
4. 4 tick 정지 유지
5. D/R 전환
6. 다음 segment 추종

## 14. Rolling-BEV Pure Pursuit

가장 가까운 점에서 경로를 따라 lookahead 거리만큼 앞선 점을 선택한다.

```text
lookahead = clamp(0.65 + 0.07 × speed_kmh, 0.65, 1.35)
```

최종 주차 segment의 남은 경로가 1.8m 이하가 되면 lookahead를 최대 0.45m로 제한한다.

Pure Pursuit bicycle 조향은 현재 후륜축 기준 목표점의 횡방향 오차로 계산한다.

```text
δ_pp = atan2(2 × wheelbase × local_y, lookahead_distance²)
```

최종 bicycle 조향은 세 성분을 합친다.

```text
δ = 0.72 × δ_pp
  + 0.18 × δ_HybridAStar
  + 0.38 × direction × yaw_error
```

- Pure Pursuit: 위치 오차 보정
- Hybrid A* steer: 계획 곡률 feed-forward
- yaw 보정: 방향 오차 안정화
- `direction`: 후진 시 yaw 보정 부호 반전

## 15. Ackermann 및 CARLA steer 변환

계산된 `δ`는 rear-axle bicycle 조향각이다. CARLA `VehicleControl.steer`는 앞바퀴 조향 비율이므로 바로 사용할 수 없다.

변환 순서는 다음과 같다.

```text
bicycle steer
→ 회전반경
→ Ackermann 안쪽 앞바퀴 각
→ 속도별 steering curve
→ CARLA steer [-1, 1]
```

속도별 steering scale은 차량 물리 설정과 같은 곡선을 사용한다.

| 속도 | scale |
|---:|---:|
| 0km/h | 1.0 |
| 20km/h | 0.9 |
| 60km/h | 0.8 |
| 120km/h | 0.7 |

## 16. 속도·가속·감속 제어

Hybrid A*가 만든 `[x, y, yaw, direction, steer]` 기하 경로는 라이브 실행 전에 `speed_time_parameterized_v1` 궤적으로 시간 매개화한다. 각 state에는 별도의 trajectory record로 다음 값이 연결된다.

```text
distance_m
remaining_distance_m
time_s
target_speed_kmh
signed_target_speed_kmh
target_acceleration_mps2
curvature_1pm
lateral_acceleration_mps2
phase
```

속도 상한은 전진/후진 기본 속도, 현재 조향 비율, CARLA steering curve에서 가능한 조향 속도, 횡가속도 `0.85m/s²` 제한 중 가장 작은 값으로 계산한다. 이후 전방 패스로 최대 가속도 `1.0m/s²`, 후방 패스로 최대 감속도 `1.3m/s²`를 적용한다. 기어가 바뀌는 cusp와 최종 state의 목표 속도는 0이며, 마지막 segment의 남은 거리 1.8m부터는 종단 속도를 적용한다.

추종기는 더 이상 기하 경로에 고정 기본 속도를 사후 적용하지 않는다. lookahead target state에 연결된 `target_speed_kmh`를 직접 사용하며, 실제 yaw 오차가 남아 있을 때만 런타임 `ALIGN` 속도 상한을 추가 적용한다.

기본 목표 속도는 다음과 같다.

| 구간 | 목표 속도 |
|---|---:|
| 전진 | `7.5km/h` |
| 후진 | `5.0km/h` |
| 종단 삽입 | `2.0km/h` |
| 종단 자세 정렬 | `1.4km/h` |

계획 조향이 클수록 자동 감속한다.

```text
steer_ratio = abs(steer) / max_steer
target_speed = base_speed / (1 + 1.6 × steer_ratio)
```

최종 segment의 남은 경로가 1.25m 이하이면 종단 삽입 속도로 제한한다. 이 구간에서 yaw 오차가 7.5°보다 크면 자세 정렬 속도로 한 번 더 제한한다. Tesla 소프트웨어 제한인 전진 12km/h, 후진 10km/h를 넘지 않는다.

속도 오차로 throttle과 brake를 계산한다.

```text
speed_error = target_speed - current_speed

가속 시:
throttle = clamp(0.12 + 0.11 × speed_error, 0, 0.55)

과속 시:
throttle = 0
brake = clamp(0.14 + 0.12 × (-speed_error), 0, 0.65)
```

## 17. 완료 및 중단 조건

### 17.1 완료

최종 후륜축에 대해 다음 조건을 확인한다.

- 남은 경로 길이 ≤ 0.45m
- 위치 오차 ≤ 0.30m
- yaw 오차 ≤ 7.5°
- 속도 ≤ 0.35km/h

남은 경로와 위치는 허용 범위에 들어왔지만 yaw가 맞지 않으면 제동을 고정하지 않는다. `ALIGN` 상태에서 1.4km/h 이하로 마지막 경로를 계속 추종하며, 위치·yaw·진행 조건을 모두 만족한 뒤에만 최종 제동한다.

완료 시 다음 제어를 유지한다.

```text
throttle   = 0
brake      = 1
hand_brake = true
```

### 17.2 자동 중단

현재 후륜축과 경로 사이의 최소 거리가 1.35m를 넘으면 `AUTO ABORT`하고 제동한다.

### 17.3 사용자 중단

다음 입력은 자동주차를 즉시 해제한다.

- `R` 재입력
- `W`, `S`, `A`, `D`
- `Space`

## 18. 화면 표시

BEV 패널 표시 의미는 다음과 같다.

- 밝은 초록색: 선택 가능한 `free_slot`
- 노란색: 사용자가 선택한 슬롯
- 빨간색: 차량 검출
- 주황색 LiDAR cell: 전체 semantic LiDAR 객체
- LiDAR `S/V/P/D`: static/vehicle/pedestrian/dynamic 분류
- 청록색 경로: 전진
- 주황색 경로: 후진
- `AUTO-BEV`: rolling current-ego BEV 추종 중
- `TRACK`: 일반 접근 구간
- `INSERT`: 종단 저속 삽입 구간
- `ALIGN`: 종단 yaw 정렬 구간

경로와 슬롯은 매 tick 현재 ego BEV로 재투영되므로 차량이 움직이면 화면에서 경로가 차량 반대 방향으로 이동·회전한다.

## 19. 로그

실행 로그는 다음 경로에 생성된다.

```text
run-logs/caa_grid_cvt_live_<timestamp>/
```

주요 파일은 다음과 같다.

- `args.json`: 실행 인자
- `inference_log.csv`: 프레임, 추론 시간, 검출 수, ego pose, 날씨, 모델, LiDAR frame·객체/셀·분류별 점 수·차단 슬롯 수, 상태
- `autopark_control_log.csv`: rolling-BEV 오차, 경로 진행률, 조향·가감속·기어·제어 상태
- `snapshots/*.png`: 4카메라 및 CVT Prediction BEV
- `caa_grid_cvt_worker_*.out.log`: 워커 체크포인트·포트·연결 상태
- `caa_grid_cvt_worker_*.err.log`: 워커 오류

## 20. 주요 코드 위치

| 역할 | 파일 |
|---|---|
| CARLA 실행·UI·R/클릭 상태 | `scripts/run_caa_grid_cvt_parking_inference.py` |
| semantic LiDAR BEV·슬롯 점유 판정 | `scripts/lidar_static_bev.py` |
| 라이브 CVT→Hybrid A* 어댑터 | `scripts/live_cvt_hybrid_astar.py` |
| Rolling-BEV 경로 추종기 | `scripts/carla_hybrid_path_follower.py` |
| 정밀 Hybrid A*·충돌 검사 | `scripts/hybrid_astar_8ch_bev.py` |
| Reeds–Shepp 경로 | `scripts/reeds_shepp_path.py` |
| CVT GPU 워커 | `scripts/caa_grid_cvt_parking_inference_worker.py` |
| 회귀 테스트 | `tests/test_live_cvt_hybrid_autopark.py` |

## 21. 현재 한계

1. CVT 슬롯·차량 추론과 경로 계획용 LiDAR 융합은 `R` 입력 시점의 동기 원샷 결과다.
2. 추종 중 semantic LiDAR 보행자 트랙과 Q 액션은 프레임마다 갱신하지만, Q-learning은 우회 경로를 만들거나 온라인 재계획하지 않는다.
3. CARLA pose는 월드 경로 생성에는 사용하지 않지만 `BEV₀`와 현재 ego BEV 사이의 상대 이동량 계산에는 사용한다.
4. 실제 차량에서 동일 구조를 사용하려면 CARLA pose 대신 wheel odometry, IMU, visual odometry 또는 localization 결과가 필요하다.
5. 슬롯 크기 적합성은 강제하지 않으므로 `vehicle_inside_selected_slot=false`인 경로가 생성될 수 있다.
6. 명시적 차량·BEV 경계 충돌은 계속 hard constraint다.

## 22. 검증 상태

현재 자동 테스트는 다음을 포함한다.

- Tesla Model 3 기하 및 조향 제한
- 선택 슬롯 강제 사용
- 점유 슬롯 거부
- 작은 슬롯 경로 생성
- free-slot 내부 segmentation halo 제거
- 직선 후진 도킹
- 슬롯 양쪽에서 통로 방향 후진주차 yaw 강제
- 직접 연결 fallback의 최종 R 기어·1.15m 연속 후진 검증
- 날씨 프리셋 정렬·현재 날씨 판정·양방향 순환
- 모델 입력 불변 표시 전용 RGB/BGR 보정
- semantic LiDAR static/vehicle/pedestrian/dynamic 분류와 actor ID 보정
- LiDAR 비차량 장애물 합성 및 슬롯 점유 재판정
- LiDAR 물리 여유 복구 경로
- Top-down 이동·정지 보행자, 차량·콘·화분 생성과 삭제
- 17,280-state Q-learning `normal/stop` 선택과 full-brake stop gate
- TTC·근접거리 지표가 Q 결정을 직접 덮어쓰지 않는지 검증
- 전진·후진 명령
- BEV₀ 평행이동 재투영
- BEV₀ 회전·이동 동시 재투영
- 최종 자동 정지

2026-07-28 기준 Model 5·Q-learning 단일 추론의 라이브·플래너·벤치마크 테스트 79개와 동적 추적·Q-learning 테스트 18개, 총 97개가 통과했다.
