# HOPE Original + CARLA CVT 추론기 통합

## 현재 상태

학습이 끝난 `hope_original_pygame_tesla_20m_fast_v2_seed42/SAC_best.pt`를 CARLA CVT 추론기의 다섯 번째 주차 플래너로 연결했다. 실행 중 숫자 `5`를 누르면 `HOPE Original Live (2 Hz CVT)`를 선택한다. Hybrid A*, HJBA*, LA3T*, RL-OGM은 기존 동작과 입력 주기를 그대로 유지한다.

CVT는 다음 두 체크포인트를 사용할 수 있다.

- Model 4: `caa_grid_cvt_parking_v2l_resnet_polygiou_newdata_ext4_ubuntu/best.pt`, epoch 34
- Model 5: `caa_grid_cvt_parking_v2l_resnet_polygiou_combined_full_stage3_20260719/best.pt`, epoch 22

기본값은 Model 5다. 자동 주차와 주차칸 선택이 모두 끝난 대기 상태에서 `M`을 누르면 Model 4와 5를 전환하고 즉시 새 CVT 스냅샷을 계산한다. 평상시에는 현재 모델 하나만 GPU에 유지한다. 안전한 롤백을 위해 교체 모델 로드 순간에만 두 모델이 잠시 공존하고, 로드 성공 직후 이전 모델을 해제한다. 두 756~758 MB 체크포인트를 상시 중복 적재하지 않는다. HOPE 자동 주차 중에는 0.5초 관측 계약이 중간에 바뀌지 않도록 전환을 거부한다.

실제 추론 장면은 기존 CVT UI의 Town05 고정 배치를 사용한다. 목표칸 `(9.81, -32.71)`을 비우고 기존 두 줄의 주변 차량 위치·방향·차종·색상 순서를 매 실행 동일하게 생성한다. 수집용 `spawn_random_parked_vehicles`는 학습 데이터 수집에서만 유지하며 HOPE/Model 5 추론 런처는 명시적으로 `--parked-layout fixed`를 전달한다.

HOPE 라이브 상태 전이는 원본 `ParkingAgent`와 동일하게 유지한다. SAC 정책 행동만 0.5초마다 새 CVT 관측으로 갱신하며, 충돌 없는 Reeds–Shepp suffix가 선택되면 해당 전체 시퀀스를 추종 완료·이탈·충돌 중 하나가 발생할 때까지 고정한다. RS 경로를 0.5초마다 다시 생성해 추종기의 세그먼트와 기어 전환 상태를 초기화해서는 안 된다.

원본 HOPE의 95% 목표-box 중첩을 학습과 CARLA 배포의 RS 종료 판정에 동일하게 사용한다. 이 지점 이후 남은 기하학적 RS 표본까지 강제로 실행하면 이미 주차된 실제 차량이 슬롯 끝 장애물에 닿을 수 있으므로 실행하지 않는다. 라이브 RS의 마지막 1.5m는 0.55~1.60 km/h로 제한하고, 허용 자세에 들어오면 속도가 남아 있어도 다음 구동 명령 대신 즉시 제동한다. 최종 허용 오차는 후륜축 위치 0.22m, 횡 0.16m, 종 0.22m, actor 횡 0.18m, actor 종 0.28m, yaw 3도이다.

체크포인트 SHA-256은 다음과 같다.

```text
58b1b69c07f6d32bb5f8b252fe4fd537dedfe3d25f4e7a80b86276ab76eb2d83
```

원본 2D 환경의 최종 평가는 Normal `100.00%`, Complex `99.95%`, Extrem `99.85%`였다. 이는 원본 2D 시뮬레이터에서의 SAC+RS 성공률이며 CARLA 성공률을 뜻하지 않는다.

## 실행 방법

CARLA 서버가 실행 중일 때 저장소 루트에서 다음을 실행한다.

```powershell
.\start_hope_cvt_inference.cmd
```

추론 화면에서 `R`을 눌러 첫 CVT 추론을 실행한 뒤 초록색 빈 주차칸을 클릭한다. 전용 실행기는 처음부터 HOPE를 선택하므로 숫자 `5`를 다시 누를 필요가 없다. 다른 플래너에서 전환할 때는 `5`를 누른다.

기본 실시간 정책은 공개 HOPE 평가 코드와 같이 확률적으로 샘플링한다. 재현 가능한 평균 행동만 사용하려면 다음 옵션을 추가한다.

```powershell
.\start_hope_cvt_inference.cmd --hope-live-deterministic
```

처음부터 CVT Model 4로 시작하려면 다음과 같이 실행한다.

```powershell
.\start_hope_cvt_inference.cmd --initial-cvt-model 4
```

## HOPE 모드 전용 0.5초 폐루프

HOPE가 선택되어 자동 주차 중일 때만 CARLA 시뮬레이션 시간 0.5초마다 다음 과정을 반복한다. 기본 20 Hz 동기 시뮬레이션에서는 10프레임마다 한 번이다.

```text
현재 4-camera RGB
  -> 현재 CVT parking/vehicle semantic BEV
  -> 같은 시점의 Semantic LiDAR 정적 점유 병합
  -> 처음 선택한 월드 고정 주차칸과 목표 자세를 현재 ego 좌표로 재투영
  -> 원본 HOPE Pygame 관측(BEV, 120-ray LiDAR, Target-5, ActionMask-42) 재생성
  -> 첫 decision: SAC 행동 1개
  -> 이후 decision: 충돌 없는 RS suffix가 있으면 RS, 없으면 SAC 행동 1개
  -> 독립 CARLA 점유 격자로 새 행동/RS 경로 검증
  -> 다음 0.5초 동안 20 Hz HybridPathFollower로 실행
  -> 다시 최신 센서 프레임으로 갱신
```

따라서 이전 구현처럼 첫 CVT 스냅샷을 전체 주차 동안 고정하지 않는다. 차량이 이동하면 장애물·목표의 ego 좌표가 매 decision마다 바뀌고, 최신 CVT와 최신 LiDAR가 새 관측에 반영된다. 사용자가 선택한 주차칸과 정확한 목표 차량 자세는 최초 선택 시 월드 좌표로 고정되므로 rolling BEV 때문에 목표가 차량과 함께 움직이지 않는다.

이 2 Hz 강제 추론은 `hope_live.active`일 때만 발생한다. 플래너 1~4의 수동 `R`, 미리보기, 연속 추론 설정에는 영향을 주지 않는다.

## 제어와 안전 동작

- HOPE의 정책 행동은 원본과 동일한 0.5초 kinematic rollout을 20 Hz 상태열로 반환한다.
- 짧은 SAC 행동 구간은 최종 주차 경로가 아닌 receding horizon이므로 follower에서 `TRACK`으로 처리한다.
- RS suffix로 전환된 구간은 기존 정밀 종단 정렬·삽입 제어를 사용한다.
- 각 새 경로는 CVT+LiDAR 안전 점유 격자의 차량 polygon 충돌 검사기를 통과해야 실행된다.
- HOPE 경로의 독립 검증은 Tesla 실제 OBB와 각 0.1 m 점유 셀의 SAT 교차 검사로 수행한다. Hybrid A*용 0.18 m 추종 margin을 HOPE가 이미 검사한 안전 점유 맵 위에 다시 더하지 않으므로 clearance가 이중 계산되지 않는다.
- 2D에서 RS suffix 끝이 `ARRIVED`가 되어도 현재 CARLA 차량의 도착으로 오인하지 않는다. worker는 fresh reset pose의 HOPE 95% overlap과 rollout 종점 상태를 별도로 반환하고, 현재 pose가 실제로 도착했을 때만 종료한다.
- CVT 슬롯 containment는 0.1 m/cell raster의 최대 2 cell 오차에 해당하는 0.20 m 경계 tolerance를 사용한다. strict 0 m containment도 진단값으로 함께 기록하며 충돌 허용치는 완화하지 않는다.
- 현재 프레임이 안전하지 않거나 유효 행동을 만들지 못하면 차량은 제동하고 다음 0.5초 프레임에서 재시도한다.
- 연속 실패 기본 6회 후에는 fail-closed로 자동 주차를 중단한다.
- 기존 Q-learning 보행자 `normal/stop` gate는 follower가 만든 최종 throttle/brake 위에 계속 적용된다.
- 현재 HOPE는 동적 장애물 우회 정책을 학습한 모델이 아니므로 움직이는 객체에는 Q-learning 정지 기능만 보장한다.

## 입력 계약

| 관측 | 실시간 생성 방식 |
|---|---|
| Semantic RGB BEV | 현재 ego 중심 20 m × 20 m, 200 × 200 점유 장면을 원본 Pygame 색으로 렌더링한 뒤 3 × 64 × 64로 축소 |
| LiDAR | 현재 Pygame 장애물 geometry에서 원본 120-ray, 최대 10 m ray casting |
| Target-5 | 정규화 거리, 목표 bearing cos/sin, 상대 goal yaw cos/sin |
| ActionMask-42 | 학습 때 사용한 Tesla bicycle model과 LiDAR로 계산한 전진 21개·후진 21개 행동 여유 |

CVT RGB 화면을 HOPE CNN에 직접 넣지 않는다. CVT 차량 polygon과 Semantic LiDAR 정적 객체를 200 × 200 안전 점유 장면으로 변환하고, 원본 HOPE가 학습 때 사용한 semantic RGB와 LiDAR 관측을 그 장면에서 다시 만든다.

RGB 변환은 원본 학습 코드와 동일하게 수행한다.

1. 현재 CVT+LiDAR 장애물을 Pygame `OBSTACLE_COLOR=(150,150,150)` polygon으로 그린다.
2. 월드에 고정한 목표 차량 box를 `DEST_COLOR=(69,139,0)`로 그린다.
3. 에피소드 최초 시작 차량 box 테두리를 `START_COLOR=(100,149,237)`로 유지한다.
4. 현재 ego Tesla box를 원본 `COLOR_POOL[0]`으로 그린다.
5. 실제 CARLA에서 지나온 최근 20개 후륜축 자세를 학습 때와 같은 `TRAJ_COLORS` 순서로 그린다.
6. 20 m × 20 m를 200 × 200 RGB로 만든 뒤 흰 배경만 검정으로 바꾸고 `cv2.INTER_AREA`로 64 × 64 축소한다.
7. `0~1`로 스케일하고 HWC에서 `3×64×64` CHW로 변환해 Actor에 입력한다.

0.5초마다 Pygame 환경을 다시 만들더라도 시작 box와 trajectory history는 CARLA 월드 좌표로 보존한 뒤 현재 ego 좌표로 재투영한다. 따라서 fresh CVT를 쓰면서도 학습 RGB의 시간적 표식이 초기화되지 않는다.

## 좌표와 차량 계약

- live BEV: ego 기준 `x=-10~10 m`, `y=-10~10 m`, 200 × 200, 0.1 m/cell
- HOPE 상태 기준점: 후륜축 중심
- 차량: CARLA `vehicle.tesla.model3`
- 길이: 4.7917795 m
- 폭: 2.1634500 m
- wheelbase: 3.0046470 m
- HOPE bicycle 최대 조향: 0.980993 rad
- 정책 decision: 0.5초
- 내부·반환 궤적: 20 Hz

평행 주차 목표 yaw는 선택 슬롯의 두 장축 방향 중 최초 차량이 바라보는 방향에 가까운 한 방향만 사용한다. 직각·대각 주차는 기존 CVT reverse-entry 목표 방향 규칙을 사용한다.

## 성능 예산

동일 CUDA worker에 CVT epoch 22와 HOPE Actor를 함께 올린 warm smoke test 결과는 다음과 같다.

- warm CVT 왕복: 약 96.2 ms
- fresh SAC decision: 약 116.8 ms
- fresh RS decision: 약 133.3 ms
- CVT + HOPE 합계: 약 213~230 ms
- CVT Model 5 → 4 교체: 약 2.49초
- CVT Model 4 → 5 교체: 약 1.56초

현재 장비에서 0.5초 decision budget 안에 들어온다. CARLA가 synchronous mode이므로 inference 중에는 시뮬레이션 프레임이 앞서가지 않는다.

## 검증

```powershell
..\.venv-train311\Scripts\python.exe -m unittest tests.test_advanced_parking_planners tests.test_hope_original_carla_adapter -v
..\.venv-train311\Scripts\python.exe scripts\smoke_test_hope_cvt_worker.py --device auto
```

검증 범위에는 다음이 포함된다.

- 원본 체크포인트 로드와 SAC/RS 단일 decision
- 첫 decision의 RS 비활성화와 이후 RS 허용 순서
- 월드 고정 목표의 현재 ego 재투영
- 0.5초 정책 horizon을 종단 주차로 오인하지 않는 follower 동작
- CVT와 HOPE의 동일 CUDA worker 동시 로드 및 두 번의 최신 CVT 추론
- Python 3.7 CARLA-side 파일 문법 검사

실제 CARLA 성공률과 추종 오차는 여러 CVT 오차·정적 장애물·주차 형상에서 별도 benchmark로 측정해야 한다.
