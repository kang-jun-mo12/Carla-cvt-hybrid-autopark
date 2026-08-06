# HJBA* 논문 재현형 구현

## 무엇을 바꿨는가

기존 mode 2는 목표에서 bicycle primitive를 역전개한 트리를 이산 BRT로 사용하고 Hybrid A* refinement를 결합했습니다. 현재 mode 2는 이 근사 경로를 사용하지 않고 HJBA* 논문의 두 계층을 직접 구현합니다.

```text
오프라인 계층
Dubins 동역학 → HJI level-set 계산 → backward reachable tube G

현재 BEV 계층
차량/장애물 signed distance → 안전집합 C
                              ↓
                        S = G ∩ C
                              ↓
                  connected state 최대 20개

온라인 계층
start → connected state ← goal
       parallel BA* + Reeds–Shepp
                    ↓
             가장 짧은 성공 경로
```

원 논문은 [Fast Path Planning for Autonomous Vehicle Parking with Safety-Guarantee using Hamilton-Jacobi Reachability](https://arxiv.org/abs/2310.15190)입니다.

## 1. Hamilton–Jacobi BRT

상태와 시스템은 논문과 같이 다음을 사용합니다.

```text
z = (x, y, theta)

xdot     = v cos(theta)
ydot     = v sin(theta)
thetadot = omega
```

주차 목표 주변을 음수인 implicit target set으로 정의하고, HJI variational inequality를 단조 semi-Lagrangian 동적계획 방식으로 시간 역방향 계산합니다. angular-rate control은 `-omega_max, 0, +omega_max`를 사용하고 `omega_max=|v|×Tesla max curvature`로 실제 차량 조향 한계와 연결합니다.

| 항목 | 현재 값 |
|---|---:|
| 공간 범위 | 목표 기준 x/y 각각 -10~10m |
| 공간 해상도 | 0.5m |
| yaw 해상도 | 5° |
| 격자 | 41×41×72 |
| 시간 범위 | 8초 |
| 상수 속도 | -1.0m/s, 목표로 후진 진입 |
| 시간 적분 | CFL 기준 약 0.07초 |

BRT는 장애물과 무관하고 SE(2) 회전·이동 대칭이므로 목표 `(0,0,0)` 기준으로 한 번 계산한 뒤 각 주차 목표로 변환해 재사용합니다.

## 2. QP 안전집합

논문의 안전집합은 차량 polytope와 장애물 polytope 사이 signed distance가 양수인 상태입니다.

```text
C_i = { z_k : signed_distance(vehicle(z_k), obstacle_i) > 0 }
C   = intersection(C_i)
```

현재 BEV 장애물의 각 0.1m 픽셀을 축 정렬 볼록 사각형으로, Tesla 차체를 회전된 볼록 직사각형으로 표현합니다. 두 polytope의 최소거리 QP는 사각형에서는 꼭짓점-반대 사각형 거리와 separating axis로 정확히 풀 수 있으므로 일반 QP 패키지 없이 동일한 최솟값과 충돌 부호를 계산합니다.

차량 안전 여유를 포함한 직사각형이 장애물 셀과 겹치면 signed distance는 0 이하, 분리되면 양수입니다. BRT 상태 중 이 검사를 통과한 상태만 안전 reachable set에 포함합니다.

## 3. Connected state

논문과 같이 `S=G∩C`에서 최대 20개 상태를 균일 샘플링합니다. 너무 목표에 가까운 target set 내부 상태는 제외하고, 현재 주차 요청이 목표의 어느 쪽에서 시작하는지에 맞춰 논문 식 `(x≥x_g,y≥y_g)` 사분면을 목표 좌표계에서 적용합니다.

각 샘플은 다음 값을 가집니다.

```text
connected_state = (x, y, theta)
```

시작점과 가까운 상태나 clearance가 큰 상태를 점수로 골라내지 않습니다. 그것은 이전 근사 구현의 bridge 정책이었고 현재는 논문의 uniform connected-state 구조를 따릅니다.

## 4. Parallel bidirectional A*

각 connected state에 대해 한 분기가 만들어집니다.

```text
forward search : start → connected state
backward search: goal  → connected state
```

두 탐색 모두 상대 탐색 트리를 향해 합치는 일반 bidirectional A*가 아니라 같은 connected state를 목표로 합니다. 매 node pop에서 collision-free Reeds–Shepp 연결을 먼저 검사합니다.

- forward grid: 0.5m
- backward grid: 0.3m
- yaw grid: 5°
- forward expansion: 전진 우선, 모든 전진 primitive가 막혔을 때만 최대 조향 후진
- backward expansion: 전진·후진 primitive 모두 사용
- `g`: 누적 primitive 길이
- `h`: x/y diagonal distance
- 후진·기어·조향 패널티: 사용하지 않음
- connected-state 분기: 최대 20개
- 병렬 실행: 최대 12개 스레드

forward와 backward가 모두 connected state에 도달하면 backward 경로를 시간 반전해 하나의 주차 경로로 합칩니다. 성공 후보 중 경로 길이가 가장 짧은 것을 선택합니다.

## 5. CARLA에서 유지한 실행 어댑터

논문 planner 바깥에서 다음 프로젝트 공통 기능은 유지합니다.

- CVT Model 5와 Semantic LiDAR로 만든 현재 장애물 BEV
- Tesla Model 3 실제 차체·wheelbase·조향 한계
- 조향 0인 최종 직선 후진 terminal dock
- `TRACK → INSERT → ALIGN → STOP` 폐루프 추종기
- Q-learning 보행자 stop gate

따라서 mode 2의 경로 탐색은 논문 구조이고, 센서 입력과 실제 차량 제어는 기존 세 플래너 비교 규격과 같습니다.

## 6. 검증

다음 자동 검증을 추가했습니다.

- 목표 상태가 BRT 내부인지 확인
- 목표 앞 3m의 후진 직선 도달 상태가 BRT 내부인지 확인
- 반대 방향 3m 상태가 BRT 외부인지 확인
- 차량과 장애물이 겹치면 signed distance가 0 이하인지 확인
- 분리되면 signed distance가 양수인지 확인
- 안전 reachable set에서 connected state 20개를 생성하는지 확인
- 열린 직각·평행·양옆 차량·통로 장애물·긴 벽 우회 5개 회귀 장면

동일한 5개 형상을 3회씩 반복한 결과는 다음과 같습니다.

| 항목 | 결과 |
|---|---:|
| 성공 | 15/15 |
| 평균 온라인 계획시간 | 0.919초 |
| P95 온라인 계획시간 | 4.333초 |
| 평균 경로 길이 | 11.512m |
| 평균 기어 전환 | 1.80회 |
| 평균 조향 변화량 | 123.655° |
| 전체 경로 중 최소 clearance | 0.004m |

온라인 시간은 논문처럼 offline/online을 분리해 한 번 계산한 HJI-BRT 생성시간을 제외한 값입니다. HJI-BRT 최초 생성은 약 1.69초이고 같은 차량 제원에서는 캐시를 재사용합니다. 원본 결과는 `run-logs/hjba_paper_faithful_3x.json`입니다.

15/15 성공과 짧은 평균 경로는 확인했지만, 논문식 비용이 경로 길이만 사용하므로 한 장면의 clearance가 매우 작았습니다. 기하학적으로는 충돌하지 않지만 실제 추종 오차에는 민감할 수 있습니다.

### 실제 CARLA closed-loop 비교

같은 날 Town05에서 CVT Model 5 epoch 22, ClearNoon, seeded episode `1, 6, 19, 24`, 초기 계획 제한 8초를 고정하고 현재 HJBA*와 Hybrid A*를 각각 4회 실행했습니다. CVT 검출부터 실제 차량 제어, 온라인 재계획, 충돌과 최종 주차 판정까지 포함한 결과입니다.

| Planner | 성공 | 충돌 | 평균/P95 전체 계획시간 | 성공 평균 주차시간 | 평균 경로 길이 | 성공 평균 clearance | 성공 평균 기어 전환 | APE / AOE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Hybrid A* | **4/4** | **0/4** | 11.454 / 20.522초 | **31.900초** | **16.192m** | **0.146m** | **1.00회** | 0.404m / **0.901°** |
| HJBA* | 3/4 | 1/4 | **7.439 / 17.068초** | 33.083초 | 16.281m | 0.098m | 2.33회 | **0.399m** / 0.927° |

HJBA*는 전체 계획시간 평균이 약 35.0% 짧았지만 종합 주차 성능은 Hybrid A*보다 낮았습니다. episode 1에서 경로 오차 0.258m로 온라인 재계획한 뒤, 3회 기어 전환과 281.0°의 조향 변화량을 가진 경로를 역주행으로 추종하다 주차 차량과 충돌했습니다. 또한 성공한 episode 6의 계획 경로 최소 clearance는 0.0019m였습니다.

이 결과는 논문식 `경로 길이만 최소화` 비용이 기하학적 해를 빠르게 찾는 데는 유리하지만, 기어 전환·조향 변화·추종 여유를 직접 최적화하지 않아 현재 CARLA 제어기에서는 불리할 수 있음을 보여줍니다. 원본은 다음 파일에 저장했습니다.

- Hybrid A*: `run-logs/caa_grid_cvt_benchmark_20260729_050812/benchmark_episodes.csv`
- HJBA*: `run-logs/caa_grid_cvt_benchmark_20260729_051117/benchmark_episodes.csv`
- 집계: `run-logs/hybrid_vs_hjba_paper_carla_4episodes.json`

## 7. 안전 보장 표현의 한계

HJ PDE, signed-distance 안전집합과 논문식 검색 구조를 구현했더라도 CARLA 전체 시스템에 수학적 안전 보장이 자동으로 생기는 것은 아닙니다. 논문의 보장은 모델과 격자, 정적 장애물, 계획 경로를 정확히 따르는 제어를 가정합니다. 실제 시스템에는 CVT 오차, LiDAR 래스터 오차, 0.5m HJ 격자 오차와 폐루프 추종 오차가 있으므로 최종 안전성은 별도의 강건성 여유와 대규모 closed-loop 검증으로 확인해야 합니다.
