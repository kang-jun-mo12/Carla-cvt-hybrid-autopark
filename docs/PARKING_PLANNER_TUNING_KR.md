# HJBA*·LA3T* 주차 성능 튜닝 기록

> 2026년 7월 29일 mode 2 HJBA*가 HJI level-set·QP 안전집합·parallel bidirectional A* 기반 논문 재현형으로 교체됐습니다. 아래의 기존 HJBA* bridge/refinement 튜닝과 CARLA 수치는 교체 전 이산 근사 구현의 이력이며 현재 mode 2의 성능 수치가 아닙니다.

이 문서는 논문 구조를 CARLA 주차에 적용한 뒤, 기존 개선형 Hybrid A*와 같은 차량 모델·충돌 검사·terminal dock 조건에서 추가로 수행한 튜닝을 설명합니다.

## 빠른 기하 회귀 실험

CARLA 렌더링과 CVT 추론시간을 제외하고 경로 계획기만 반복 확인할 수 있는 회귀 도구를 추가했습니다.

```powershell
.\run_carla_python370.ps1 .\scripts\benchmark_advanced_planner_regression.py
```

테스트 형상은 열린 직각 주차, 평행 오프셋 주차, 양옆 차량이 있는 직각 주차, 통로 장애물 우회, 긴 벽 우회입니다. 실제 Tesla Model 3 차체와 후륜축 기준 bicycle model, 0.1 m BEV 충돌 검사, 직선 후진 terminal dock을 그대로 사용합니다.

## 이전 이산 근사 HJBA* 튜닝 이력

- BRT 계산을 전체 계획 예산의 약 12%, 장애물 장면의 bridge 탐색을 약 20% 안쪽으로 제한하고 나머지를 정밀 탐색에 남겼습니다.
- Hybrid A*가 lattice goal tolerance 안에서 멈춘 경우 exact Reeds–Shepp micro-connector로 bridge를 정확히 연결합니다.
- 출발 시 정지 상태에서 미리 조향할 수 있다는 제어 조건을 반영한 relaxed root connector를 후보로 추가했습니다.
- bridge는 충돌 여유뿐 아니라 기어 전환 수, 경로 길이, 조향 변화량 순서로 비교합니다.
- bridge 인계에서는 최대 조향에서 직진 조향으로 바뀌는 저속 전환은 허용하되, 좌·우 최대 조향의 즉시 반전은 거부합니다.
- 장애물이 없는 장면에서는 BRT guide가 정밀 Hybrid A*를 불필요하게 구속하지 않도록 guide를 해제합니다.
- 진단 로그에 BRT, bridge, refinement별 시간과 각 bridge 거절 원인을 기록합니다.

## LA3T* 추가 튜닝

- corridor가 깨끗하면 sampling 구간을 30%로 줄이고, 복잡하면 50%까지 사용해 exploration을 유지합니다.
- corridor yaw와 반대 방향 yaw를 함께 sampling해 전진·후진 주차 자세를 모두 탐색합니다.
- learned sample 비율을 18~70%로 제한하고 target sample을 별도로 확보해 한 prior에 과도하게 고정되지 않게 했습니다.
- target tree와 RRT*에서 D/R 전환 비용을 두 배로 높였습니다.
- 후보는 기하 비용보다 기어 전환 수를 먼저 비교합니다. 같은 전환 수 안에서 경로 길이와 조향 변화량을 비교합니다.
- incumbent가 이미 1회 전환 경로이면 강하게 guided refinement하고, 다중 전환 경로이면 guide를 약하게 적용해 다른 topology를 찾게 합니다.
- target tree, sampling, refinement별 시간과 선택 경로의 기어 전환 수를 진단 로그에 저장합니다.

## 확인 결과

합성 회귀에서 최종 HJBA*와 LA3T*는 각각 5개 형상을 3회씩 반복한 15회를 모두 성공했습니다. 실제 CARLA `Town05`, seed 42, `lot0_front_03/far_left` 진단 에피소드에서는 다음 결과를 확인했습니다.

| Planner | 결과 | 주차 실행시간 | 최종 위치 오차 | 최종 각도 오차 | 초기 경로 기어 전환 |
|---|---|---:|---:|---:|---:|
| HJBA* | target success | 30.40 s | 0.480 m | 1.061° | 1 |
| LA3T* | target success | 27.65 s | 0.440 m | 0.205° | 1 |

이는 전체 프로토콜 통계가 아니라 튜닝 후 폐루프 동작을 확인한 단일 진단 에피소드입니다. 최종 알고리즘 비교에는 모든 planner를 같은 episode·weather·repeat 조건으로 실행한 CSV를 사용해야 합니다.

```powershell
.\run_paper_benchmark.ps1 -ParkingPlanner hybrid_astar
.\run_paper_benchmark.ps1 -ParkingPlanner hjba_star
.\run_paper_benchmark.ps1 -ParkingPlanner la3t_star
```
