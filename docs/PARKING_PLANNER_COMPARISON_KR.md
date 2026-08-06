# Hybrid A* · HJBA* · Li-FTHA 반복 OCP 주차 경로계획 비교

## 비교 원칙

세 모드는 경로 탐색 방법만 다릅니다. 다음 조건은 모두 같습니다.

- CVT Model 5가 검출한 동일한 주차칸·차량 폴리곤
- 동일 frame의 Semantic LiDAR 점유맵
- Tesla Model 3 차체·wheelbase·조향 한계
- 동일한 정확 충돌 검사와 BEV 경계 검사
- 동일한 종점·차체 충돌 검증. 단, 3번은 OCP가 종점을 직접 최적화하므로 별도 직선 terminal dock을 추가하지 않음
- 동일한 속도 계획과 `TRACK → INSERT → ALIGN → STOP` 추종기
- 동일한 Q-learning 보행자 stop gate

따라서 성공률과 계산 시간의 차이는 주로 경로 탐색 방식에서 발생합니다.

## 실행 중 전환

| 키 | 모드 | 화면 표시 |
|---:|---|---|
| `1` | 주차 특화 Hybrid A* | `Hybrid A*` |
| `2` | 주차 특화 HJBA* | `HJBA*` |
| `3` | Li-FTHA 반복 corridor OCP | `Li-FTHA Iterative OCP` |

숫자키로 모드를 고른 뒤 `R`을 누르고 초록색 주차칸을 클릭합니다. 경로 실행 중 모드를 바꾸면 기존 주차를 안전하게 취소하고 새 모드로 전환합니다.

시작 모드를 명령행에서 고를 수도 있습니다.

```powershell
.\start_latest.ps1 --parking-planner hjba_star
.\start_latest.ps1 --parking-planner li_iterative_ocp
.\start_latest.ps1 --parking-planner la3t_star
```

## 1. Hybrid A*

현재 프로젝트에서 오랫동안 주차 성공률을 높이며 발전시킨 기준 planner입니다.

1. 상태를 `[rear_x, rear_y, yaw, direction, steer]`로 둡니다.
2. bicycle model로 실제 가능한 전진·후진 motion primitive만 확장합니다.
3. obstacle-aware Dijkstra와 Reeds–Shepp 연결을 함께 사용합니다.
4. 멀거나 막힌 목표에는 topology-first, physical-clearance, shape-rescue 탐색을 적용합니다.
5. 너무 큰 조향과 많은 기어 전환을 줄이는 trackability refinement를 수행합니다.
6. 마지막에는 조향 0인 직선 후진 terminal dock을 붙입니다.

이 모드는 완전히 고전적인 Hybrid A*가 아니라 CARLA 주차 실행에 맞게 충돌 여유, 복구 탐색, terminal 정렬, 폐루프 추종 가능성을 보강한 버전입니다.

## 2. HJBA*

현재 mode 2는 원 논문의 Hamilton–Jacobi 도달가능성과 connected-state bidirectional A* 구조를 직접 구현합니다.

1. 상태 `z=(x,y,θ)`와 Dubins 시스템 `xdot=v cosθ`, `ydot=v sinθ`, `θdot=ω`를 사용합니다.
2. 목표를 sublevel set으로 만들고 HJI variational inequality를 단조 semi-Lagrangian level-set 방법으로 풉니다.
3. `41×41×72`, 위치 `0.5m`, yaw `5°`, 8초 시간범위의 goal-relative BRT를 계산하고 캐시합니다.
4. Tesla 직사각형과 각 장애물 셀 사각형 사이의 convex 최소거리 QP를 사각형 전용 폐형식으로 풀어 signed distance가 양수인 안전집합을 만듭니다.
5. `S=G∩C`에서 최대 20개 connected state를 균일 샘플링합니다.
6. 각 connected state마다 시작점의 forward A*와 목표점의 backward A*가 모두 그 상태를 향해 탐색합니다.
7. 매 확장에서 Reeds–Shepp 연결을 검사하고 최대 12개 connected-state 분기를 병렬 수행합니다.
8. 비용은 누적 primitive 길이, 휴리스틱은 consistent diagonal distance만 사용하며 가장 짧은 성공 경로를 선택합니다.
9. 완성 경로에는 CARLA 실행 공통 규격인 직선 terminal dock을 붙입니다.

논문과 달리 CARLA의 CVT·LiDAR 점유는 고정 환경이 아니므로 BRT만 재사용하고 장애물 안전집합은 매 planning request마다 다시 계산합니다. 일반 QP solver 대신 직사각형 두 개의 동일한 convex 최소거리 문제를 폐형식으로 풀지만, 충돌/분리 부호와 최소 거리는 같은 기하 문제입니다. 자세한 수치해석과 검증은 [HJBA* 논문 재현형 구현](HJBA_PAPER_FAITHFUL_IMPLEMENTATION_KR.md)에 정리했습니다.

원리의 출처는 [Fast Path Planning for Autonomous Vehicle Parking with Safety-Guarantee using Hamilton-Jacobi Reachability](https://arxiv.org/abs/2310.15190)입니다.

## 3. Li-FTHA 반복 corridor OCP

현재 숫자키 `3`은 Li 외의 IEEE T-ITS 2022 논문 Algorithm 1~3을 CARLA Tesla와 현재 20m CVT/LiDAR 점유에 맞춰 구현한다.

1. 제한 시간 Hybrid A* 실패 시에도 goal-to-go가 가장 작은 best-so-far 경로를 보존한다.
2. best-so-far에서 목표까지 팽창 지도 위 2D A*를 연결해 FTHA 유도 경로를 만든다.
3. Tesla 직사각형을 논문 식 (12), (13)의 전·후 두 원으로 덮고 원 반지름만큼 장애물을 팽창한다.
4. 두 원 중심의 각 waypoint에서 Algorithm 1의 방향 순서로 축정렬 local box를 확장해 두 corridor를 만든다.
5. `x,y,yaw,v,steer`, `acceleration,steer_rate`, 전·후 원 중심과 총 시간 `T`를 최적화한다.
6. 자전거 운동학·두 원 기하·주기적 목표 yaw를 외부 페널티로 옮겨 intermediate OCP에는 box constraint만 남긴다.
7. CasADi/IPOPT 해를 warm start로 재사용하고, 각 해를 따라 corridor를 재생성한다.
8. 최종 경로는 0.05m 간격 Tesla 실제 직사각형 충돌검사를 다시 통과해야 한다.

논문은 AMPL에서 IPOPT/MA97을 사용하지만 Windows 배포에서는 CasADi/IPOPT bundled linear solver를 사용한다. 차량 수치와 환경 지도만 CARLA 실행 값으로 치환했고 OCP, 두 원 corridor, 반복 구조는 유지했다. 자세한 내용은 [Li-FTHA 반복 OCP 구현](LI_ITERATIVE_OCP_IMPLEMENTATION_KR.md)에 정리했다.

## 별도 CLI 모드: 기존 LA3T*

원 논문의 LA3T*는 learned sampling distribution의 신뢰도에 따라 sampling bias를 조절하고, 좁은 목표 구간을 target tree로 대신하는 anytime RRT*입니다.

기존 구현은 아직 neural sampler checkpoint를 요구하지 않습니다. 대신 CVT·LiDAR 점유에서 계산한 obstacle-aware corridor를 **현재 장면에 맞춰 생성되는 sampling prior**로 사용하고, 실제 확장 성공 여부로 그 prior의 신뢰도를 online 학습합니다. 현재는 숫자키에 할당하지 않고 `--parking-planner la3t_star`로 보존합니다.

기존 epoch 34 CVT BEV와 734개 성공 주차 trajectory를 사용하는 neural sampler 학습 파이프라인과 전체 label cache도 보존합니다. 데이터·모델·실행 방법은 [LA3T* neural sampler 학습 준비](LA3T_NEURAL_SAMPLER_TRAINING_KR.md)에 정리했습니다.

1. 목표에서 충돌 없는 backward target tree를 먼저 만듭니다.
2. obstacle-aware corridor 주변 sample, target-tree sample, uniform sample을 섞습니다.
3. corridor sample이 실제로 목표 쪽 확장에 성공하면 Beta confidence를 높이고, 실패하면 낮춥니다.
4. confidence가 높을수록 corridor sample 비율을 높이고, 낮으면 uniform 탐색을 늘립니다.
5. kinodynamic RRT*의 choose-parent와 안전한 leaf rewiring을 수행합니다.
6. 시작 tree가 target tree 근처에 오면 Reeds–Shepp으로 정확 연결합니다.
7. 첫 해를 찾은 뒤에도 informed sampling을 계속해 경로를 개선합니다.
8. 마지막 남은 시간에는 incumbent 경로를 guide로 정밀 refinement합니다.

원리의 출처는 [Robust Real-time Sampling-based Motion Planner for Autonomous Vehicles in Narrow Environments](https://doi.org/10.1109/TASE.2025.3574262)입니다.

## 자동 비교실험

각 planner를 동일 protocol로 별도 실행합니다.

```powershell
.\run_paper_benchmark.ps1 -ParkingPlanner hybrid_astar
.\run_paper_benchmark.ps1 -ParkingPlanner hjba_star
.\run_paper_benchmark.ps1 -ParkingPlanner li_iterative_ocp
.\run_paper_benchmark.ps1 -ParkingPlanner la3t_star
```

빠른 일부 episode 비교는 `-EpisodeIds`를 함께 사용합니다.

```powershell
.\run_paper_benchmark.ps1 -ParkingPlanner hjba_star -EpisodeIds "1,2,3,4,5,6"
```

생성된 CSV를 한 번에 요약합니다.

```powershell
.\run_carla_python370.ps1 .\scripts\compare_parking_planners.py `
  .\run-logs\hybrid\episodes.csv `
  .\run-logs\hjba\episodes.csv `
  .\run-logs\la3t\episodes.csv `
  --json-out .\run-logs\planner_comparison.json
```

비교표에는 다음 값이 포함됩니다.

- target success rate
- collision / planner abort rate
- 평균·95 percentile 계획 시간
- 평균 실행 시간
- 성공 경로 길이와 최소 장애물 여유
- 기어 전환 횟수와 조향 변화량
- 최종 위치·방향 오차

각 episode CSV의 `planner_diagnostics_json`에는 HJ 격자·BRT·QP·connected state 진단, 또는 Li-FTHA 사용 여부·두 원 제원·corridor box·반복별 IPOPT 목적함수와 infeasibility·조밀 충돌검사 결과가 저장됩니다.
