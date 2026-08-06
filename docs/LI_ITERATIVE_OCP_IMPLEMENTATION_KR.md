# Li-FTHA 반복 corridor OCP: CARLA 3번 플래너

대상 논문은 Bai Li 외, *Optimization-Based Trajectory Planning for Autonomous Parking With Irregularly Placed Obstacles: A Lightweight Iterative Framework*, IEEE T-ITS 23(8), 2022, DOI `10.1109/TITS.2021.3109011`이다.

추론 화면에서 숫자 `3`을 누르면 `Li-FTHA Iterative OCP`가 선택된다. 기존 LA3T* 소스는 삭제하지 않았으며 CLI의 `--parking-planner la3t_star`로 별도 실행할 수 있다.

## 구현한 논문 절차

1. 제한 시간 Hybrid A*를 수행하면서 goal-to-go가 가장 작은 best-so-far 경로를 유지한다.
2. Hybrid A*가 실패하면 best-so-far에서 목표까지 팽창 장애물 위 2D A*를 연결해 FTHA 유도 경로를 만든다. 이 경로는 초기 homotopy만 결정하므로 아직 운동학적으로 완전할 필요는 없다.
3. CARLA Tesla 차체를 논문 식 (12), (13)의 전·후 두 원으로 덮는다. 원 반지름만큼 CVT 차량 및 Semantic LiDAR 정적 장애물 지도를 팽창한다.
4. 전·후 원 중심의 각 시간 waypoint에서 논문 Algorithm 1의 순서 `+y, -x, -y, +x`로 축정렬 local box를 0.1m씩 확장한다. 최대 방향별 확장은 2.0m이다.
5. 두 원 중심의 corridor를 논문 Algorithm 2처럼 각각 생성한다.
6. 상태 `x,y,yaw,v,steer`, 제어 `acceleration,steer_rate`, 두 원 중심과 총 시간 `T`를 직접 최적화한다.
7. 자전거 운동학, 두 원의 차체 기하 관계, `sin/cos` 목표 yaw 조건을 논문 식 (17)~(21)처럼 외부 페널티로 목적함수에 넣는다.
8. 시작·종료 경계, 차량 한계, 두 corridor는 변수 상·하한으로만 표현한다. 따라서 매 intermediate OCP는 논문 식 (22)와 같은 box-constrained NLP다.
9. 60개 고정 finite element에서 1차 explicit Runge–Kutta로 이산화하고 CasADi의 IPOPT로 푼다. 이전 해를 다음 반복의 primal/dual warm start로 사용하고, 새 해를 따라 corridor를 다시 만든다.
10. 최종 경로를 0.05m 이하 간격으로 조밀화한 뒤 Tesla 실제 직사각형과 0.1m 장애물 셀을 다시 검사한다. 이 독립 검증을 통과한 경로만 CARLA 추종기로 보낸다.

## 논문과 CARLA 사이의 의도적인 치환

- 논문 실험 차량 수치 대신 실행 중 측정한 CARLA 차량 길이·폭·wheelbase·rear axle·조향 한계를 쓴다.
- 논문의 40m x 40m 무작위 polygon 환경 대신 현재 CVT/LiDAR가 제공하는 ego 중심 20m x 20m, 200 x 200 정적 점유 지도를 쓴다.
- 논문은 AMPL에서 IPOPT/MA97을 호출하지만 여기서는 배포 가능한 CasADi에서 IPOPT의 bundled linear solver를 사용한다. OCP와 반복 알고리즘은 동일하며 인터페이스만 다르다.
- 논문의 소형 실차 실험도 추종 오차용 disc 반지름 buffer를 추가한다. 여기서는 0.1m raster와 대형 Tesla의 폐루프 오차를 고려해 기존 차량 safety margin 밖으로 0.05m를 더 확보한다.
- FTHA의 운동학적으로 불완전한 2D suffix가 격자 모서리에서 팽창 장애물 안쪽에 disc 중심을 만들면, 두 disc를 같은 변위로 가장 가까운 자유 셀에 투영한다. 서로 다른 방향으로 따로 투영하지 않으므로 강체 관계를 유지하며, 이후 처리는 논문 Algorithm 3의 penalty 반복이 맡는다.
- 논문처럼 정적 장애물만 경로 생성에 사용한다. 기존 Q-learning 동적 객체 stop gate는 경로 실행 중 독립적으로 유지된다.
- 논문 OCP가 정확한 종점과 정지 상태를 직접 최적화하므로 기존 플래너의 별도 직선 terminal-dock을 덧붙이지 않는다.

## 실행 계약

`3` 선택 후 `R`을 누르고 빈 주차칸을 클릭하면 CVT 예측과 정적 LiDAR 점유를 Python 3.11 플래너 워커로 보낸다. 워커는 FTHA와 반복 IPOPT를 수행한 뒤 기존 `HybridPathFollower`가 읽는 rear-axle 상태열을 반환한다.

계획 진단에는 FTHA 성공 여부, 2D 보완 사용 여부, 두 원의 크기와 위치, 각 반복의 목적함수·운동학 infeasibility·IPOPT 상태, 두 corridor box, 조밀 충돌검사 결과가 기록된다.
