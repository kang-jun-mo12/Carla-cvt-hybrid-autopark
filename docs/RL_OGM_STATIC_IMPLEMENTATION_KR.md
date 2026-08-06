# Town05 GT 기반 RL-OGM 주차 플래너

## 목표

RL-OGM의 목적은 튜닝된 Hybrid A*가 놓치는 어려운 정적 주차 문제를 학습으로 해결하고, 동일 장면에서 두 플래너의 성능을 비교하는 것이다. 데이터 생성기는 Hybrid A*의 성공을 채택 조건으로 사용하지 않는다. 차량 기구학과 실제 추론기 OGM 충돌 검사로 완전한 시작→목표 경로가 하나 이상 존재하는지만 확인한다.

즉 다음 두 종류를 모두 보존한다.

- 물리적으로 가능하고 Hybrid A*도 해결하는 공통 표본
- 물리적으로 가능하지만 제한 시간 안에 Hybrid A*가 해결하지 못하는 hard-tail 표본

차량이나 보행자가 입구를 완전히 봉쇄해 어떤 방법으로도 들어갈 수 없는 표본은 버린다.

## 실제 학습 월드

- 지도: CVT 수집에 사용한 Town05 전체 GT 주차장
- 실제 GT 주차칸: 60개, 6개 열, 5.0×2.55m 직각주차칸
- ego: 현재 추론기와 같은 `vehicle.tesla.model3` 치수·휠베이스·조향각
- 장애물: CARLA 차량 blueprint 실측 규격과 정적 보행자 반경 0.319m
- OGM: 시작 차량 기준 20×20m, 0.1m/cell, `1×200×200 uint8`
- 정책 입력: 단일 occupancy OGM + 차량/목표 상태 + action mask + 120방향 장애물 거리

Town05 GT에는 평행주차 표시가 없으므로 직각주차는 실제 60칸을 그대로 사용하고, 평행주차는 실제 Town05 주차장 동·서 경계에 논문형 앞차/뒷차 간격을 만든다. 나머지 GT 주차 차량과 주차장 경계는 그대로 유지한다.

학습 표본 비율은 RL-OGM 시뮬레이션 데이터의 20개 평행/50개 직각 비율에 맞춰 `2/7 : 5/7`로 샘플링한다. Stage 0의 직접 RS bootstrap 표본은 직각주차만 사용하며, 이후 RL 기동 표본에서 혼합한다.

## 시작 위치와 방향의 전방위 분포

주차 종류마다 몇 개의 정형화된 시작 자세만 반복하지 않는다. 목표 주차 자세를 기준으로 시작 차량 중심의 위치 방위를 30도 간격 12개 sector로 나누고, 시작 차체의 상대 yaw도 별도의 30도 간격 12개 sector로 나눈다. 두 값은 서로 독립적으로 추출하므로 같은 위치에서도 정방향, 사선, 직각, 반대 방향을 모두 요청할 수 있다. 시작 거리는 `near 3.2~4.4m`, `medium 4.4~5.8m`, `far 5.8~7.2m` 구간을 사용한다.

요청된 12×12 조합을 그대로 강제해 불가능한 장면을 만들지는 않는다. 차량과 정적 보행자를 먼저 배치한 뒤 exact bicycle model과 실제 추론기 OGM collision checker로 목표에서 시작 자세까지 가역 경로를 생성한다. 요청 sector에 정확히 도달할 수 없으면 충돌 없는 최선의 인접 자세만 채택하며, 요청값과 실제 `start_position_sector`, `start_yaw_sector`, 거리, 방위각, 상대 yaw를 모두 기록한다. Hybrid A* 성공 여부는 여전히 생성 조건이 아니다.

학습 순서는 기하와 장애물 우회를 분리한다. 먼저 정적 보행자 없이 `직각 기본 → 직각 전방위 → Normal 평행주차`를 학습한다. 그 다음 무경로 차단을 하지 않는 정적 보행자, 경로에 걸친 보행자 우회, 마지막으로 Extreme 전체 분포를 순서대로 추가한다. 최종 단계의 자동 혼합은 직각 전방위 45%, 평행 전방위 45%/측면 정렬 15%이며, 논문의 평행/직각 비율과 보행자 최대 6명을 복원한다. 따라서 최종 문제를 줄이는 것이 아니라 주차 기하를 먼저 습득시키는 커리큘럼이다.

승급은 전체 평균으로 판정하지 않는다. 직접 RS로 해결되는 표본은 제외하고 탐색 노이즈를 끈 deterministic policy의 필수 계열별 최근 100개가 각각 100% 성공해야 한다. 전방위 계열은 이 100개 안에 요청 위치 sector 12개와 요청 yaw sector 12개가 모두 포함돼야 한다. 실패 하나는 해당 계열의 rolling window에서 밀려날 때까지 승급을 차단한다. 최종 Extreme 단계도 같은 조건을 모두 만족할 때까지 명목상 총 스텝을 넘어 학습을 계속한다.

## 난이도와 장면 종류

직각주차 계열은 다음을 포함한다.

- 짧은 시작거리와 작은 yaw 차이
- 큰 횡방향 오프셋과 90~180도 시작 yaw
- 높은 주차 차량 점유율
- 정적 보행자가 직접 RS 경로를 막지만 다른 완전 경로가 존재하는 우회형
- 좁은 통로, 여러 번의 전·후진, 긴 기동 경로

평행주차 계열은 HOPE에서 정의한 논문 난이도를 사용한다.

| 난이도 | 물리 차량 길이 `L` 기준 목표 간격 |
|---|---|
| Normal | `max(L+1.0, 1.25L)` 이상 |
| Complex | `max(L+0.9, 1.20L)` 이상 |
| Extreme | `max(L+0.6, 1.10L)` 이상 |

우리 충돌 검사는 차체 바깥 0.1m safety margin과 OGM 반 셀 대각선 여유도 요구한다. 따라서 실제 raster 간격에는 이 추론기 안전 외피를 앞뒤에 더한다. 메타데이터에는 실제 OGM 간격과 안전 외피를 뺀 `paper_equivalent_physical_gap_m`을 함께 저장한다. 논문 난이도는 후자를 기준으로 유지한다.

Extreme은 앞뒤 차량 사이에서 여러 번 전·후진해야 하는 평행주차 자체를 주된 난점으로 사용한다. 좁은 간격에 보행자 차단까지 동시에 강제하면 생성 시간이 급증하고 별도의 난이도 축이 섞이므로, 강제 보행자 우회는 직각주차 계열이 담당한다. 평행주차에도 정적 보행자 1~3명(Extreme 최대 2명)은 경로 탐색 전에 배치된다.

## 물리 가능성 보장

기본 생성 순서는 다음과 같다.

1. 목표 주차칸과 주변 주차 차량을 배치한다.
2. 정적 보행자를 먼저 배치한다.
3. 목표의 정확한 주차 자세에서 bicycle model로 바깥쪽 통로 자세까지 탐색한다.
4. 이 경로를 뒤집어 시작→목표 witness로 만든다.
5. 전체 witness를 실제 `200×200` hard-safety OGM과 차량 footprint로 다시 검사한다.

평행주차의 바깥쪽 탐색은 정지 상태 조향, 전진/후진, 최대 조향과 중간 조향을 모두 포함한다. 채택된 경로는 exact goal pose에서 끝나며 모든 중간 pose가 충돌 검사를 통과해야 한다.

`hybrid_astar_generation_gate=false`이다. Hybrid A*는 데이터 생성 후 별도 benchmark에서만 실행한다. 그러므로 Hybrid A*가 실패한 유효 표본이 학습 데이터에서 제거되지 않는다.

## 모델과 학습

정책은 RL-OGM/HOPE 계열 SAC 구조다.

- 경량 CNN이 단일 OGM을 token으로 압축
- 장애물 거리 120개, 차량·목표 16차원, action mask 42개, OGM token을 128차원으로 투영
- 8-head, 1-layer multimodal Transformer
- stochastic Actor
- 독립적인 twin Critic Q1/Q2와 target Critic
- target 계산에서 `s(t+1)`의 OGM과 모든 보조 입력을 다시 인코딩
- 동일 상태의 Critic feature는 Q1/Q2 계산에서 재사용

현재 속도 중심 설정은 batch 32, replay/warmup 10,240, 환경 transition 10개당 update 1회, `gamma=0.98`, `tau=0.005`, 학습률 `5e-6`이다. 총 학습은 500,000 environment step이며 50,000 step마다 평가, 100,000 step마다 checkpoint를 저장한다.

## 실행과 확인

```powershell
.\prepare_and_train_rl_ogm.ps1 `
  -TotalSteps 500000 `
  -Device cuda `
  -OutputDir checkpoints\rl_ogm_hope_town05_seed42
```

시각화 예시:

```powershell
..\.venv-train311\Scripts\python.exe scripts\visualize_rl_ogm_scenario.py `
  --seed 6204 --stage 4 --parking-type parallel `
  --output docs\assets\rl_ogm_v4_parallel_extreme_seed6204.png
```

회귀 테스트:

```powershell
..\.venv-train311\Scripts\python.exe -m unittest tests.test_rl_ogm_static -v
```

`episodes.jsonl`과 터미널 dashboard에는 주차 유형, 논문 난이도, 실제/논문 환산 평행 간격, 보장 경로 길이, 전·후진 전환 횟수, 최소 clearance, 시작 거리·위치 방위·차체 상대 yaw·각 sector가 표시된다. dashboard는 최근 전방위 표본이 실제로 채운 위치/yaw sector 수를 각각 `x/12`로 보여준다. 비교 평가에서는 RL 자체 성공, RS suffix 성공, Hybrid A* fallback 성공을 분리해 집계한다.

## 논문 조건의 출처 구분

- RL-OGM 논문: SAC/OGM/action mask/RS 연결 구조, 시뮬레이션의 평행 20개·직각 50개 및 Normal/Complex 구분
- HOPE 논문과 공식 코드: RL-OGM이 사용하는 주차 환경의 구체적인 Normal/Complex/Extreme 간격, 초기 자세 분포와 평행/직각 생성 규칙

RL-OGM 본문에 명시되지 않은 수치까지 RL-OGM의 직접 설정으로 잘못 표기하지 않는다.
