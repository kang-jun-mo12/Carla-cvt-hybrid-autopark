# CARLA 논문식 주차 벤치마크

이 문서는 최종 CVT + Hybrid A* 자동주차 시스템을 공개 논문과 같은 지표와 반복 구조로 시험하는 방법을 정의합니다. 학습 손실, 단위시험 통과 수 또는 고정되지 않은 개발 주행을 실제 주차 성공률로 대신하지 않습니다.

## 현재 공식 결과

| 모델 | 체크포인트 | 고정 에피소드 | TSR | CR | 상태 |
|---|---|---:|---:|---:|---|
| 최종 Model 5 | 최종 학습 `best.pt` | 96회/반복, 최종 4반복 | — | — | 최종 체크포인트 평가 대기 |

공식 수치는 `scripts/evaluate_caa_grid_cvt_parking_benchmark.py`가 생성한 원본 CSV와 요약 JSON이 모두 있을 때만 기록합니다. 현재 진행 중인 학습이 끝나기 전의 epoch 21 체크포인트나 과거 수동 세션으로 최종 성능을 추정하지 않습니다.

## 논문에서 가져온 평가 계약

기본 지표와 성공 허용치는 [E2E Parking Dataset v2](https://arxiv.org/html/2504.10812), 40초 제한은 [CAA-Policy](https://arxiv.org/html/2509.11090)의 폐루프 설정을 따릅니다.

| 지표 | 이 저장소의 판정 |
|---|---|
| TSR | 충돌과 이탈 없이 목표 슬롯에 허용 오차 이내로 정지한 비율 |
| TFR | 목표 슬롯에 정지했지만 허용 오차를 초과한 비율 |
| NTSR | 목표가 아닌 슬롯에 허용 오차 이내로 정지한 비율 |
| NTFR | 목표가 아닌 슬롯에 정지했지만 허용 오차를 초과한 비율 |
| CR | CARLA collision sensor가 한 번 이상 충돌을 기록한 에피소드 비율 |
| OR | ego 차량 footprint의 점 하나라도 고정 평가 영역을 벗어난 에피소드 비율 |
| TR | 40 simulation seconds 안에 어떤 슬롯에도 정지하지 못한 비율 |
| APE | target-success 에피소드의 최종 차량 중심과 목표 중심 사이 평균 거리 |
| AOE | target-success 에피소드의 최종 yaw 평균 절대 오차 |
| APT | target-success 에피소드의 평균 주차 시간 |
| AIT | 전체 에피소드의 CVT 1회 요청 평균 지연시간 |

목표 슬롯 좌표계의 경계값은 포함합니다.

- 횡방향 오차 `≤0.6m`
- 종방향 오차 `≤1.0m`
- 방향 오차 `≤10°`
- 최대 전진 속도 `7.5km/h`
- 최대 후진 속도 `7.5km/h`
- 제한 시간 `40초`
- 성공 정지 판정 속도 `≤0.35km/h`
- 성공 상태 유지 `60 frame`, 기본 20Hz에서 3초

충돌, 이탈, timeout, 목표/비목표 슬롯 결과는 한 에피소드에서 하나만 기록합니다. 우선순위는 `collision → outbound → timeout → target/non-target`입니다.

## 고정 96회 과제

기본 `core` 시험은 다음 순서로 자동 생성합니다.

1. `lot1_front_01`~`lot1_front_08`과 `lot1_back_01`~`lot1_back_08`, 총 16개 목표 슬롯을 고정합니다.
2. 각 슬롯에 대해 `far_left`, `middle_left`, `near_left`, `near_right`, `middle_right`, `far_right`의 6개 시작 자세를 사용합니다.
3. 시작 횡 오프셋은 슬롯 기준 `-7.5, -5.0, -2.5, +2.5, +5.0, +7.5m`, 차로 방향 오프셋은 `5.5m`로 고정합니다.
4. 목표를 향하는 방향으로 ego yaw를 결정합니다.
5. 기본 scene seed는 `42`이며 반복 번호와 목표 슬롯 번호로만 결정합니다.
6. 목표 슬롯은 비워 두고 같은 행의 양옆 슬롯은 항상 점유합니다. 나머지 장애 차량은 같은 seed에서 확률 `0.65`로 생성합니다.
7. `ClearNoon` 한 조건에서 `16 × 6 = 96`개 에피소드를 실행합니다.
8. 최종 보고값은 같은 매니페스트를 4회 반복한 384개 에피소드로 계산합니다.

매니페스트에는 목표 슬롯 ID, 시작 자세 ID, 시작/목표 좌표, scene seed, 반복 번호와 날씨가 모두 저장됩니다. 실행 중 예외, 슬롯 미검출과 경로 계획 실패도 분모에서 삭제하지 않고 `timeout`으로 남깁니다.

## 날씨 일반화 시험

`ood` 모드는 [Dino-Diffusion](https://arxiv.org/html/2510.20335)이 공개한 Same/Mild/Large 날씨 값을 사용합니다.

| 조건 | Cloud | Sun azimuth | Sun altitude | Fog | Wetness | Rain | Deposits |
|---|---:|---:|---:|---:|---:|---:|---:|
| Same | 15 | 0 | 75 | 0 | 0 | 0 | 0 |
| Mild | 35 | 20 | 25 | 2 | 20 | 30 | 20 |
| Large | 45 | 30 | 5 | 3 | 30 | 45 | 30 |

`ood` 1반복은 `3 × 96 = 288`개 에피소드입니다. 날씨별 결과가 JSON의 `by_weather`에 별도로 집계됩니다.

## 실행 방법

훈련과 벤치마크는 같은 GPU를 사용하므로 동시에 실행하지 않습니다. 최종 학습이 끝나고 CARLA가 꺼진 상태에서 저장소 루트의 PowerShell을 사용합니다.

96회 기본 시험과 터미널 로그:

```powershell
powershell.exe -ExecutionPolicy Bypass -File .\run_paper_benchmark.ps1 `
  -StartCarla -WeatherSet core -Repeats 1
```

최종 384회 시험:

```powershell
powershell.exe -ExecutionPolicy Bypass -File .\run_paper_benchmark.ps1 `
  -StartCarla -WeatherSet core -Repeats 4
```

날씨 일반화 288회:

```powershell
powershell.exe -ExecutionPolicy Bypass -File .\run_paper_benchmark.ps1 `
  -StartCarla -WeatherSet ood -Repeats 1
```

체크포인트가 기본 경로에 없으면 명시합니다.

```powershell
powershell.exe -ExecutionPolicy Bypass -File .\run_paper_benchmark.ps1 `
  -Checkpoint D:\models\best.pt -WeatherSet core -Repeats 1
```

실행 전에 과제 생성만 검증할 수도 있습니다.

```powershell
powershell.exe -ExecutionPolicy Bypass -File .\run_paper_benchmark.ps1 `
  --manifest-only
```

터미널에는 각 과제가 다음 형식으로 출력됩니다.

```text
[BENCH 001/096 START] repeat=1 weather=ClearNoon target=lot1_front_01 pose=far_left seed=42
[BENCH 001/096 RESULT] outcome=target_success duration=22.08s pos=0.237m yaw=0.335deg infer=0.079
```

숫자는 출력 예시이며 실제 결과를 의미하지 않습니다.

## 결과 파일과 재집계

각 실행은 다음 디렉터리를 만듭니다.

```text
run-logs/caa_grid_cvt_benchmark_<timestamp>/
├── benchmark_protocol.json
├── benchmark_episodes.csv
└── benchmark_summary.json
```

`benchmark_protocol.json`은 재현에 필요한 전체 과제와 CLI 인자를 보존합니다. `benchmark_episodes.csv`는 에피소드별 원시 결과, `benchmark_summary.json`은 전체와 날씨별 집계입니다.

여러 실행을 합쳐 다시 계산할 수 있습니다.

```powershell
python scripts\summarize_parking_benchmark.py `
  run-logs\caa_grid_cvt_benchmark_20260721_120000 `
  run-logs\caa_grid_cvt_benchmark_20260721_180000 `
  --format markdown
```

집계기는 `evaluation_mode=fixed_protocol`이 아닌 대화형 로그가 섞이면 경고합니다.

## 논문 보고값과 참고 비교

| 시스템 | 평가 환경 | Episodes | TSR | TFR | NTSR | CR | OR | TR | APE | AOE | APT | AIT |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E2E Parking Gen2B | CARLA 0.9.11 | 384 | 85.156% | 0% | 0.781% | 2.865% | 3.646% | 7.552% | 0.237m | 0.335° | 22.080s | 0.079s |
| CAA-Policy | CARLA 0.9.11, Town04-Opt | 64 slots | 87.5% | 2.3% | 0.8% | 3.5% | 미보고 | 3.8% | 미보고 | 미보고 | 미보고 | 미보고 |
| Dino-Diffusion DDP-seg | Town04, Same/Mild/Large | 날씨별 192 | 100% | 0% | 0% | 0% | 0% | 0% | 0.28~0.30m | 0.87~1.02° | 21.24~21.47s | 0.11~0.12s |
| 이 저장소 최종 Model 5 | CARLA 0.9.15, Town05 | 96/384 | 평가 대기 | 평가 대기 | 평가 대기 | 평가 대기 | 평가 대기 | 평가 대기 | — | — | — | — |

근거:

- [E2E Parking Dataset: An Open Benchmark for End-to-End Autonomous Parking](https://arxiv.org/html/2504.10812)
- [End-to-End Visual Autonomous Parking via Control-Aided Attention](https://arxiv.org/html/2509.11090)
- [Dino-Diffusion: Modular Designs Bridge the Cross-Domain Gap in Autonomous Parking](https://arxiv.org/html/2510.20335)

이 표는 시험 규모와 지표 해석을 맞추기 위한 참고표입니다. CARLA 버전, 맵, 슬롯 배치, 초기 자세와 모델 입력이 달라 논문 시스템 간 직접 순위표로 사용할 수 없습니다.

## “논문식 그대로”의 범위

이 저장소는 논문의 지표 정의, 성공 경계값, 40초 제한, 7.5km/h 속도, 16 × 6 반복 구조와 384회 최종 반복을 그대로 적용합니다. 다만 논문과 완전히 같은 simulator 시험은 아닙니다.

- 이 프로젝트: CARLA `0.9.15`, `Town05`, 4-camera CVT + semantic LiDAR + Hybrid A*
- E2E Parking/CAA-Policy: 주로 CARLA `0.9.11`, `Town04/Town04-Opt`
- 논문 그림 속 여섯 초기 위치의 절대 좌표는 공개되지 않아 이 저장소가 Town05 좌표계에 고정한 오프셋을 사용합니다.
- 이 프로젝트는 한 시점의 CVT 결과로 목표 슬롯을 검출한 뒤 Hybrid A*를 실행하므로 논문의 end-to-end 반복 추론 방식과 AIT 호출 빈도가 다릅니다.

따라서 결과 명칭은 `E2E Parking v2-compatible protocol on CARLA 0.9.15 Town05`로 기록합니다. 논문 leaderboard의 재현값이라고 부르지 않습니다.

## 부록: 과거 개발 로그

Model 5 epoch 18의 실제 Town05 수동 개발 세션을 회고 분석했습니다.

| 항목 | 회고 분석값 |
|---|---:|
| 2m 이상 이동한 full-motion 구간 | 39 |
| 기하 조건만 만족 | 26 / 39 = **66.7%** |
| 기하 조건과 40초 제한을 모두 만족 | 14 / 39 = **35.9%** |
| 위 14개 구간 APE | **0.249m** |
| 위 14개 구간 AOE | **0.415°** |
| 위 14개 구간 APT | **35.31초** |
| collision rate | **측정 불가** |

분석 절차는 다음과 같습니다.

1. 실행 인자에 `combined_full_stage3_20260719` 체크포인트가 기록된 세션만 선택했습니다.
2. `autopark_control_log.csv`를 연속 CARLA frame 단위의 주행 구간으로 나눴습니다.
3. 짧은 선택·취소 시도를 제거하기 위해 시작점부터 종료점까지 2m 이상 이동한 39개 구간만 남겼습니다.
4. 당시 로그에 목표 슬롯 ID가 없었으므로 수동 보정된 Town05 슬롯 60개 중 최종 차량 중심과 가장 가까운 슬롯을 목표 대리값으로 사용했습니다.
5. 해당 슬롯 좌표계에서 횡·종 오차와 yaw 오차를 계산하고 논문식 기하 경계값을 적용했습니다.
6. 첫 제어 frame부터 마지막 `0.35km/h` 초과 frame 다음 tick까지를 주차 시간으로 계산했습니다.

이 분석의 39개 구간은 고정 매니페스트가 아니라 사용자가 시작점과 슬롯을 선택한 개발 주행입니다. 특히 목표 슬롯 대리값은 잘못된 슬롯에 주차한 경우를 목표 성공처럼 계산할 수 있고, 당시 라이브 추론기에 collision sensor가 없었으므로 CR을 0%라고 간주할 수 없습니다. 따라서 `35.9%`는 **비공식 성공 대리값**이며 TSR 또는 최신 epoch 21의 성능이 아닙니다. 최종 성능표와 논문 비교 행은 고정 평가가 끝날 때까지 비워 둡니다.

같은 세션에서 첫 CUDA 초기화 요청을 제외한 32회의 worker 지연시간은 mean 90.5ms, median 91.7ms, p95 97.4ms였습니다. 이 값도 최종 체크포인트 AIT가 아니라 개발 환경 참고값입니다.
