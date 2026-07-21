# Model 5 epoch 22 고정 96회 결과

## 평가 상태

이 결과는 2026-07-21에 Model 5 epoch 22 `best.pt`를 고정하고 CARLA `0.9.15` `Town05`에서 실행한 `core` 1반복 기준선입니다. E2E Parking v2 호환 지표와 16개 슬롯 × 6개 초기 자세 구조를 사용했지만, 논문의 CARLA 버전·맵·주차장과 동일한 leaderboard 재현 시험은 아닙니다. 최종 4반복 384회 안정성 평가는 아직 실행하지 않았습니다.

| 항목 | 값 |
|---|---|
| 체크포인트 epoch | 22 |
| 체크포인트 validation loss | `0.04349132139339215` |
| 체크포인트 SHA-256 | `B05B83B66CBB268011A4E704FA2FA9E79BFA85D41A47FCCB14C87F06DCBEC33A` |
| 프로토콜 | `e2e-parking-v2-compatible` |
| 평가 모드 | `fixed_protocol` |
| CARLA / map | `0.9.15` / `Town05` |
| 에피소드 | 96 |
| 날씨 / seed | `ClearNoon` / `42` |
| 계획 전역 제한 | 8초 |
| 주행 제한 | 40 simulation seconds |
| 성공 안정화 | 20 frames, 20Hz에서 1초 |

## 전체 결과

| 지표 | 결과 |
|---|---:|
| TSR | **82.292% (79/96)** |
| TFR | 0% |
| NTSR / NTFR | 0% / 0% |
| CR | **3.125% (3/96)** |
| OR | **2.083% (2/96)** |
| TR | **12.500% (12/96)** |
| APE | **0.455m** |
| AOE | **1.006°** |
| APT | **26.332s** |
| AIT | **0.089s** |

`APE`, `AOE`, `APT`는 target-success 79회에서 계산했고 `AIT`는 전체 96회에서 계산했습니다. 성공 주행의 위치 오차 최대값은 `0.676m`, yaw 오차 최대값은 `3.985°`입니다. 성공 판정은 목표 슬롯 좌표계의 횡 오차 `≤0.6m`, 종 오차 `≤1.0m`, yaw 오차 `≤10°`를 사용하므로 유클리드 위치 오차가 0.6m보다 클 수 있습니다.

## 초기 자세별 결과

| 초기 자세 | 성공/전체 | TSR | Timeout | Collision | Outbound |
|---|---:|---:|---:|---:|---:|
| `far_left` | 7/16 | 43.75% | 6 | 2 | 1 |
| `middle_left` | 15/16 | 93.75% | 1 | 0 | 0 |
| `near_left` | 15/16 | 93.75% | 1 | 0 | 0 |
| `near_right` | 15/16 | 93.75% | 0 | 0 | 1 |
| `middle_right` | 15/16 | 93.75% | 1 | 0 | 0 |
| `far_right` | 12/16 | 75.00% | 3 | 1 | 0 |

수동 추론에서 자주 사용한 중앙 4개 자세는 합계 **60/64회(93.75%)** 성공했습니다. 고정 시험은 통로 가장자리의 `far_left/far_right` 32회도 같은 비중으로 포함하며, 이 두 자세는 합계 **19/32회(59.38%)** 성공해 전체 TSR을 낮췄습니다. 따라서 과거 수동 체감과 96회 결과는 서로 모순되는 통계가 아니라 시험 시작 자세 분포가 다른 결과입니다.

## 실패 원인

| 원인 | 횟수 | 전체 비율 |
|---|---:|---:|
| 8초 planner deadline | 8 | 8.333% |
| 목표 슬롯 탐지 실패 | 3 | 3.125% |
| 주변 차량 collision | 3 | 3.125% |
| 주차영역 이탈 | 2 | 2.083% |
| 40초 주행 timeout | 1 | 1.042% |

planner deadline 8건 중 5건이 `far_left`, 3건이 `far_right`에서 발생했습니다. collision 3건은 모두 후진 중 주변 주차 차량과의 접촉이었고, `far_left` 2건과 `far_right` 1건이었습니다. 다음 개선 우선순위는 가장자리 시작 자세의 통로 진입 topology와 CVT 목표 슬롯 탐지 안정성입니다.

## 계획시간과 시간 최적화

| 범위 | N | 평균 | 중앙값 | p95 | 최대 |
|---|---:|---:|---:|---:|---:|
| 성공 주행 planner | 79 | 2.078s | 1.026s | 5.097s | 5.117s |
| planner가 실행된 전체 | 93 | 2.729s | 1.029s | 8.089s | 8.125s |
| 전체 CVT inference | 96 | 0.089s | 0.084s | 0.094s | 0.469s |

동일한 `lot0_front_03/far_left`와 같은 checkpoint를 사용한 최적화 전후 단일 회귀 주행은 다음과 같습니다.

| 버전 | 결과 | planner | 최종 위치 오차 | 최종 yaw 오차 |
|---|---|---:|---:|---:|
| 정밀 품질 재탐색 유지 | 성공 | 8.451s | 0.529m | 1.504° |
| 짧은 라이브 예산에서 유효 topology 재사용 | 성공 | **5.116s** | **0.527m** | **1.798°** |

planner 시간은 **39.5% 감소**했고 최종 위치·각도 정확도는 비슷하게 유지됐습니다. 전역 deadline 공유, 정밀 후보·detour·fallback의 남은 예산 제한, 종단 삽입 `2.0km/h`, 정렬 `1.4km/h`, 내부 완료 yaw `7.5°`, 안정화 20 frame을 적용한 뒤 공식 96회를 실행했습니다.

## 원본 결과 무결성

저장소에 보존된 [평가 프로토콜](model5_epoch22_core96_20260721/benchmark_protocol.json), [96회 에피소드 CSV](model5_epoch22_core96_20260721/benchmark_episodes.csv), [요약 JSON](model5_epoch22_core96_20260721/benchmark_summary.json)은 평가 직후 생성된 원본입니다.

| 파일 | SHA-256 |
|---|---|
| `benchmark_protocol.json` | `AE9CCC1E1057A7BA6147B113B5F4AEAD6F6B35308FFB7C15CBC94D07CF99A461` |
| `benchmark_episodes.csv` | `362A968A06E779A818BF5FA5505456CA408D04A862AF273D673B5BB1CB94A795` |
| `benchmark_summary.json` | `494A170F1E874F6C61BD8CB8D84501B35B8440CBDDF10B22738E9F2B3AEB30A2` |
