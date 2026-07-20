# Model 5 epoch 22 TSR 우선 경로 생성 고정 96회 결과

## 시험 범위

이 결과는 2026-07-21에 Model 5 epoch 22 `best.pt`와 TSR 우선 Hybrid A* 경로 생성기를 고정하고 CARLA `0.9.15` `Town05`에서 실행한 `core` 1반복 시험입니다.

- 프로토콜: E2E Parking v2-compatible
- 목표 슬롯: 16개
- 초기 자세: 슬롯당 6개
- 전체 에피소드: 96개
- 날씨: `ClearNoon`
- 에피소드 제한: 40 simulation seconds
- 경로 탐색 wall-clock 예산: 최대 30초
- 성공 허용치: 횡 `≤0.6m`, 종 `≤1.0m`, yaw `≤10°`

논문의 지표와 반복 구조를 사용하지만 CARLA 버전, 맵, 주차장 배치가 다르므로 논문 leaderboard의 직접 재현 결과는 아닙니다. 4반복 384회 안정성 평가는 별도로 필요합니다.

## 공식 end-to-end 결과

| 지표 | 결과 |
|---|---:|
| TSR | **97.917% (94/96)** |
| TFR | 0% |
| NTSR / NTFR | 0% / 0% |
| CR | **0% (0/96)** |
| OR | **0% (0/96)** |
| TR | **2.083% (2/96)** |
| APE | **0.448m** |
| AOE | **1.066°** |
| APT | **27.029s** |
| AIT | **0.067s** |

성공 주행의 최대 위치 오차는 `0.672m`, 최대 yaw 오차는 `3.767°`, 실행시간 범위는 `23.05–34.35s`였습니다. 위치 성공 판정은 목표 슬롯 좌표계의 횡·종 오차를 별도로 사용하므로 유클리드 위치 오차가 `0.6m`보다 클 수 있습니다.

## 경로 생성기 기준 결과

두 timeout은 모두 planner 호출 전 CVT 목표 슬롯 검출 실패였습니다.

| 구분 | 결과 |
|---|---:|
| CVT 목표 검출 성공 | 94/96 |
| 검출 후 경로·주차 성공 | **94/94 (100%)** |
| 검출 후 planner 실패 | **0** |
| 검출 후 collision | **0** |
| 검출 후 outbound | **0** |
| 검출 후 40초 timeout | **0** |

`94/94`는 경로 생성기를 진단하기 위한 조건부 수치이며 공식 논문식 TSR은 전체 96개를 분모로 한 `94/96`입니다.

## 초기 자세별 결과

| 초기 자세 | 성공/전체 | TSR | Timeout | Collision | Outbound |
|---|---:|---:|---:|---:|---:|
| `far_left` | 15/16 | 93.75% | 1 | 0 | 0 |
| `middle_left` | 15/16 | 93.75% | 1 | 0 | 0 |
| `near_left` | 16/16 | 100% | 0 | 0 | 0 |
| `near_right` | 16/16 | 100% | 0 | 0 | 0 |
| `middle_right` | 16/16 | 100% | 0 | 0 | 0 |
| `far_right` | 16/16 | 100% | 0 | 0 | 0 |

실패 에피소드는 다음 두 개뿐입니다.

| Episode | 목표/자세 | 종료 사유 | Planner 호출 |
|---:|---|---|---|
| 31 | `lot0_back_05/far_left` | `target_detection_failure`, nearest `10.345m` | 아니요 |
| 74 | `lot2_front_03/middle_left` | `target_detection_failure`, nearest `8.364m` | 아니요 |

## 이전 고정 기준선과 비교

| 지표 | 이전 기준선 | TSR 우선 경로 생성기 | 변화 |
|---|---:|---:|---:|
| Target success | 79/96 | **94/96** | **+15회** |
| TSR | 82.292% | **97.917%** | **+15.625%p** |
| Collision | 3 | **0** | **-3** |
| Outbound | 2 | **0** | **-2** |
| Timeout | 12 | **2** | **-10** |
| APE | 0.455m | **0.448m** | -0.007m |
| AOE | 1.006° | 1.066° | +0.060° |
| APT | 26.332s | 27.029s | +0.697s |
| AIT | 0.089s | **0.067s** | -0.022s |

TSR 개선 과정에서도 APE는 소폭 개선됐고 AOE와 APT 변화는 작았습니다. 남은 두 실패는 경로 생성기가 아니라 CVT 목표 검출 단계에 있습니다.

## 경로 생성 변경

- 실제 Town05 주차장 폴리곤을 ego 좌표계로 전달해 경계 위험 경로만 재탐색합니다.
- near 경로는 차량 중심에 약 `0.80m` 경계 여유를 적용하고, far 경로는 물리 차체와 `0.35m` 추종 여유를 보존하는 별도 guard를 사용합니다.
- far 경로는 물리 clearance topology, 제한적인 `0.10m` raster-shell recovery, 고조향 안전 여유를 순차 적용합니다.
- 고조향 안전 경로는 오른쪽 접근 `0.50m`, 왼쪽 접근 `0.41m` 여유를 사용합니다.
- 고조향 재탐색의 gear-switch cost를 `12.0`으로 올려 40초 안에 끝나지 않는 multi-cusp 경로를 억제합니다.
- 대체 경로가 실제 주차장 폴리곤을 벗어나면 기존의 검증된 경로를 유지합니다.
- terminal dock 순서, cusp 정지 허용치와 gear-change hold를 경로 형태에 맞게 조정했습니다.

성공 94회의 planner 시간은 평균 `4.304s`, 중앙값 `2.576s`, p95 `13.746s`, 최대 `23.591s`였습니다. 이 값은 CVT AIT나 CARLA 주차 실행시간 APT와 별개의 wall-clock 경로 탐색 시간입니다.

## 원본 파일과 checksum

저장소에 보존된 [평가 프로토콜](model5_epoch22_tsr_priority_core96_20260721/benchmark_protocol.json), [96회 에피소드 CSV](model5_epoch22_tsr_priority_core96_20260721/benchmark_episodes.csv), [요약 JSON](model5_epoch22_tsr_priority_core96_20260721/benchmark_summary.json)은 최종 평가 직후 생성된 원본입니다.

| 파일 | SHA-256 |
|---|---|
| `benchmark_protocol.json` | `987F425BC53DCA3EC4E713A6D2AF968CBC78EB518DF4E10E292DA0CDFC33375A` |
| `benchmark_episodes.csv` | `02BB946A22224DFFBBF25A4F834E858126E5B4678953DE914E34C3B099F88646` |
| `benchmark_summary.json` | `994456D93137839FB0FC79A28132CD75B2CE899345D34785EDD43C589E982C2B` |
