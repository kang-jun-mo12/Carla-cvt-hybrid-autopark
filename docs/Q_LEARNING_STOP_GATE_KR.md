# 동적 보행자 정지를 위한 Q-learning Stop Gate

## 1. 목적

이 Q-learning 모델은 새 주차 경로를 만들거나 보행자를 우회하지 않는다. CVT와 Hybrid A*가 만든 기존 주차 경로 및 조향을 그대로 사용하면서, Semantic LiDAR로 추적한 보행자가 위험할 때만 차량 진행을 차단한다.

모델의 출력은 다음 두 가지뿐이다.

| Q-learning 선택 | 의미 | 원시 액션 | 실제 적용 |
|---|---|---:|---|
| `normal` | 개입 없음 | `[1, 0]` | 기존 throttle·steer 유지 |
| `stop` | 정지 게이트 닫힘 | `[-1, 0]` | throttle 0, brake 1.0, 기존 steer 유지 |

`normal`은 새로운 주행 동작이 아니라 “기존 제어기에 개입하지 않음”이다. 따라서 강화학습이 차량에 실제로 추가하는 동작은 `stop` 하나뿐이다. 이전의 `slow`, `crawl`, 좌·우 조향 액션은 모두 제거했다.

## 2. 전체 흐름

```text
Semantic LiDAR 포인트
  -> 보행자만 검출 및 프레임 간 추적
  -> 차량 좌표계 위치·속도 계산
  -> TTC와 최근접 거리 계산
  -> 81차원 관측 생성
  -> 안전 관련 값 8개를 이산화
  -> Q[state, normal]과 Q[state, stop] 비교
  -> normal이면 기존 Hybrid A* 제어 유지
     stop이면 즉시 throttle 0, brake 1.0
```

CARLA의 보행자 GT 위치를 제어 입력으로 직접 쓰는 구조가 아니다. LiDAR 포인트의 semantic tag와 actor id로 보행자 점들을 분리하고, 프레임 간 중심점 변화로 속도를 추정한 결과가 입력이다.

## 3. 상태 공간

실시간 제어기는 먼저 다음과 같은 81차원 연속 관측을 만든다.

```text
9개 전역 값 + 최대 8개 트랙 x 트랙당 9개 값 = 81
```

전역 값에는 차량 속도, 전진/후진 방향, 경로 및 헤딩 오차, 계획 속도, 현재 조향, 트랙 수, 최근접 여유 거리, 최소 TTC가 들어간다. 트랙에는 차량 진행 방향 기준 위치·속도, 크기, 클래스 정보가 들어간다.

Tabular Q-learning에는 연속값 전체를 그대로 넣을 수 없으므로 다음 8개 축으로 이산화한다.

| 상태 축 | 구간 수 |
|---|---:|
| 최소 TTC: 1.15초, 2초, 3초 경계 | 4 |
| 진행 방향 거리: 0m, 3m, 6m 경계 | 4 |
| 횡방향 위치: -1.5m, -0.35m, 0.35m, 1.5m 경계 | 5 |
| 횡방향 움직임: 없음·정지·경로 접근·이탈 | 4 |
| 차량 속도: 0.5km/h, 3km/h 경계 | 3 |
| 전진 또는 후진 | 2 |
| 최근접 여유 거리: 0.75m, 2m 경계 | 3 |
| 트랙 수: 0개, 1개, 2개 이상 | 3 |

전체 상태 수는 다음과 같다.

```text
4 x 4 x 5 x 4 x 3 x 2 x 3 x 3 = 17,280 상태
```

액션이 2개이므로 Q-table 크기는 `17,280 x 2 = 34,560`개 값이다.

후진할 때는 x 위치와 x 속도의 부호를 뒤집어 현재 차량 진행 방향을 항상 양의 x로 맞춘다. 그래서 같은 Q-table이 전진과 후진 위험을 모두 처리할 수 있다.

## 4. 정지 학습 기준

학습용 stop label은 TTC 위험과 정적 근접 위험의 합으로 만든다.

```text
TTC 위험 = 추적 보행자가 있고 최소 TTC <= 3.0초

근접 위험 = 추적 보행자가 있고
            진행 방향 거리 <= 6.0m,
            횡방향 |y| <= 1.5m,
            최근접 여유 거리 <= 2.0m

정지 위험 = TTC 위험 또는 근접 위험
```

TTC는 충돌 방향으로 움직이는 보행자를 잡는다. 정지한 보행자는 상대 속도 때문에 TTC가 무한대가 될 수 있으므로, 주차 경로 바로 안에 서 있는 보행자를 처리하기 위해 근접 조건을 함께 쓴다.

이 임계값들은 Q 상태 구간 경계와 일치한다. 즉, 이산화된 하나의 상태 안에 stop과 normal 정답이 섞이지 않도록 구성했다.

## 5. Q 값 갱신

알고리즘은 신경망이 없는 고전적인 tabular Q-learning이다.

```text
target = reward + gamma * max(Q[next_state])

Q[state, action] = Q[state, action]
                 + alpha * (target - Q[state, action])
```

에피소드가 끝나면 다음 상태의 Q 값은 더하지 않는다. 이번 학습에서는 `alpha=0.12`, `gamma=0.99`를 사용했다.

학습 중에는 epsilon-greedy로 행동한다.

```text
확률 epsilon     : normal/stop 중 무작위 탐색
확률 1-epsilon : 현재 Q 값이 가장 큰 행동 선택
```

epsilon은 25만 학습 스텝의 앞 80% 구간에서 `1.0`에서 `0.03`까지 감소시켰다. 실제 추론에서는 epsilon이 0이므로 항상 `argmax(Q[state])`를 사용한다.

학습 분포에서 만나지 못한 위험 상태가 두 Q 값의 0 동률 때문에 `normal`이 되지 않도록, 전체 상태에 `0.05`의 작은 사전 Q 값을 넣는다. TTC/근접 위험 상태는 `stop` 쪽에, 안전 상태는 `normal` 쪽에 넣는다. 실제 보상으로 학습된 Q 값은 수십~수백 단위이므로 이 작은 값은 방문한 상태의 학습을 지배하지 않는다.

## 6. 보상 설계와 전문가 선학습

시뮬레이션 환경의 진행 보상, 경로 오차 감점, TTC 위험 감점, 충돌 `-45`, 목표 도달 `+30`, 시간 초과 `-8`에 stop-gate 전용 보상을 추가했다.

| 현재 상태 | 선택 | 추가 보상 |
|---|---|---:|
| 위험 | `stop` | `+8.0` |
| 위험 | `normal` | `-18.0` |
| 안전 | `stop` | `-1.0` |
| 안전 | `normal` | `+0.15` |
| 충돌 | 어느 선택이든 | 추가 `-55.0` |

이 구조는 위험 상태를 놓치지 않게 하면서도 모든 상태에서 계속 멈추는 정책을 감점한다.

무작위 행동만으로 시작할 때 충돌 경험이 과도해지는 문제를 줄이기 위해 먼저 50,000 스텝을 채웠다. 각 상태에서 위의 TTC·근접 기준으로 `normal` 또는 `stop`을 고른 뒤에도 Q-learning 갱신식을 그대로 사용했다. 이후 250,000 스텝 동안 epsilon-greedy 탐색으로 본 학습을 진행했다.

## 7. 이번 학습 결과

새 모델은 기존 다중 액션 체크포인트와 분리해서 저장했다.

```text
checkpoints/dynamic_avoidance_qlearning_stop_gate/best.npz
```

seed 17, 보행자 전용 합성 환경, 25,000 스텝마다 서로 다른 500개 에피소드로 평가한 최종 best 결과는 다음과 같다.

| 항목 | 결과 |
|---|---:|
| 선택된 학습 스텝 | 250,000 |
| 학습 에피소드 | 1,950 |
| 위험 상태 정지 재현율 | 99.91% |
| 안전 상태 정상 진행률 | 92.60% |
| stop-gate 전체 정확도 | 96.62% |
| 성공률 | 62.8% |
| 충돌률 | 6.0% |
| 시간 초과율 | 31.2% |
| 방문한 이산 상태 | 1,807 / 17,280 |

시간 초과율이 남는 이유는 이 모델에 우회 액션이 없기 때문이다. 보행자가 경로에 계속 머물면 안전하게 정지한 상태로 에피소드가 끝날 수 있다. 이 수치는 합성 환경 평가이며 CARLA 실차 성능을 그대로 보장하지는 않는다.

## 8. 실시간 적용 방식

Q-learning 모드에서는 선택된 액션을 매 LiDAR 프레임마다 다시 계산한다.

- `normal`: 기존 CVT·Hybrid A* throttle과 steer를 그대로 통과시킨다.
- `stop`: 액션 평활화를 거치지 않고 즉시 throttle 0, brake 1.0을 적용한다.
- 조향 잔차는 항상 0이므로 기존 주차 경로 조향을 바꾸지 않는다.
- 정지 보행자가 가까이 있지만 TTC 위험 목록에는 없더라도 Q stop 결정을 무시하지 않는다.
- 보행자가 지나가 상태가 안전 구간으로 바뀌고 `normal`의 Q 값이 커지면 기존 주차 제어가 다시 진행한다.

현재 추론기의 동적 장애물 정책은 Q-learning stop gate 하나로 고정된다. 별도 규칙 기반 safety shield는 없으며, HUD의 `q=stop`과 `DYN qlearning STOP`은 Q-table이 선택한 정지만 보여 준다. TTC와 최근접 거리는 Q 상태 계산과 관찰용 지표이고 제어기를 직접 정지시키지 않는다.

## 9. 실행과 로그 확인

```powershell
.\run_caa_grid_cvt_parking_inference.ps1
```

Q 체크포인트가 없으면 추론기 시작을 중단한다. 실행 중 Q 출력이 `normal/stop` 형식이 아니면 다른 정책으로 fallback하지 않고 즉시 throttle 0, brake 1.0을 적용한다.

HUD와 `autopark_control_log.csv`에서 다음 값을 확인할 수 있다.

- `dynamic_q_state`: 이산 상태 번호
- `dynamic_q_action`: `normal` 또는 `stop`
- `dynamic_q_value`: 선택 액션의 Q 값
- `dynamic_speed_scale`: `normal=1.0`, `stop=0.0`
- `dynamic_q_stop_gate`: Q가 실제로 stop 게이트를 닫았는지 여부
- `dynamic_q_fail_closed`: Q 출력 누락·형식 오류로 fail-closed 정지가 적용됐는지 여부
- `dynamic_min_ttc_s`, `dynamic_clearance_m`: Q 상태 및 관찰용 위험 지표

## 10. 관련 파일

| 파일 | 역할 |
|---|---|
| `scripts/dynamic_avoidance_qlearning.py` | 상태 이산화, 위험 label, 2액션 Q-table, 저장·로드 |
| `scripts/train_dynamic_avoidance_qlearning.py` | 보상 shaping, 전문가 선학습, epsilon-greedy 학습·평가 |
| `scripts/dynamic_avoidance_training_env.py` | 빠른 합성 주차·보행자 환경 |
| `scripts/dynamic_obstacle_avoidance.py` | LiDAR 관측, TTC 계산, Q stop의 실제 제어 적용 |
| `scripts/run_caa_grid_cvt_parking_inference.py` | CARLA 추론 연결, HUD와 CSV 기록 |
| `tests/test_dynamic_avoidance_qlearning.py` | 상태, 이진 액션, 위험 판정, Q 갱신, 체크포인트 검사 |
| `checkpoints/dynamic_avoidance_qlearning_stop_gate/best.npz` | 현재 실시간 추론용 Q-table |

## 11. 한계

- 정지 전용이므로 보행자를 돌아가는 경로를 만들 수 없다.
- 17,280개 상태 중 학습에서 방문하지 않은 상태는 기본적으로 `normal`이다.
- 합성 환경과 CARLA의 보행자 움직임, LiDAR 노이즈에는 차이가 있다.
- 별도 안전 실드가 없으므로 Q-learning의 오판이 차량 제어에 그대로 반영될 수 있다. 이 구성은 CARLA 연구·검증용이며 실제 안전 운용을 보장하지 않는다.
