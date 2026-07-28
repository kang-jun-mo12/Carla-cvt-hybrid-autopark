# Q-learning Stop Gate checkpoint

`best.npz`는 CARLA Python 프로세스가 직접 읽는 tabular Q-learning 체크포인트다. PyTorch worker가 필요하지 않다.

## 구조

- format: `dynamic_avoidance_tabular_q_stop_gate_v2`
- table: `17,280 states × 2 actions`
- actions: `normal`, `stop`
- observation: live dynamic 81차원 관측을 8개 축으로 이산화
- control: `stop`이면 throttle 0, brake 1.0

## 학습

- seed: 17
- expert prefill: 50,000 steps
- Q-learning: 250,000 steps
- alpha: 0.12
- gamma: 0.99
- epsilon: 1.0 → 0.03
- pedestrian-only synthetic environment

## 최종 500-episode 평가

- success: 62.8%
- collision: 6.0%
- timeout: 31.2%
- hazard recall: 99.91%
- clear normal rate: 92.60%
- stop-gate accuracy: 96.62%

`best.json`에 전체 설정과 평가 메타데이터, `training_metrics.csv`에 25,000-step 간격 평가값이 들어 있다. 이 체크포인트는 합성 환경 학습 결과이며 실제 차량 안전 인증이 아니다.
