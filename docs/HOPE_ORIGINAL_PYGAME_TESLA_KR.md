# HOPE 원본 Pygame + CARLA Tesla Model 3 학습

이 경로는 자체 2D 환경을 사용하지 않는다. 공개 HOPE 저장소의 Tactics2D/Pygame
환경, `ParkingMapNormal`, 보상, RS 하이브리드 정책, Action Mask, SAC 및
Transformer 구현을 직접 실행한다. 변경되는 것은 차량 프로필과 명백한 Target
5차원 오타뿐이다.

## 차량 프로필

- CARLA blueprint: `vehicle.tesla.model3`
- length: `4.7917795 m`
- width: `2.16345 m`
- wheelbase: `3.004647 m`
- front overhang: `0.80687972 m`
- rear overhang: `0.98025278 m`
- equivalent bicycle maximum steering: `0.9809930781 rad` (`56.2068 deg`)
- speed range: `[-2.5, 2.5] m/s`

`HOPE_VEHICLE_PROFILE=original`은 공개 코드의 `4.69 x 1.94 m`, wheelbase
`2.8 m`, maximum steering `0.75 rad`를 그대로 유지한다.

Tesla 프로필을 선택하면 동일한 상수에서 다음 항목이 자동으로 다시 계산된다.

- 차량 polygon과 충돌 검사
- Pygame BEV에 그려지는 ego/목표 차량 크기
- Normal/Complex/Extrem 주차 공간 범위
- RS 곡률과 최소 회전 반경
- LiDAR 차체 기준 거리
- 42개 Action Mask 후보의 swept vehicle box

## 입력과 학습

- 원본 Pygame RGB 렌더: `256 x 256`
- 원본 이미지 처리: `64 x 64 x 3`
- LiDAR: 120 rays, 10 m
- Target: `[distance, cos(bearing), sin(bearing), cos(goal_yaw), sin(goal_yaw)]`
- Action Mask: 42
- 학습 장면: 원본 절차 생성 `Normal`, `Complex`, `Extrem`
- SAC actor/critic: 새 가중치에서 시작
- replay/update/RS/reward: 공개 HOPE SAC 코드 사용
- total episodes: 100,000

공개 auto-encoder를 초기값으로 사용하되, 원본 Pygame에서 Tesla 장면 12,000개를
다시 수집하여 MSE reconstruction으로 20 epoch 적응한다. 이후 encoder를 공개
HOPE 방식처럼 Actor와 두 Critic에 로드하고 고정한다.

## 실행

```powershell
powershell.exe -ExecutionPolicy Bypass -File .\train_hope_original_tesla.ps1
```

창을 유지하며 실행하려면 다음 파일을 더블클릭한다.

```text
start_hope_original_tesla_training.cmd
```

기본 실행 이름은 `hope_original_pygame_tesla_seed42`이다. 학습 상태는 다음에
저장된다.

```text
third_party/HOPE/src/log/exp/hope_original_pygame_tesla_seed42/status.json
logs/hope_original_tesla/hope_original_pygame_tesla_seed42/training.stdout.log
```

체크포인트는 원본 HOPE 주기에 따라 2,000 episode마다 저장된다.

