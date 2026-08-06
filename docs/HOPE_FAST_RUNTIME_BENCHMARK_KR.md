# HOPE Tesla 20m 학습 런타임 최적화 검증

## 적용 범위

- 입력 계약: 차량 중심 `20m x 20m`, 원본 `200 x 200`, 정책 입력 `64 x 64`
- 차량: CARLA `vehicle.tesla.model3`
- 장면: HOPE `Normal`, `Complex`, `Extrem`
- 학습 알고리즘과 보상: 원본 HOPE SAC 유지

## 최적화

1. `500 x 500` 전체 Pygame 화면을 회전한 뒤 자르던 경로를 차량 중심
   `200 x 200` 직접 semantic raster 경로로 교체했다.
2. headless 학습에서 화면 갱신과 100 FPS wall-clock 제한을 제거했다.
3. Action Mask의 float64 중간 텐서를 boolean 연산으로 교체했다.
4. 20회 Euler 미세 적분을 수학적으로 같은 폐형식 삼각합으로 계산했다.
5. Replay deque 무작위 인덱싱과 사용하지 않는 `next_state` 생성을 제거했다.
6. Replay Tensor 변환과 StateNorm용 관측 복사를 벡터화·경량화했다.
7. 매 20 episode 수행하던 전체 reward plot을 1,000 episode 간격의
   벡터화된 이동평균으로 변경했다.

## 동등성 검증

- Action Mask: 무작위 LiDAR 500개에서 원본과 완전 동일
- 동역학 단일 스텝 최대 위치 오차: `1.5e-14 m` 이하
- 동역학 10,000회 누적 최대 위치 오차: `4.8e-13 m` 이하
- Replay sampled values: 완전 동일
- StateNorm shallow-copy: 200개 시퀀스에서 완전 동일
- 1,200 환경 스텝 종료 결과: 원본/가속 경로 동일
- 직접 BEV의 64 x 64 평균 절대 차이: 시드에 따라 약 `0.008~0.013`
  (`0~1` 범위). 차이는 대부분 polygon 경계의 1픽셀 rasterization이다.

## 처리량

- 전체 환경 A/B: `75.0 -> 109.0 step/s` (`1.45x`)
- Action Mask 단독: `321 -> 829 call/s` (`2.58x`)
- 동역학 단독: `16,438 -> 58,233 call/s` (`3.54x`)
- Replay gather 단독: 약 `2.36x`
- 실제 본학습 워밍업: 약 `78 -> 116~126 step/s`
- 실제 SAC update 시작 직후: 기존 약 `50~52 step/s`, 최종 v2 약
  `105~109 step/s`

## 현재 실행

- run: `hope_original_pygame_tesla_20m_fast_v2_seed42`
- encoder: `checkpoints/hope_original_tesla_20m_fast/autoencoder.pt`
- encoder validation MSE: `0.004495489889134964`
- 이전 실행과 체크포인트는 삭제하지 않고 별도 디렉터리에 보존했다.

