# CVT 추론, 후처리, CARLA Ego 차량 통합 명세

작성 기준일: 2026-07-12  
대상 월드: CARLA `Town05`  
대상 CVT 체크포인트: `checkpoints/caa_grid_cvt_parking_v2l_resnet_polygiou_newdata_ext4_ubuntu/best.pt`

이 문서는 현재 저장소의 실제 코드와 체크포인트, 실행 중인 CARLA 빌드에서 조회한 `vehicle.tesla.model3` 기본 물리값을 기준으로 작성했다. 제조사 실차 제원이 아니라 CARLA 액터의 충돌 바운딩 박스와 `VehiclePhysicsControl` 값이다.

## 1. 관련 코드 위치

| 역할 | 파일 |
|---|---|
| CVT 학습 모델 및 `forward()` | `scripts/train_caa_grid_cvt_parking.py` |
| CVT 추론 worker, 전처리, 후처리 | `scripts/caa_grid_cvt_parking_inference_worker.py` |
| polygon decode 및 NMS | `scripts/infer_caa_grid_cvt_parking.py` |
| CVT와 정책 모델 통합 worker | `scripts/cvt_feature_widebev_inference_worker.py` |
| CARLA 라이브 추론기 | `scripts/run_cvt_feature_widebev_parking_inference.py` |
| 차량, 카메라, 속도 설정 | `scripts/parking_data_collector.py` |
| 오프라인 CVT 산출물 생성 | `scripts/precompute_offline_cvt_bev.py` |

## 2. 전체 CVT 추론 흐름

```text
CARLA RGB cameras
  front/rear/left/right, 각 400x300 BGR uint8
        |
        v
BGR -> RGB -> [0,1] -> ImageNet normalize
        |
        v
images [B,4,3,300,400]
        |
        v
EfficientNetV2-L, endpoint 3/5
  level 0: 카메라당 [96,38,50]
  level 1: 카메라당 [224,19,25]
        |
        v
1x1 projection + camera geometry + camera embedding + level embedding
  level 0 image tokens: 4*38*50 = 7,600
  level 1 image tokens: 4*19*25 = 1,900
        |
        v
256 learned BEV queries + ego-frame BEV position embedding
        |
        v
Cross-view attention block x 2 levels
        |
        v
bev_tokens [B,256,264]
bev_map    [B,264,16,16]
        |
        +----------------------+-----------------------+
        |                      |                       |
        v                      v                       v
segmentation head       center heatmap head      polygon ResNet decoder
[B,2,200,200]           [B,2,200,200]            [B,264,16,16]
                                                        |
                                                        v
                                              YOLO-style polygon head
                                              [B,1,15,16,16]
```

### 현재 체크포인트 설정

| 항목 | 값 |
|---|---:|
| epoch | 34 |
| validation loss | 0.08712671469012317 |
| 전체 파라미터 | 126,517,115 |
| backbone | `efficientnet_v2_l` |
| pretrained 초기화 | `true` |
| backbone endpoints | `3,5` |
| endpoint channels | `96, 224` |
| endpoint HxW | `38x50, 19x25` |
| BEV query grid | `16x16`, 총 256 query |
| model dimension | 264 |
| attention heads | 6 |
| FFN dimension | 1056 |
| dropout | 0.05 |
| polygon anchors | 1 |
| polygon offset scale | 5.0 m |
| polygon decoder | 264채널 ResNet block 3개 |
| 출력 BEV 범위 | x, y 모두 `[-10, 10] m` |
| 출력 raster | `200x200`, 0.1 m/cell |
| AMP | BF16 |

`poly_raw`의 15개 채널은 다음 의미다.

| 채널 | 의미 |
|---|---|
| 0 | objectness logit |
| 1:3 | `parking`, `vehicle` class logits |
| 3:11 | 네 polygon corner의 `(dx,dy)` 8개 값 |
| 11:15 | 네 corner visibility logits |

현재 추론 decode는 0:11만 사용한다. visibility 4채널은 학습 loss에는 들어가지만 현재 후처리에서는 사용하지 않는다.

## 3. 카메라 입력과 좌표계

### AVM 카메라 배치

모든 위치와 회전은 ego 차량 기준이다.

| 카메라 | x (m) | y (m) | z (m) | pitch | yaw | roll |
|---|---:|---:|---:|---:|---:|---:|
| front | 2.3 | 0.0 | 0.8 | -20° | 0° | 0° |
| rear | -2.3 | 0.0 | 0.8 | -20° | 180° | 0° |
| left | 0.0 | -1.0 | 0.8 | -20° | -90° | 0° |
| right | 0.0 | 1.0 | 0.8 | -20° | 90° | 0° |

공통 카메라 설정:

| 항목 | 값 |
|---|---:|
| 이미지 크기 | 400x300 |
| 수평 FOV | 100° |
| fx, fy | 167.819926235456 px |
| cx, cy | 200.0, 150.0 px |
| sensor tick | 0.0, 매 simulation tick 생성 |

각 image feature 위치에 더하는 geometry vector는 총 8차원이다.

```text
[ego frame ray x,y,z,
 camera origin x,y,z,
 normalized image u,v]
```

BEV 좌표는 ego frame이며 `+x=차량 전방`, `+y=차량 우측`이다. `200x200` raster의 row 0은 `x=+10 m` 쪽이고 row가 증가할수록 후방인 `x=-10 m` 방향으로 간다. column은 `y=-10 m`에서 `y=+10 m` 방향으로 증가한다.

### 실제 전처리 코드

```python
def preprocess_images_bgr(images_bgr, cfg):
    arr = np.asarray(images_bgr)
    if arr.ndim != 4 or arr.shape[0] != len(CAMERAS) or arr.shape[-1] != 3:
        raise ValueError("images_bgr must be [4,H,W,3], got {}".format(arr.shape))
    frames = []
    target_size = (int(cfg.image_width), int(cfg.image_height))
    for index in range(len(CAMERAS)):
        bgr = arr[index]
        rgb = bgr[:, :, ::-1]
        if rgb.shape[1] != target_size[0] or rgb.shape[0] != target_size[1]:
            rgb = np.asarray(Image.fromarray(rgb).resize(target_size, Image.BILINEAR), dtype=np.uint8)
        rgb = rgb.astype(np.float32) / 255.0
        chw = rgb.transpose(2, 0, 1)
        frames.append((chw - CAMERA_MEAN) / CAMERA_STD)
    batch = np.stack(frames, axis=0)[None, ...]
    return torch.from_numpy(batch.copy()).float()
```

정규화 값은 ImageNet 표준이다.

```python
mean = [0.485, 0.456, 0.406]
std  = [0.229, 0.224, 0.225]
```

## 4. 현재 모델의 실제 `forward()`

아래는 현재 모델에서 사용하는 핵심 코드다.

```python
def make_image_tokens(self, feature, level_index):
    cfg = self.cfg
    bcam, _, h, w = feature.shape
    bsz = bcam // len(CAMERAS)
    feat = self.feature_projs[level_index](feature)
    feat = feat.view(bsz, len(CAMERAS), cfg.d_model, h, w).permute(0, 1, 3, 4, 2)
    geom_raw = getattr(self, "geometry_raw_{}".format(level_index)).to(
        device=feature.device,
        dtype=feature.dtype,
    )
    geom = self.geometry_mlps[level_index](geom_raw)
    cam = self.camera_embed.view(1, len(CAMERAS), 1, 1, cfg.d_model)
    level = self.level_embed[level_index].view(1, 1, 1, 1, cfg.d_model)
    tokens = feat + geom.unsqueeze(0) + cam + level
    return tokens.reshape(bsz, len(CAMERAS) * h * w, cfg.d_model)

def forward(self, batch):
    images = batch["images"]
    bsz, cams, channels, height, width = images.shape
    if cams != len(CAMERAS):
        raise ValueError("expected {} cameras, got {}".format(len(CAMERAS), cams))
    x = images.reshape(bsz * cams, channels, height, width)
    features = self.backbone(x)
    bev_pos = self.bev_pos_mlp(self.bev_xy.to(device=images.device, dtype=images.dtype))
    bev = self.bev_queries.to(dtype=images.dtype) + bev_pos.unsqueeze(0)
    bev = bev.expand(bsz, -1, -1)
    for level_index, feature in enumerate(features):
        tokens = self.make_image_tokens(feature, level_index)
        bev = self.cross_blocks[level_index](bev, tokens)
    bev_tokens = self.out_norm(bev)
    bev_map = (
        bev_tokens.view(bsz, self.cfg.query_h, self.cfg.query_w, self.cfg.d_model)
        .permute(0, 3, 1, 2)
        .contiguous()
    )
    seg_logits = self.seg_head(bev_map, (self.cfg.output_height, self.cfg.output_width))
    center_logits = self.center_head(bev_map, (self.cfg.output_height, self.cfg.output_width))
    poly_features = self.poly_decoder(bev_map)
    poly_raw = self.poly_head(poly_features)
    return {
        "bev_tokens": bev_tokens,
        "bev_map": bev_map,
        "poly_features": poly_features,
        "seg_logits": seg_logits,
        "center_logits": center_logits,
        "poly_raw": poly_raw,
    }
```

Cross-view attention은 각 endpoint마다 한 번씩 순차 적용된다.

```python
def forward(self, query, image_tokens):
    attn_out, _ = self.attn(
        self.q_norm(query),
        self.kv_norm(image_tokens),
        self.kv_norm(image_tokens),
        need_weights=False,
    )
    query = query + self.dropout(attn_out)
    query = query + self.ffn(self.ffn_norm(query))
    return query
```

## 5. CVT 원시 출력

실제 샘플 frame `000000`을 CUDA/BF16으로 다시 실행한 결과다.

| key | shape | runtime dtype | min | max | mean | std |
|---|---|---|---:|---:|---:|---:|
| input images | `[1,4,3,300,400]` | float32 | - | - | - | - |
| `bev_tokens` | `[1,256,264]` | float32 | -5.37865 | 3.69839 | -0.00953 | 0.82097 |
| `bev_map` | `[1,264,16,16]` | float32 | -5.37865 | 3.69839 | -0.00953 | 0.82097 |
| `poly_features` | `[1,264,16,16]` | bfloat16 | -0.27930 | 16.5 | 0.27315 | 0.88499 |
| `seg_logits` | `[1,2,200,200]` | bfloat16 | -83.5 | 52.25 | -33.48059 | 22.98065 |
| `center_logits` | `[1,2,200,200]` | bfloat16 | -21.25 | 2.82813 | -8.60936 | 2.63592 |
| `poly_raw` | `[1,1,15,16,16]` | bfloat16 | -104.5 | 105.5 | -0.50760 | 12.35190 |

오프라인 저장 시에는 용량을 줄이기 위해 다음 형식으로 기록된다.

| 저장 key | shape | dtype |
|---|---|---|
| `bev_tokens` | `[256,264]` | float16 |
| `bev_map` | `[264,16,16]` | float16 |
| `poly_features` | `[264,16,16]` | float16 |
| `seg_mask` | `[2,200,200]` | uint8 |
| `seg_probs` | `[2,200,200]` | float16 |
| `center_probs` | `[2,200,200]` | float16 |

segmentation channel 순서는 `parking`, `vehicle`이다.

## 6. 후처리

### 기본 파라미터

| 파라미터 | 값 |
|---|---:|
| score threshold | 0.18 |
| parking threshold | 0.22 |
| vehicle threshold | 0.18 |
| top-k | 48 |
| NMS bbox IoU | 0.18 |
| segmentation threshold | 0.50 |
| parking/vehicle minimum seg support | 0.0 / 0.0 |
| slot occupancy overlap | 0.06 |
| segmentation fallback threshold | 0.60 |
| fallback minimum mean probability | 0.62 |
| fallback area | 3.0~34.0 m² |
| fallback maximum candidates | 8 |
| fallback merge overlap | 0.18 |
| fallback vehicle overlap | 0.10 |
| segmentation refine threshold | 0.50 |
| refine grow ratio | 1.35 |
| refine minimum support | 0.45 |
| refine maximum area | 34.0 m² |

shape filter는 기본 활성화 상태다.

| class | area | length | width |
|---|---|---|---|
| parking | 4.0~28.0 m² | 2.4~7.2 m | 0.9~4.2 m |
| vehicle | 2.0~22.0 m² | 2.0~7.0 m | 0.8~4.0 m |

### polygon decode

각 `16x16` cell에서 다음 과정을 수행한다.

1. `sigmoid(objectness) * max(sigmoid(class logits))`로 score를 계산한다.
2. 가장 큰 class를 `parking` 또는 `vehicle`로 선택한다.
3. 8개 corner offset에 `offset_scale=5.0 m`를 곱해 cell center에 더한다.
4. score threshold 미만을 제거한다.
5. class별 bbox NMS를 적용한다.
6. 최대 `top_k=48`개를 남긴다.

### 실제 후처리 코드

```python
def postprocess_outputs(outputs, cfg, args):
    seg_logits = outputs["seg_logits"][0].detach().float().cpu()
    seg_probs = torch.sigmoid(seg_logits).numpy()
    seg_mask = (seg_probs >= float(args.seg_threshold)).astype(np.uint8)
    raw_detections = decode_predictions(
        outputs["poly_raw"][0],
        cfg,
        score_threshold=float(args.score_threshold),
        top_k=int(args.top_k),
        nms_iou=float(args.nms_iou),
    )
    detections = []
    for det in raw_detections:
        item = normalize_detection(det, seg_probs, cfg, args)
        if item is not None:
            detections.append(item)
    detections = refine_parking_polygons_with_segmentation(detections, seg_probs, cfg, args)
    seg_fallbacks = segmentation_fallback_parking(seg_probs, detections, cfg, args)
    detections.extend(seg_fallbacks)
    display_detections = list(detections)
    slots = [item for item in detections if item["class"] == "parking"]
    vehicles = [item for item in detections if item["class"] == "vehicle"]
    slots, free_slots = assign_occupancy(slots, vehicles, args.occupancy_overlap)
    return {
        "raw_detections": display_detections,
        "seg_fallback_count": int(len(seg_fallbacks)),
        "detections": detections,
        "slots": sorted(slots, key=lambda item: item["score"], reverse=True),
        "vehicles": sorted(vehicles, key=lambda item: item["score"], reverse=True),
        "free_slots": free_slots,
        "seg_mask": seg_mask,
        "seg_positive_pixels": [int(seg_mask[0].sum()), int(seg_mask[1].sum())],
    }
```

### 정규화, refine, fallback, occupancy 규칙

`normalize_detection()`은 polygon corner를 반시계 방향으로 정렬하고 면적, 장축, 단축, yaw, segmentation support를 계산한다. class threshold와 shape filter를 통과한 항목만 남긴다.

`refine_parking_polygons_with_segmentation()`은 parking segmentation connected component를 PCA 직사각형으로 바꾼다. 기존 polygon과 겹치거나 그 중심을 포함하며, 기존 polygon보다 충분히 큰 component가 있으면 polygon을 segmentation 기반 직사각형으로 확장한다.

`segmentation_fallback_parking()`은 polygon head가 놓친 parking segmentation component를 PCA 직사각형으로 복원한다. 기존 parking 또는 vehicle과 많이 겹치는 후보는 제거한다.

`assign_occupancy()`는 slot 면적 대비 vehicle 교집합 비율이 0.06 이상이거나 vehicle 중심이 slot polygon 내부에 있으면 `occupied=true`로 설정한다. 빈 슬롯은 ego 원점과 가까운 순서, 같은 거리에서는 score가 높은 순서로 정렬한다.

주의: 현재 반환값의 `raw_detections`는 이름과 달리 decode 직후의 진짜 raw 목록이 아니다. 코드에서 `display_detections = list(detections)`를 넣기 때문에 normalize, refine, fallback까지 끝난 목록이다. 진짜 decode 직후 목록을 보존하려면 별도 key를 추가해야 한다.

### detection 객체 schema

```text
class, class_id, score, objectness, class_prob
cell, cell_center_xy
center_xy, polygon_xy, bbox
area, length, width, yaw_deg
seg_support, source
occupied, occupancy_overlap, occupying_vehicle_score   # parking slot에 추가
```

`source`는 보통 `polygon`, `polygon+seg_refined`, `segmentation_fallback` 중 하나다.

## 7. 실제 출력 샘플

샘플 소스:

```text
session: C:\CARLA_DATA_CVT_RECORDINGS_20260705_124057\collected_data_4cam_L\20260706_035735
frame:   000000
checkpoint epoch: 34
checkpoint val_loss: 0.08712671469012317
```

![CVT frame 000000 output](cvt_inference_assets/frame_000000_cvt_output.png)

후처리 결과 요약:

```json
{
  "raw_detections": 6,
  "detections": 6,
  "slots": 6,
  "vehicles": 0,
  "free_slots": 6,
  "seg_fallback_count": 0,
  "seg_positive_pixels": [7887, 0]
}
```

score가 가장 높은 parking slot:

```json
{
  "class": "parking",
  "class_id": 0,
  "score": 0.9955149443,
  "objectness": 0.9955315590,
  "class_prob": 0.9999833107,
  "cell": [10, 12],
  "cell_center_xy": [-3.125, 5.625],
  "center_xy": [-3.2495117188, 6.0473632813],
  "polygon_xy": [
    [-4.4628906250, 3.5156250000],
    [-1.9140625000, 3.5839843750],
    [-2.0312500000, 8.5742187500],
    [-4.5898437500, 8.5156250000]
  ],
  "bbox": [-4.5898437500, 3.5156250000, -1.9140625000, 8.5742187500],
  "area": 12.7638340,
  "length": 4.9966106,
  "width": 2.5545046,
  "yaw_deg": -88.5455369,
  "seg_support": 0.9891902,
  "source": "polygon",
  "occupied": false,
  "occupancy_overlap": 0.0,
  "occupying_vehicle_score": 0.0
}
```

성능 참고값:

| 조건 | 시간 |
|---|---:|
| 같은 프레임 CUDA 첫 forward, 모델 load 직후 | 657.8 ms |
| 오프라인 pipeline 첫 프레임 | 319.3 ms |
| 오프라인 warm frame 1 | 55.4 ms |
| 오프라인 warm frame 2 | 48.9 ms |
| 248프레임 전체 | 34.31 s |
| 실패 프레임 | 0 |

첫 forward에는 CUDA context, kernel, allocator warm-up 비용이 포함된다. 지속 추론 비용은 이 샘플에서 약 49~55 ms 수준이지만, 정책 worker와 GPU를 공유하면 달라질 수 있다.

## 8. 정책 모델로 전달되는 CVT 정보

CVT perception 결과 중 정책 입력에 사용되는 핵심값은 다음과 같다.

```text
poly_features [264,16,16]
parking/vehicle segmentation
선택한 free-slot polygon
선택 slot을 기반으로 생성한 ego/target/segmentation condition grid
```

라이브 추론기는 평상시 manual mode에서 모델을 실행하지 않는다. `R`을 누르면 한 번 CVT scan을 수행하고 초록색 `free_slots` 중 하나를 클릭해 target을 선택한다. 선택 후 target은 연속된 ego-frame CVT 결과에서 tracker가 갱신하며, 정책 제어가 시작된다.

CVT perception 자체에는 클릭한 target 개념이 없다. CVT는 주변 parking/vehicle 전체를 검출하고, 클릭 이후 별도 target tracker와 condition-grid 생성 단계가 특정 slot을 target으로 표시한다.

## 9. CARLA ego 차량 기본 사양

### 액터와 스폰 설정

| 항목 | 값 |
|---|---|
| CARLA blueprint | `vehicle.tesla.model3` |
| map | `Town05` |
| semantic tag | 14, Vehicles |
| generation | 1 |
| base type | `car` |
| special type | `electric` |
| wheel count | 4 |
| dynamic doors | false |
| lights | true |
| sticky control | true |
| terramechanics | false |
| 기본 role name | `autopilot` |
| 기본 ROS name | `vehicle.tesla.model3` |
| 기본 color | RGB `(17,37,103)` |
| 추론기 spawn | `(x=15.41, y=-13.81, z=0.3), yaw=-90°` |
| simulation rate | synchronous 20 Hz, fixed delta 0.05 s |

추론 코드는 blueprint의 physics 값을 수정하지 않고 `bp_lib.filter("vehicle.tesla.model3")[0]`를 그대로 spawn한다.

선택 가능한 blueprint color는 `(17,37,103)`, `(75,86,173)`, `(180,42,42)`, `(0,0,0)`, `(137,0,0)`이다. 현재 코드는 color를 별도로 지정하지 않는다.

### 바운딩 박스

| 항목 | 값 |
|---|---:|
| local center x | 0.029219 m |
| local center y | 0.000005 m |
| local center z | 0.735861 m |
| half extent x | 2.395890 m |
| half extent y | 1.081725 m |
| half extent z | 0.743830 m |
| 전체 길이 x | 4.791780 m |
| 전체 폭 y | 2.163450 m |
| 전체 높이 z | 1.487660 m |

위 치수는 시각 mesh의 제조사 제원이 아니라 CARLA collision bounding box다.

### 동역학과 파워트레인

| `VehiclePhysicsControl` 필드 | 값 |
|---|---:|
| mass | 1845.0 kg |
| drag coefficient | 0.15 |
| center of mass | `(x=0.45, y=0.0, z=-0.30) m` |
| max RPM | 15000 |
| moment of inertia | 1.0 kg·m² |
| damping, full throttle | 0.15 |
| damping, zero throttle, clutch engaged | 2.0 |
| damping, zero throttle, clutch disengaged | 0.35 |
| automatic gearbox | true |
| gear switch time | 0.0 s |
| clutch strength | 10.0 kg·m²/s |
| final ratio | 9.0 |
| sweep wheel collision | false |
| reverse gear ratio | 현재 CARLA Python API 빌드에서 미노출 |

토크 곡선은 `(RPM, N·m)`이다.

| RPM | torque |
|---:|---:|
| -9.31094 | 743 |
| 9000 | 743 |
| 9500 | 660 |
| 10400 | 605 |
| 12500 | 528 |
| 15000 | 502 |

첫 RPM 값이 음수인 것은 현재 CARLA blueprint API가 그대로 반환한 값이다.

자동 변속기의 forward gear는 1개다.

| gear | ratio | down ratio | up ratio |
|---:|---:|---:|---:|
| 1 | 1.0 | 0.0 | 0.0 |

속도에 따른 steering scale 곡선은 `(speed_kmh, scale)`이다.

| speed (km/h) | steering scale |
|---:|---:|
| 0 | 1.0 |
| 20 | 0.9 |
| 60 | 0.8 |
| 120 | 0.7 |

### 휠

CARLA wheel index와 차량 로컬 좌표를 같이 적었다. 위치는 API의 world cm 좌표를 actor transform 기준 m 좌표로 변환한 값이다.

| index | 위치 | local x | local y | local z | max steer | handbrake torque |
|---:|---|---:|---:|---:|---:|---:|
| 0 | front left | 1.618225 m | -0.833416 m | 0.302955 m | 70° | 0 N·m |
| 1 | front right | 1.618235 m | 0.833412 m | 0.302955 m | 70° | 0 N·m |
| 2 | rear left | -1.386417 m | -0.833412 m | 0.302960 m | 0° | 1400 N·m |
| 3 | rear right | -1.386417 m | 0.833416 m | 0.302956 m | 0° | 1400 N·m |

모든 휠의 공통 physics 값:

| 필드 | 값 |
|---|---:|
| radius | 37 cm |
| tire friction | 3.5 |
| damping rate | 0.25 |
| max brake torque | 700 N·m |
| longitudinal stiffness | 3000 |
| lateral stiffness max load | 3.0 |
| lateral stiffness value | 20.0 |

휠 위치에서 계산되는 차량 기하값:

| 항목 | 값 |
|---|---:|
| wheelbase | 약 3.00465 m |
| front track | 약 1.66683 m |
| rear track | 약 1.66683 m |
| front max steer | 약 70° |

### 제어 입력과 소프트웨어 제한

CARLA에 최종 적용되는 `VehicleControl` 필드는 다음과 같다.

```text
throttle       [0,1]
steer          [-1,1]
brake          [0,1]
hand_brake     bool
reverse        bool
manual_gear_shift bool
gear           int
```

현재 추론기와 manual control의 소프트웨어 속도 제한:

| 방향 | 제한 |
|---|---:|
| 전진 | 12 km/h |
| 후진 | 10 km/h |

속도 제한 이상에서 throttle이 양수이면 throttle을 0으로 만들고 brake를 최소 0.25로 올린다. 이 값은 차량 물리 최고속도가 아니라 프로젝트의 저속 주차 안전 제한이다.

충돌 sensor에 이벤트가 들어오면 추론기는 `brake=1.0`, `hand_brake=true`를 적용해 emergency stop한다.

## 10. 부착 센서 사양

### 모델 입력 센서

| sensor | 수량 | 핵심 설정 |
|---|---:|---|
| `sensor.camera.rgb` | 4 | 400x300, FOV 100°, front/rear/left/right |
| `sensor.other.collision` | 1 | vehicle origin에 부착 |

RGB 카메라에서 코드가 덮어쓰는 값은 `image_size_x=400`, `image_size_y=300`, `fov=100`뿐이다. 그 외 현재 CARLA blueprint 기본값은 다음과 같다.

| 카메라 필드 | 값 |
|---|---:|
| sensor_tick | 0.0 |
| enable_postprocess_effects | true |
| gamma | 2.2 |
| exposure_mode | histogram |
| exposure_compensation | 0.0 |
| exposure_min_bright / max_bright | 10 / 12 |
| exposure_speed_up / down | 3 / 1 |
| shutter_speed | 200 |
| ISO | 100 |
| fstop / min_fstop | 1.4 / 1.2 |
| focal_distance | 1000 |
| blade_count | 5 |
| motion_blur_intensity | 0.45 |
| motion_blur_max_distortion | 0.35 |
| motion_blur_min_object_screen_size | 0.1 |
| bloom_intensity | 0.675 |
| lens_flare_intensity | 0.1 |
| lens_x_size / lens_y_size | 0.08 / 0.08 |
| lens_k / lens_kcube | -1.0 / 0.0 |
| lens_circle_falloff / multiplier | 5.0 / 0.0 |
| chromatic aberration intensity / offset | 0.0 / 0.0 |
| blur_amount / blur_radius | 1.0 / 0.0 |
| film slope / toe / shoulder | 0.88 / 0.55 / 0.26 |
| white_clip / black_clip | 0.04 / 0.0 |
| color temperature / tint | 6500 / 0 |
| calibration_constant | 16 |

### 디버그 전용 센서

top-down 창을 끄지 않은 경우 `sensor.camera.rgb`가 하나 더 생성된다.

| 항목 | 값 |
|---|---:|
| 크기 | 768x768 |
| FOV | 70° |
| 용도 | 화면 표시와 클릭 보조 |
| CVT 모델 입력 여부 | 사용하지 않음 |

## 11. 재현 시 주의사항

1. 이 문서의 CVT 수치는 반드시 위에 적은 epoch 34 `best.pt` 기준이다.
2. 모델은 `model.eval()`과 `torch.inference_mode()`로 실행된다.
3. CPU에서는 AMP가 꺼지고 CUDA에서는 BF16 autocast가 사용된다.
4. 첫 프레임 지연은 warm frame 지연과 분리해서 봐야 한다.
5. `seg_mask`의 channel 0은 parking, channel 1은 vehicle이다.
6. 모든 polygon 좌표는 world 좌표가 아니라 그 프레임의 ego 좌표다.
7. 선택 target은 CVT 원시 출력에 내장되는 값이 아니라 CVT free slot 선택 후 별도 condition으로 생성된다.
8. 차량 physics 수치는 현재 CARLA 서버 빌드에서 동일 blueprint를 임시 spawn하고 한 tick 뒤 읽은 기본값이다. 추론 코드는 이 값을 덮어쓰지 않는다.
