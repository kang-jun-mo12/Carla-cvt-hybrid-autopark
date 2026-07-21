# CVT model checkpoints

The live inference UI supports five model slots. Place each external weight at the exact path below.

| Slot | Label | Relative checkpoint path | Expected bytes |
|---:|---|---|---:|
| 1 | `v2l-base` | `caa_grid_cvt_parking_v2l_pretrained_ubuntu/best.pt` | 702880125 |
| 2 | `v2l-resnet-stage2` | `caa_grid_cvt_parking_v2l_resnet_decoder_ubuntu/best.pt` | 755665945 |
| 3 | `v2l-resnet-stage3` | `caa_grid_cvt_parking_v2l_resnet_polygiou_fixed_ubuntu/best.pt` | 755665945 |
| 4 | `v2l-newdata-stage3` | `caa_grid_cvt_parking_v2l_resnet_polygiou_newdata_ext4_ubuntu/best.pt` | 755890713 |
| 5 | `v2l-fullweather-stage3` | `caa_grid_cvt_parking_v2l_resnet_polygiou_combined_full_stage3_20260719/best.pt` | 758035353 |

Model 5 is the recommended release model:

```text
sha256    B05B83B66CBB268011A4E704FA2FA9E79BFA85D41A47FCCB14C87F06DCBEC33A
epoch     22
val_loss  0.04349132139339215
backbone  efficientnet_v2_l
```

Model 4 reference:

```text
sha256    492C6507BD1A31B5DA2CC5571A876CED0B6B72449FB97D30994FE741F53B1945
epoch     34
val_loss  0.08712671469012317
backbone  efficientnet_v2_l
```

The checked-in `config.json` files document each slot. The configuration embedded in a checkpoint remains authoritative when the worker loads that checkpoint.

All weight formats (`*.pt`, `*.pth`, `*.ckpt`, `*.onnx`) are intentionally excluded from Git because they exceed GitHub's regular per-file limit. Publish weights through Git LFS or GitHub Release assets only when redistribution rights and repository quota allow it.

Verify a local Model 5 copy with PowerShell:

```powershell
Get-FileHash -Algorithm SHA256 `
  .\checkpoints\caa_grid_cvt_parking_v2l_resnet_polygiou_combined_full_stage3_20260719\best.pt
```
