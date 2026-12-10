# NePFNet

**NeRF-supervised Prompt Fusion Network**: single-frame restoration of 16-bit raw thermal frames, trained on real
raw frames paired with NeRF-rendered pseudo-ground-truth. Sensor noise and blur are removed in one forward pass.

| Model | Network | Params | Speed |
|---|---|---|---|
| **NePFNet** | Restormer + FiLM prompt conditioning (same network as [UPFN](https://github.com/meister1378/UPFN)) | 4.26M | 66.9 FPS (RTX 4090, fp16 + `torch.compile`) |
| **NePFNet-RT-M** | conv-only UNet, distilled from NePFNet | 15.6M | 37 FPS (Jetson Orin Nano 15 W, full pipeline) |
| **NePFNet-RT-S** | same, smaller | 6.9M | 74 FPS (Jetson Orin Nano 15 W, full pipeline) |

All three output 640×512 at full resolution with the same quality on real data (see [Results](#results)).

## Architecture

### NePFNet

<div align="center">
  <img src="img/architecture.png" width="90%"/>
</div>

### NePFNet-RT

<div align="center">
  <img src="img/architecture_rt.png" width="90%"/>
</div>

NePFNet runs at only 2.1 FPS on a Jetson Orin Nano: its Restormer blocks become 838 TensorRT layers (about half of
the time is layout transposes around LayerNorm) and FP16 overflows in LayerNorm. NePFNet-RT is built for TensorRT:

- 3×3 conv residual blocks with ReLU, no attention / LayerNorm: 111-114 TensorRT layers, plain FP16
- 2×2 pixel-unshuffle in / pixel-shuffle out: every pixel is kept, the network works on a 320×256×4 grid
- global-pool channel gate at the two lowest levels for frame-wide shading
- no prompt input (NePFNet uses one fixed prompt at inference)

## Training

1. **NePFNet**: UPFN (HM-TIR synthetic degradation) fine-tuned on real pairs: raw16 frames of the TRNeRF
   `medium_indoor` / `slow_indoor` sequences with the TRNeRF render of the same pose as pseudo-ground-truth
   (aligned per frame to 0.4-0.9 px, shift-tolerant loss, NeRF-artifact down-weighting, full 640×512 frames,
   HM-TIR synthetic pairs mixed in), then a detail stage with VGG perceptual + PatchGAN loss.
2. **NePFNet-RT**: the same real-pair recipe from scratch, plus distillation from NePFNet (pixel + VGG), 40k steps.

## Setup

```bash
pip install -r requirements.txt
export CKPT_KEY=<key>     # checkpoints are encrypted; key available from the author
```

## Inference

```bash
cd infer
python infer.py raw_frame.png restored.png                   # NePFNet
python infer.py raw_frame.png restored.png --model rt-m      # NePFNet-RT-M (or rt-s)

# optional lens undistortion and 2-point NUC
python infer.py raw_frame.png restored.png --camchain camchain.yaml --nuc-h5 two_point_nuc.h5
```

```python
from infer import RealtimeRestorer

restorer = RealtimeRestorer(model='nepfnet')     # 'nepfnet' | 'rt-m' | 'rt-s'
restored01 = restorer.restore_frame(raw16)       # uint16 -> float32 [0, 1]
```

### Jetson (TensorRT)

```bash
cd jetson
python export_onnx.py --model rt-m                # -> nepfnet_rt_m.onnx
# on the Jetson
/usr/src/tensorrt/bin/trtexec --onnx=nepfnet_rt_m.onnx --fp16 --saveEngine=nepfnet_rt_m.engine
python3 jetson_pipeline.py nepfnet_rt_m.engine frames_raw16.npy --camchain camchain.yaml --out restored.mp4
```

`jetson_pipeline.py` runs the 1-99 % stretch, TensorRT inference and lens undistortion in parallel threads.

## Results

Held-out tail of TRNeRF `medium_indoor` (never trained on; 55 frames evaluated against the aligned pseudo-GT).

<div align="center">
  <img src="img/result_comparison.png" width="90%"/>
</div>

<div align="center">
  <img src="img/result_zoom.png" width="90%"/>
</div>

| | UPFN | NePFNet | NePFNet-RT-M | NePFNet-RT-S |
|---|---|---|---|---|
| PSNR (dB) ↑ | 19.49 | 25.56 | **25.79** | 25.55 |
| LPIPS ↓ | 0.311 | **0.198** | 0.199 | 0.199 |
| Jetson Orin Nano (15 W) | – | 2.1 FPS | 37 FPS | **74 FPS** |

Jetson: 640×512, TensorRT 10.3 FP16, stretch + inference + undistortion (NePFNet: inference only). RT outputs match
PyTorch FP32 within 2 grey levels.

## Spatial resolution (MTF)

ISO 12233 slanted-edge MTF on 56 edges of the HM-TIR validation split (no model trained on it). Each image is
degraded (thermal noise model + blur), restored, and measured at the same edges; values are MTF50 relative to the
clean image (median, > 1 = sharper than the original).

<div align="center">
  <img src="img/mtf_nepfnet_rt.png" width="50%"/>
</div>

| Degradation | Input | UPFN | NePFNet | RT-M | RT-S |
|---|---|---|---|---|---|
| Noise | 0.76 | 1.28 | 1.16 | 1.34 | 1.23 |
| Gaussian blur σ3 | 0.44 | 1.16 | 0.99 | 1.02 | 0.96 |
| Gaussian blur σ6 | 0.30 | 0.76 | 0.73 | 0.67 | 0.65 |
| Motion blur 21 px | 0.36 | 0.92 | 0.84 | 0.84 | 0.75 |
| Motion blur 41 px | 0.26 | 0.43 | 0.49 | 0.40 | 0.38 |

## License

Code: all rights reserved. `model/model.py` is third-party code under the MIT License (`THIRD_PARTY_NOTICES.md`).

Weights: trained on TRNeRF data (CC BY-NC-SA 4.0); non-commercial use only.

## Data

- [TRNeRF](https://umautobots.github.io/trnerf) (CC BY-NC-SA 4.0)
- [HM-TIR](https://drive.google.com/file/d/17kq2NQ-8bFeESlanffcOSlFLwGb0Y8Rq/view) (license not stated)
