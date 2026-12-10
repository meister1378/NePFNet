# NePFNet

**NeRF-supervised Prompt Fusion Network**: single-frame restoration of 16-bit raw thermal frames, trained
on real raw / NeRF-rendered pseudo-ground-truth pairs. Sensor noise and blur are
removed in one forward pass.

- 4.26M parameters
- 66.9 FPS (fp16 + `torch.compile`, 24 GB GPU)
- Restormer encoder-decoder with FiLM prompt conditioning (same network as
  [UPFN](https://github.com/meister1378/UPFN); only the training differs)
- **NePFNet-RT** (`rt-m`, `rt-s`): conv-only students distilled from NePFNet for Jetson. Full pipeline on
  Jetson Orin Nano (15 W, 640×512): **37 FPS** (RT-M) / **74 FPS** (RT-S), same quality as NePFNet

## Architecture

<div align="center">
  <img src="img/architecture.png" width="90%"/>
</div>

## Training

1. Synthetic pre-training on HM-TIR clean images with synthetic degradation (UPFN).
2. Fine-tuning on real pairs: raw16 frames from the TRNeRF `medium_indoor` / `slow_indoor` sequences and the
   TRNeRF render of the same pose as pseudo-ground-truth.
   - Pseudo-GT aligned to the raw frame per frame (global warp + local sub-pixel refinement, residual 0.4-0.9 px).
   - Shift-tolerant loss (±3 px per 16 px block) and down-weighting of NeRF artifacts.
   - Full 640×512 frames; HM-TIR synthetic pairs mixed in to keep the synthetic performance.
3. Detail stage: VGG perceptual + PatchGAN loss, EMA weights.

## Structure

```
.
├── model/
│   ├── model.py               Restormer + FiLM prompt conditioning (NePFNet)
│   └── model_rt.py            conv-only UNet (NePFNet-RT)
├── infer/
│   ├── infer.py               inference class / CLI
│   ├── data_io.py             raw16 normalization, lens undistortion
│   └── ckpt_crypto.py         encrypted checkpoint loader
├── prompts/                   prompt embeddings (type7.npy, multi2.npy)
├── jetson/
│   ├── export_onnx.py         NePFNet-RT -> ONNX
│   └── jetson_pipeline.py     TensorRT pipeline (stretch / inference / undistortion in parallel)
├── checkpoints/               nepfnet.pth.enc, nepfnet_rt_m.pth.enc, nepfnet_rt_s.pth.enc
├── Dockerfile
└── requirements.txt
```

## Setup

```bash
pip install -r requirements.txt
```

## Checkpoints

The checkpoint is encrypted. Set the key (available from the author) before running:

```bash
export CKPT_KEY=<key>
```

## Inference

```bash
cd infer
python infer.py raw_frame.png restored.png
python infer.py raw_frame.png restored.png --model rt-m     # or rt-s

# optional lens undistortion and 2-point NUC
python infer.py raw_frame.png restored.png --camchain camchain.yaml --nuc-h5 two_point_nuc.h5
```

```python
from infer import RealtimeRestorer

restorer = RealtimeRestorer(model='nepfnet')                # or 'rt-m', 'rt-s'
restored01 = restorer.restore_frame(raw16)   # uint16 -> float32 [0, 1]
```

Pipeline: raw16 -> (2-point NUC) -> NePFNet -> (lens undistortion).

## NePFNet-RT (Jetson)

NePFNet runs at 2.1 FPS on a Jetson Orin Nano (TensorRT FP16, 482 ms/frame): its Restormer blocks become ~840
TensorRT layers, half of the time goes to layout transposes / copies around LayerNorm, and FP16 overflows in
LayerNorm and the attention normalisation. NePFNet-RT replaces the network for real-time use on Jetson.

| | NePFNet | NePFNet-RT |
|---|---|---|
| Network | Restormer (MDTA attention + GDFN, LayerNorm), 4 levels | UNet of 3×3 conv residual blocks (ReLU), 4 levels |
| Resolution handling | all levels from the full 640×512 grid | 2×2 pixel-unshuffle in / pixel-shuffle out: every pixel is kept, the network works on a 320×256×4 grid |
| Global context | channel attention | global-pool channel gate in the low-resolution blocks |
| Prompt conditioning | FiLM from type / scene prompts | none (NePFNet uses one fixed prompt at inference) |
| Global residual | + input | + input (exact, full resolution) |
| TensorRT layers / FP16 | 838, FP16 overflow (needs FP32 islands) | 111-114, plain FP16 |
| Training | synthetic -> TRNeRF real pairs -> detail GAN | NePFNet's real-pair recipe (shift-tolerant pseudo-GT loss, HM-TIR synthetic, VGG, PatchGAN, EMA) **+ distillation from NePFNet** (pixel + VGG), 40k steps from scratch |

```bash
cd jetson
python export_onnx.py --model rt-m                                         # -> nepfnet_rt_m.onnx
# on the Jetson
/usr/src/tensorrt/bin/trtexec --onnx=nepfnet_rt_m.onnx --fp16 --saveEngine=nepfnet_rt_m.engine
python3 jetson_pipeline.py nepfnet_rt_m.engine frames_raw16.npy --camchain camchain.yaml --out restored.mp4
```

Jetson Orin Nano 8 GB, 15 W, TensorRT 10.3 FP16, 640×512. Full pipeline = 1-99 % stretch (CPU) + inference
(GPU) + lens undistortion (CPU) in parallel threads.

| | Params | TensorRT inference | Full pipeline | TensorRT vs PyTorch FP32 |
|---|---|---|---|---|
| NePFNet | 4.26M | 482 ms (2.1 FPS) | – | 24.7 dB (FP16 overflow) |
| NePFNet-RT-M | 15.6M | 27.3 ms | **37 FPS** | 77.0 dB |
| NePFNet-RT-S | 6.9M | 13.8 ms | **74 FPS** | 77.9 dB |

## Results

Held-out tail of TRNeRF `medium_indoor` (543 frames not used in training; every 10th frame, 55 in total, evaluated against the aligned pseudo-GT).

<div align="center">
  <img src="img/result_comparison.png" width="90%"/>
</div>

<div align="center">
  <img src="img/result_zoom.png" width="90%"/>
</div>

<div align="center">
  <img src="img/result_rt_comparison.png" width="90%"/>
</div>

<div align="center">
  <img src="img/result_rt_zoom.png" width="90%"/>
</div>

| | UPFN | NePFNet | NePFNet-RT-M | NePFNet-RT-S |
|---|---|---|---|---|
| PSNR vs pseudo-GT (dB) ↑ | 19.49 | 25.56 | **25.79** | 25.55 |
| LPIPS vs pseudo-GT ↓ | 0.311 | **0.198** | 0.199 | 0.199 |
| PSNR vs NePFNet output (dB) | – | – | 34.0 | 33.8 |
| HM-TIR synthetic PSNR (dB) | 32.32 | 32.11 | 31.90 | 31.27 |
| Params | 4.26M | 4.26M | 15.6M | 6.9M |
| Jetson Orin Nano, full pipeline | – | 2.1 FPS (model only) | 37 FPS | 74 FPS |

## Spatial resolution (MTF)

ISO 12233 slanted edges: 56 edges in 40 images of the HM-TIR validation split
(300 images no model was trained on). Each clean image is degraded once per condition (fixed seed, same input for
every model; every condition includes the thermal noise model), restored, and measured at the same edges.
Median over edges; MTF50 / GT > 1 means the output edge is steeper than the original (sharpening).

<div align="center">
  <img src="img/mtf_nepfnet_rt.png" width="55%"/>
</div>

MTF50 / ground truth (ground truth MTF50 = 0.112 cy/px, 10-90 % edge width 7.9 px):

| Degradation | Input | UPFN | NePFNet | NePFNet-RT-M | NePFNet-RT-S |
|---|---|---|---|---|---|
| Noise | 0.76 | 1.28 | 1.16 | 1.34 | 1.23 |
| Gaussian blur σ3 + noise | 0.44 | 1.16 | 0.99 | 1.02 | 0.96 |
| Gaussian blur σ6 + noise | 0.30 | 0.76 | 0.73 | 0.67 | 0.65 |
| Motion blur 21 px + noise | 0.36 | 0.92 | 0.84 | 0.84 | 0.75 |
| Motion blur 41 px + noise | 0.26 | 0.43 | 0.49 | 0.40 | 0.38 |

10-90 % edge width (px):

| Degradation | Input | UPFN | NePFNet | NePFNet-RT-M | NePFNet-RT-S |
|---|---|---|---|---|---|
| Noise | 8.6 | 7.4 | 7.1 | 7.1 | 8.0 |
| Gaussian blur σ3 + noise | 12.1 | 6.8 | 7.5 | 7.2 | 7.7 |
| Gaussian blur σ6 + noise | 16.3 | 8.7 | 8.0 | 8.9 | 8.8 |
| Motion blur 21 px + noise | 13.8 | 9.4 | 9.2 | 9.8 | 9.4 |
| Motion blur 41 px + noise | 18.8 | 13.6 | 12.1 | 13.9 | 16.0 |

On synthetic degradations UPFN (trained only on them) keeps slightly more edge resolution; NePFNet and
NePFNet-RT-M are at the same level up to σ3 blur and 21 px motion; RT-S loses ~10 % on strong blur.

## License

Code: all rights reserved. `model/model.py` is third-party code under the MIT License (`THIRD_PARTY_NOTICES.md`).

Weights: trained on TRNeRF data (CC BY-NC-SA 4.0); non-commercial use only.

## Data

- [TRNeRF](https://umautobots.github.io/trnerf) (CC BY-NC-SA 4.0)
- [HM-TIR](https://drive.google.com/file/d/17kq2NQ-8bFeESlanffcOSlFLwGb0Y8Rq/view) (license not stated)
