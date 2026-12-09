# NePFNet

**NeRF-supervised Prompt Fusion Network**: single-frame restoration of 16-bit raw thermal frames, trained
on real raw / NeRF-rendered pseudo-ground-truth pairs. Sensor noise and blur are
removed in one forward pass.

- 4.26M parameters
- 66.9 FPS (fp16 + `torch.compile`, 24 GB GPU)
- Restormer encoder-decoder with FiLM prompt conditioning (same network as
  [UPFN](https://github.com/meister1378/UPFN); only the training differs)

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
├── model/model.py             Restormer + FiLM prompt conditioning
├── infer/
│   ├── infer.py               inference class / CLI
│   ├── data_io.py             raw16 normalization, lens undistortion
│   └── ckpt_crypto.py         encrypted checkpoint loader
├── prompts/                   prompt embeddings (type7.npy, multi2.npy)
├── checkpoints/nepfnet.pth.enc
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

# optional lens undistortion and 2-point NUC
python infer.py raw_frame.png restored.png --camchain camchain.yaml --nuc-h5 two_point_nuc.h5
```

```python
from infer import RealtimeRestorer

restorer = RealtimeRestorer('../checkpoints/nepfnet.pth.enc')
restored01 = restorer.restore_frame(raw16)   # uint16 -> float32 [0, 1]
```

Pipeline: raw16 -> (2-point NUC) -> NePFNet -> (lens undistortion).

## Results

Held-out tail of TRNeRF `medium_indoor` (543 frames not used in training; every 10th frame, 55 in total, evaluated against the aligned pseudo-GT).

<div align="center">
  <img src="img/result_comparison.png" width="90%"/>
</div>

<div align="center">
  <img src="img/result_zoom.png" width="90%"/>
</div>

| | UPFN | NePFNet |
|---|---|---|
| PSNR vs pseudo-GT (dB) ↑ | 19.49 | **25.56** |
| LPIPS vs pseudo-GT ↓ | 0.311 | **0.198** |
| HM-TIR synthetic PSNR (dB) | 32.32 | 32.11 |
| Params | 4.26M | 4.26M |
| Speed (fp16 + `torch.compile`) | 66.9 FPS | 66.9 FPS |

## License

Code: all rights reserved. `model/model.py` is third-party code under the MIT License (`THIRD_PARTY_NOTICES.md`).

Weights: trained on TRNeRF data (CC BY-NC-SA 4.0); non-commercial use only.

## Data

- [TRNeRF](https://umautobots.github.io/trnerf) (CC BY-NC-SA 4.0)
- [HM-TIR](https://drive.google.com/file/d/17kq2NQ-8bFeESlanffcOSlFLwGb0Y8Rq/view) (license not stated)
