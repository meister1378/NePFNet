"""NePFNet-RT: conv-only real-time student for Jetson (distilled from NePFNet).

Designed for TensorRT on Orin Nano: only 3x3 / 1x1 convolutions, ReLU, additions, pixel-(un)shuffle and one
global-pool channel gate per bottleneck block, so the engine has a few dozen fused layers (Restormer: ~840) and no
LayerNorm / attention reductions (no FP16 overflow, no layout transposes).

  raw01 (1 x H x W) --pixel_unshuffle(2)--> 4 x H/2 x W/2 --UNet (3 downsamplings)--> 4 x H/2 x W/2
        --pixel_shuffle(2)--> + raw01  (global residual, exact)

The prompt conditioning of NePFNet is fixed at inference (one prompt), so the student has no prompt input; it is
called like Restormer_PPFN ([x, tp, mp]) so the training code is shared, and tp / mp are ignored.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    def __init__(self, c, gate=False):
        super().__init__()
        self.c1 = nn.Conv2d(c, c, 3, 1, 1)
        self.c2 = nn.Conv2d(c, c, 3, 1, 1)
        # global channel gate: whole-frame statistics (shading / vignetting) for the low-resolution blocks
        self.gate = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(c, c, 1), nn.Sigmoid()) if gate else None

    def forward(self, x):
        y = self.c2(F.relu(self.c1(x)))
        if self.gate is not None:
            y = y * self.gate(y)
        return x + y


class NePFNetRT(nn.Module):
    def __init__(self, widths=(32, 64, 128, 256), blocks=(2, 2, 2, 4), r=2):
        super().__init__()
        self.r = r
        w = widths
        self.head = nn.Conv2d(r * r, w[0], 3, 1, 1)
        self.enc = nn.ModuleList([nn.Sequential(*[ResBlock(w[i], gate=i >= 2) for _ in range(blocks[i])])
                                  for i in range(3)])
        self.down = nn.ModuleList([nn.Conv2d(w[i], w[i + 1], 2, 2) for i in range(3)])
        self.mid = nn.Sequential(*[ResBlock(w[3], gate=True) for _ in range(blocks[3])])
        self.up = nn.ModuleList([nn.Sequential(nn.Conv2d(w[i + 1], w[i] * 4, 1), nn.PixelShuffle(2)) for i in range(3)])
        self.dec = nn.ModuleList([nn.Sequential(*[ResBlock(w[i], gate=i >= 2) for _ in range(blocks[i])])
                                  for i in range(3)])
        self.tail = nn.Conv2d(w[0], r * r, 3, 1, 1)
        nn.init.zeros_(self.tail.weight); nn.init.zeros_(self.tail.bias)  # starts as identity (global residual)

    def forward(self, inp):
        x = inp[0] if isinstance(inp, (list, tuple)) else inp
        h = self.head(F.pixel_unshuffle(x, self.r))
        skips = []
        for i in range(3):
            h = self.enc[i](h); skips.append(h); h = self.down[i](h)
        h = self.mid(h)
        for i in (2, 1, 0):
            h = self.dec[i](self.up[i](h) + skips[i])
        return F.pixel_shuffle(self.tail(h), self.r) + x


VARIANTS = {
    'S': dict(widths=(32, 64, 128, 256), blocks=(1, 2, 2, 4)),
    'M': dict(widths=(48, 96, 192, 384), blocks=(2, 2, 2, 4)),
}
