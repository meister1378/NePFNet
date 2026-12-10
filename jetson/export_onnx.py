"""Export NePFNet-RT to ONNX for TensorRT (fixed 640x512 input, output clamped to [0, 1]).

    python export_onnx.py --model rt-m --out nepfnet_rt_m.onnx
    # on the Jetson:
    /usr/src/tensorrt/bin/trtexec --onnx=nepfnet_rt_m.onnx --fp16 --saveEngine=nepfnet_rt_m.engine
"""
import argparse
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'model'))
sys.path.insert(0, os.path.join(HERE, '..', 'infer'))
from ckpt_crypto import load_checkpoint  # noqa: E402
from model_rt import NePFNetRT, VARIANTS  # noqa: E402


class Clamped(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        return self.m(x).clamp(0, 1)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--model', default='rt-m', choices=['rt-m', 'rt-s'])
    p.add_argument('--ckpt', default=None, help='default: ../checkpoints/nepfnet_rt_{m,s}.pth.enc')
    p.add_argument('--out', default=None)
    p.add_argument('--height', type=int, default=512)
    p.add_argument('--width', type=int, default=640)
    a = p.parse_args()
    tag = a.model.replace('-', '_')
    ckpt = a.ckpt or os.path.join(HERE, '..', 'checkpoints', f'nepfnet_{tag}.pth.enc')
    net = NePFNetRT(**VARIANTS[a.model[-1].upper()]).eval()
    net.load_state_dict(load_checkpoint(ckpt))
    out = a.out or f'nepfnet_{tag}.onnx'
    torch.onnx.export(Clamped(net).eval(), torch.rand(1, 1, a.height, a.width), out, input_names=['input'],
                      output_names=['output'], opset_version=17, dynamo=False)
    print('wrote', out)
