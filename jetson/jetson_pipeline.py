"""Real-time NePFNet-RT pipeline on Jetson (TensorRT, Python only: tensorrt + numpy + OpenCV, CUDA via ctypes).

    raw16 --[CPU thread] 1-99 % stretch--> pinned buffer --[GPU] H2D + TensorRT + D2H-->
          --[CPU thread] lens undistortion + uint8--> output

The three stages run concurrently on a ring of pinned buffers, so throughput is set by the slowest stage (the GPU).
Percentiles are exact order statistics from a 16-bit histogram (faster than np.percentile on ARM).

    python jetson_pipeline.py nepfnet_rt_m.engine frames_raw16.npy --camchain camchain.yaml --out restored.mp4

frames_raw16.npy: (N, H, W) uint16. Without --out it only reports the frame rate.
"""
import argparse
import ctypes
import os
import queue
import sys
import threading
import time

import cv2
import numpy as np
import tensorrt as trt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'infer'))

_rt = ctypes.CDLL('libcudart.so')


def _ck(e):
    if e != 0:
        raise RuntimeError(f'CUDA error {e}')


def _pinned(shape, dtype):
    n = int(np.prod(shape)) * np.dtype(dtype).itemsize
    p = ctypes.c_void_p()
    _ck(_rt.cudaHostAlloc(ctypes.byref(p), ctypes.c_size_t(n), 0))
    return np.ctypeslib.as_array((ctypes.c_uint8 * n).from_address(p.value)).view(dtype).reshape(shape)


class JetsonRestorer:
    def __init__(self, engine_path, camchain=None, cam_name='cam1', n_buffers=3):
        self.engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(open(engine_path, 'rb').read())
        self.ctx = self.engine.create_execution_context()
        self.shape = tuple(self.engine.get_tensor_shape('input'))  # (1, 1, H, W)
        H, W = self.shape[-2:]
        self.stream = ctypes.c_void_p()
        _ck(_rt.cudaStreamCreate(ctypes.byref(self.stream)))
        self.hin = [_pinned(self.shape, np.float32) for _ in range(n_buffers)]
        self.hout = [_pinned(self.shape, np.float32) for _ in range(n_buffers)]
        nbytes = self.hin[0].nbytes
        self.din, self.dout = ctypes.c_void_p(), ctypes.c_void_p()
        _ck(_rt.cudaMalloc(ctypes.byref(self.din), ctypes.c_size_t(nbytes)))
        _ck(_rt.cudaMalloc(ctypes.byref(self.dout), ctypes.c_size_t(nbytes)))
        self.ctx.set_tensor_address('input', self.din.value)
        self.ctx.set_tensor_address('output', self.dout.value)
        self.maps = None
        if camchain:
            from data_io import build_undistort_remap, cam_distortion, cam_intrinsics_matrix, load_camchain
            cc = load_camchain(camchain)
            m1, m2 = build_undistort_remap(cam_intrinsics_matrix(cc, cam_name), cam_distortion(cc, cam_name), W, H)
            self.maps = cv2.convertMaps(m1, m2, cv2.CV_16SC2)  # fixed-point maps: same geometry, faster remap

    @staticmethod
    def stretch(raw16, dst):
        """1-99 % percentile stretch into dst (float32 [0, 1]) -- infer.py's normalisation."""
        c = np.cumsum(np.bincount(raw16.ravel(), minlength=65536))
        n = c[-1]
        lo = np.searchsorted(c, 0.01 * (n - 1) + 1)
        hi = max(np.searchsorted(c, 0.99 * (n - 1) + 1), lo + 1)
        np.multiply(np.subtract(raw16, np.float32(lo), dtype=np.float32), np.float32(1.0 / (hi - lo)), out=dst)
        np.clip(dst, 0, 1, out=dst)

    def gpu(self, k):
        hi, ho = self.hin[k], self.hout[k]
        _ck(_rt.cudaMemcpyAsync(self.din, hi.ctypes.data_as(ctypes.c_void_p), ctypes.c_size_t(hi.nbytes), 1, self.stream))
        self.ctx.execute_async_v3(self.stream.value)
        _ck(_rt.cudaMemcpyAsync(ho.ctypes.data_as(ctypes.c_void_p), self.dout, ctypes.c_size_t(ho.nbytes), 2, self.stream))
        _ck(_rt.cudaStreamSynchronize(self.stream))

    def post(self, k):
        y = self.hout[k][0, 0]
        if self.maps is not None:
            y = cv2.remap(y, self.maps[0], self.maps[1], cv2.INTER_LINEAR)
        return cv2.convertScaleAbs(y, alpha=255.0)

    def restore(self, raw16):
        """One frame, sequential (simple API)."""
        self.stretch(raw16, self.hin[0][0, 0]); self.gpu(0)
        return self.post(0)

    def run(self, frames, sink=None):
        """Pipelined: frames = iterable of uint16 (H, W); sink(uint8 frame) is called in order. Returns FPS."""
        nb = len(self.hin)
        q_in, q_out, free = queue.Queue(nb), queue.Queue(nb), queue.Queue()
        for k in range(nb):
            free.put(k)
        count = [0]

        def producer():
            for f in frames:
                k = free.get(); self.stretch(f, self.hin[k][0, 0]); q_in.put(k)
            q_in.put(None)

        def consumer():
            while (k := q_out.get()) is not None:
                o = self.post(k); free.put(k); count[0] += 1
                if sink:
                    sink(o)

        th = [threading.Thread(target=producer), threading.Thread(target=consumer)]
        t0 = time.perf_counter()
        for t in th:
            t.start()
        while (k := q_in.get()) is not None:
            self.gpu(k); q_out.put(k)
        q_out.put(None)
        for t in th:
            t.join()
        return count[0] / (time.perf_counter() - t0)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('engine')
    p.add_argument('frames', help='(N, H, W) uint16 .npy')
    p.add_argument('--camchain', default=None)
    p.add_argument('--out', default=None, help='optional .mp4 (or folder for PNGs)')
    p.add_argument('--repeat', type=int, default=1, help='loop the frames (benchmark)')
    a = p.parse_args()
    frames = np.load(a.frames, mmap_mode='r')
    r = JetsonRestorer(a.engine, a.camchain)
    for f in frames[:5]:
        r.restore(np.asarray(f))  # warm-up
    sink, writer = None, None
    if a.out and a.out.endswith('.mp4'):
        writer = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*'mp4v'), 30, frames.shape[1:][::-1], False)
        sink = writer.write
    elif a.out:
        os.makedirs(a.out, exist_ok=True)
        idx = [0]

        def sink(o):
            cv2.imwrite(os.path.join(a.out, f'{idx[0]:06d}.png'), o); idx[0] += 1
    fps = r.run((np.asarray(frames[i % len(frames)]) for i in range(len(frames) * a.repeat)), sink)
    if writer:
        writer.release()
    print(f'{len(frames) * a.repeat} frames, {fps:.1f} FPS (pipelined)')
