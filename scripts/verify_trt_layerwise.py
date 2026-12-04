#!/usr/bin/env python3
"""Layer-wise numeric diagnostic: torch (yuefanhao lightglue impl) vs TRT engine.

Feeds identical REAL SuperPoint features to both and reports per-layer
abs/rel divergence with value magnitudes. Run from the repo that contains
convert2onnx/ (cwd must allow ../weights/superpoint_lightglue.pth to resolve).
"""
import sys

import cv2
import numpy as np
import torch
import tensorrt as trt

sys.path.insert(0, "/home/legion/ws/SP_SLAM3/scripts")
sys.path.insert(0, "/home/legion/ws/SuperPoint-LightGlue-TensorRT/convert2onnx")
from export_superpoint_onnx import SuperPointFull  # noqa: E402
import lightglue as lg_mod  # noqa: E402

dev = "cuda:0"
logger = trt.Logger(trt.Logger.WARNING)

sp = SuperPointFull(torch.jit.load("/home/legion/ws/SP_SLAM3/superpoint.pt",
                                   map_location="cpu").state_dict()).to(dev)
img_dir = "/home/legion/Public/EuRoC/MH_01_easy/mav0/cam0/data"
files = sorted(__import__("os").listdir(img_dir))[:2]
feats = []
for f in files:
    im = cv2.imread(f"{img_dir}/{f}", cv2.IMREAD_GRAYSCALE)
    x = torch.from_numpy(im.astype(np.float32)[None, None] / 255.0).to(dev)
    with torch.no_grad():
        prob, dmap = sp(x)
    k = (prob[0] > 0.155).nonzero()
    d = dmap[0][:, k[:, 0] // 8, k[:, 1] // 8].T
    feats.append((k.float()[:512], torch.nn.functional.normalize(d[:512], dim=1)))
k0, d0 = feats[0]
k1, d1 = feats[1]


def norm_img(k):
    return (k[:, [1, 0]] - torch.tensor([376., 240.], device=k.device)) / 376.


def bbox_renorm(k):
    size = 1 + k.max(-2).values - k.min(-2).values
    return (k - (size / 2)) / (size.max(-1).values / 2)[:, None, None]


nk0, nk1 = norm_img(k0)[None], norm_img(k1)[None]
bk0, bk1 = bbox_renorm(nk0), bbox_renorm(nk1)


class T(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.m = lg_mod.LightGlue()
        self.m.train(False)

    def forward(self, a, b, c, d):
        m = self.m
        outs = []
        x0 = m.input_proj(c)
        x1 = m.input_proj(d)
        outs += [x0, x1]
        e0 = m.posenc(a)
        e1 = m.posenc(b)
        outs += [e0, e1]
        d0_, d1_ = x0, x1
        for i in range(9):
            d0_ = m.transformers[i].self_attn(d0_, e0)
            outs.append(d0_)
            d1_ = m.transformers[i].self_attn(d1_, e1)
            outs.append(d1_)
            d0_, d1_ = m.transformers[i].cross_attn(d0_, d1_)
            outs += [d0_, d1_]
        outs.append(m.log_assignment[8](d0_, d1_))
        return tuple(outs)


model = T()
with torch.no_grad():
    ref = [r.cpu() for r in model(bk0.cpu(), bk1.cpu(), d0[None].cpu(), d1[None].cpu())]

names = ["d0_proj", "d1_proj", "enc0", "enc1"]
for i in range(9):
    names += [f"d0_self{i}", f"d1_self{i}", f"d0_layer{i}", f"d1_layer{i}"]
names += ["scores"]

with open("/tmp/sp_onnx/lg_diag.engine", "rb") as f:
    engine = trt.Runtime(logger).deserialize_cuda_engine(f.read())
ctx = engine.create_execution_context()
ins = {"keypoints_0": bk0, "keypoints_1": bk1,
       "descriptors_0": d0[None], "descriptors_1": d1[None]}
for n, t in ins.items():
    ctx.set_input_shape(n, tuple(t.shape))
    ctx.set_tensor_address(n, t.data_ptr())
outs = {}
for n in names:
    outs[n] = torch.empty(tuple(ctx.get_tensor_shape(n)), dtype=torch.float32, device=dev)
    ctx.set_tensor_address(n, outs[n].data_ptr())
assert ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
torch.cuda.synchronize()

for i, n in enumerate(names):
    r = ref[i]
    t = outs[n].cpu()
    ad = (r - t).abs().max().item()
    rel = ad / max(1e-9, r.abs().max().item())
    print(f"{n:12s} abs={ad:.5f} rel={rel:.2e} | ref absmax={r.abs().max().item():.3f}")
