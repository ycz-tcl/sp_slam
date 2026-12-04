#!/usr/bin/env python3
"""
Export the SP-SLAM3 SuperPoint (backbone + C++ head) to ONNX for TensorRT.

The C++ inference path (src/SuperPoint.cc SuperPoint::forward + SPdetect) is:
    conv backbone (weights live in superpoint.pt)
    -> desc: L2-normalize dense map along channels
    -> semi: softmax(65) -> drop dustbin ch64 -> pixel-shuffle to [B,H,W] prob
    -> C++: threshold / grid_sample / NMS (stays C++, unchanged)

So the engine contract is identical to the current libtorch contract:
    Input : float32 [1,1,H,W] in [0,1]
    Output: prob   [1,H,W]   (keypoint confidence map)
            desc   [1,256,H/8,W/8] (channel-L2-normalized dense descriptors)

Usage:
    python scripts/export_superpoint_onnx.py --superpoint superpoint.pt \
        --output superpoint_v1.onnx
"""

import argparse

import cv2
import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F


class SuperPointBackbone(nn.Module):
    """Classic SuperPoint V1 conv backbone (structure of SuperPoint.cc:59-78)."""

    def __init__(self):
        super().__init__()
        c1, c2, c3, c4, c5, d1 = 64, 64, 128, 128, 256, 256

        def conv(i, o):
            return nn.Conv2d(i, o, 3, stride=1, padding=1)

        self.conv1a, self.conv1b = conv(1, c1), conv(c1, c1)
        self.conv2a, self.conv2b = conv(c1, c2), conv(c2, c2)
        self.conv3a, self.conv3b = conv(c2, c3), conv(c3, c3)
        self.conv4a, self.conv4b = conv(c3, c4), conv(c4, c4)

        self.convPa = conv(c4, c5)
        self.convPb = nn.Conv2d(c5, 65, 1, stride=1, padding=0)

        self.convDa = conv(c4, c5)
        self.convDb = nn.Conv2d(c5, d1, 1, stride=1, padding=0)

    def forward(self, x):  # [B,1,H,W]
        x = F.relu(self.conv1a(x))
        x = F.relu(self.conv1b(x))
        x = F.max_pool2d(x, 2, 2)

        x = F.relu(self.conv2a(x))
        x = F.relu(self.conv2b(x))
        x = F.max_pool2d(x, 2, 2)

        x = F.relu(self.conv3a(x))
        x = F.relu(self.conv3b(x))
        x = F.max_pool2d(x, 2, 2)

        x = F.relu(self.conv4a(x))
        x = F.relu(self.conv4b(x))

        semi = self.convPb(F.relu(self.convPa(x)))  # [B,65,H/8,W/8]
        desc = self.convDb(F.relu(self.convDa(x)))  # [B,256,H/8,W/8]
        return semi, desc


class SuperPointFull(nn.Module):
    """Backbone + the head ops of SuperPoint::forward (C++)."""

    def __init__(self, state_dict):
        super().__init__()
        self.backbone = SuperPointBackbone()
        self.backbone.load_state_dict(state_dict, strict=True)
        self.train(False)

    def forward(self, x):  # [B,1,H,W] float in [0,1]
        semi_logits, raw_desc = self.backbone(x)

        # desc head: channel L2 normalization (matches C++ lines 80-81)
        dn = torch.norm(raw_desc, 2, dim=1, keepdim=True)
        desc = raw_desc / dn

        # semi head: softmax -> drop dustbin -> pixel shuffle (C++ lines 83-92)
        semi = torch.softmax(semi_logits, dim=1)
        semi = semi[:, :64]
        semi = semi.permute(0, 2, 3, 1)  # [B, Hc, Wc, 64]
        b, hc, wc = semi.shape[0], semi.shape[1], semi.shape[2]
        semi = semi.reshape(b, hc, wc, 8, 8)
        semi = semi.permute(0, 1, 3, 2, 4)
        semi = semi.reshape(b, hc * 8, wc * 8)  # [B, H, W]

        return semi, desc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--superpoint", default="superpoint.pt")
    ap.add_argument("--output", default="superpoint_v1.onnx")
    ap.add_argument("--verify-image", default=None,
                    help="optional grayscale image to verify end-to-end")
    args = ap.parse_args()

    state = torch.jit.load(args.superpoint, map_location="cpu").state_dict()
    print(f"loaded {len(state)} tensors from {args.superpoint}")
    model = SuperPointFull(state)

    x = torch.rand(1, 1, 480, 752)
    with torch.no_grad():
        prob_t, desc_t = model(x)
    print(f"torch: prob {tuple(prob_t.shape)} range [{prob_t.min():.4f}, {prob_t.max():.4f}], "
          f"desc {tuple(desc_t.shape)}")

    torch.onnx.export(
        model, x, args.output,
        export_params=True, opset_version=13, do_constant_folding=True,
        input_names=["input"],
        output_names=["prob", "descriptors"],
        dynamic_axes={"input": {2: "image_height", 3: "image_width"}},
    )
    print(f"exported: {args.output}")

    sess = ort.InferenceSession(args.output, providers=["CPUExecutionProvider"])
    out = sess.run(None, {"input": x.numpy()})
    dp = np.abs(prob_t.numpy() - out[0]).max()
    dd = np.abs(desc_t.numpy() - out[1]).max()
    print(f"ONNX vs torch (random): prob max|diff|={dp:.2e}, desc max|diff|={dd:.2e}")
    assert dp < 1e-3 and dd < 1e-4, "ONNX output mismatch"

    if args.verify_image:
        img = cv2.imread(args.verify_image, cv2.IMREAD_GRAYSCALE)
        xi = torch.from_numpy(img.astype(np.float32)[None, None] / 255.0)
        with torch.no_grad():
            pt, dt = model(xi)
        po = sess.run(None, {"input": xi.numpy()})
        dp = np.abs(pt.numpy() - po[0]).max()
        dd = np.abs(dt.numpy() - po[1]).max()
        n_t = int((pt[0] > 0.015).sum())
        print(f"real image {img.shape}: prob max|diff|={dp:.2e}, desc max|diff|={dd:.2e}, "
              f"kpts(>0.015)={n_t}")
        assert dp < 1e-3 and dd < 1e-4
    print("Export verified.")


if __name__ == "__main__":
    main()
