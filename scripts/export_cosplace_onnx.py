#!/usr/bin/env python3
"""
Export the SP-SLAM3 CosPlace global-descriptor model to ONNX for TensorRT.

C++ contract (src/PlaceRecognition.cc): preprocessImage resizes to 320x320 RGB,
scales to [0,1], applies ImageNet mean/std; model returns a [1,512] raw
descriptor which the C++ side L2-normalizes. This export preserves that
contract exactly: normalization stays in C++.

Usage:
    python scripts/export_cosplace_onnx.py --cosplace cosplace.pt \
        --output cosplace.onnx
"""

import argparse
import sys

import numpy as np
import onnxruntime as ort
import torch

HUB_SRC = "/home/legion/.cache/torch/hub/gmberton_cosplace_main"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cosplace", default="cosplace.pt")
    ap.add_argument("--output", default="cosplace.onnx")
    args = ap.parse_args()

    sys.path.insert(0, HUB_SRC)
    from cosplace_model import cosplace_network

    model = cosplace_network.GeoLocalizationNet("ResNet18", 512).train(False)

    ours = torch.jit.load(args.cosplace, map_location="cpu").state_dict()
    model.load_state_dict(ours, strict=True)
    print(f"loaded {len(ours)} tensors from {args.cosplace} — architecture matches")

    x = torch.rand(1, 3, 320, 320)
    with torch.no_grad():
        out_t = model(x)
    print(f"torch: out {tuple(out_t.shape)}")

    torch.onnx.export(
        model, x, args.output,
        export_params=True, opset_version=13, do_constant_folding=True,
        input_names=["image"],
        output_names=["descriptor"],
    )
    print(f"exported: {args.output}")

    sess = ort.InferenceSession(args.output, providers=["CPUExecutionProvider"])
    out_o = sess.run(None, {"image": x.numpy()})[0]
    d = np.abs(out_t.numpy() - out_o).max()
    print(f"ONNX vs torch: max|diff|={d:.2e}")
    assert d < 1e-4, "ONNX output mismatch"
    print("Export verified.")


if __name__ == "__main__":
    main()
