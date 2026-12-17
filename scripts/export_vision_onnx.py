"""Export the frozen SigLIP2-so400m vision tower to ONNX for RK3588 conversion."""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from transformers import SiglipImageProcessor, SiglipVisionModel


class VisionNet(nn.Module):
    def __init__(self, tower):
        super().__init__()
        self.tower = tower

    def forward(self, pixel_values):
        out = self.tower(pixel_values=pixel_values)
        return out.pooler_output if out.pooler_output is not None else out.last_hidden_state[:, 0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder", type=Path, default=Path("models/siglip2_so400m_384"))
    parser.add_argument("--out", type=Path, default=Path("models/rk_export/vision_siglip2_so400m_384.onnx"))
    parser.add_argument("--frame", type=Path, default=Path("experiments/demo_samples/sample_eating_05e1a189.mp4"))
    args = parser.parse_args()
    torch.set_num_threads(8)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print("loading", flush=True)
    tower = SiglipVisionModel.from_pretrained(str(args.encoder), local_files_only=True).eval().float()
    processor = SiglipImageProcessor.from_pretrained(str(args.encoder), local_files_only=True)
    print("loaded", round(time.time() - t0, 1), "s", flush=True)
    cap = cv2.VideoCapture(str(args.frame))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError("no frame")
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pixels = processor(images=[rgb], return_tensors="pt").pixel_values.float()
    np.save(args.out.with_suffix(".pixels.npy"), pixels.numpy())
    net = VisionNet(tower).eval()
    with torch.inference_mode():
        ref = net(pixels).cpu().numpy()
    np.save(args.out.with_suffix(".ref.npy"), ref)
    print("ref", ref.shape, flush=True)
    t1 = time.time()
    if args.out.exists():
        args.out.unlink()
    torch.onnx.export(
        net, (pixels,), str(args.out), input_names=["pixel_values"], output_names=["image_features"],
        opset_version=17, do_constant_folding=True, dynamo=False)
    print("exported", args.out, args.out.stat().st_size, "bytes in", round(time.time() - t1, 1), "s", flush=True)
    (args.out.with_suffix(".json")).write_text(json.dumps({
        "onnx": str(args.out), "bytes": args.out.stat().st_size,
        "input": list(pixels.shape), "output": list(ref.shape),
        "note": "vision_model pooler_output (SiglipMultiheadAttentionPoolingHead)",
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
