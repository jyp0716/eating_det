"""Export the trained TCN heads to a numpy npz for the RK3588 board runtime."""
import argparse
from pathlib import Path

import numpy as np
import torch

TAGS = ("base", "pseudo", "rich", "mil07", "mil05")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path("models/siglip2_tcn_421"))
    parser.add_argument("--out", type=Path, default=Path("models/rk_export/tcn_heads.npz"))
    args = parser.parse_args()
    arrays = {}
    count = 0
    for tag in TAGS:
        seeds = (0,) if tag == "base" else (0, 1, 2)
        for seed in seeds:
            path = args.model_dir / f"head_{tag}_{seed}.pt"
            state = torch.load(path, map_location="cpu", weights_only=True)
            for key, value in state.items():
                arrays[f"{tag}_{seed}.{key}"] = value.numpy()
            count += 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **arrays)
    print("exported", count, "heads ->", args.out, args.out.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
