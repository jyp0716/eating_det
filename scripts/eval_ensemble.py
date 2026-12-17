"""Frame-level AP and AUC for the cached TCN ensemble on an eval split."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

import siglip2_tcn_reproduce as pipeline

PROFILES = {
    "default": ("mil07", [1, 1, 1, 1, 1, 1, 2, 2, 2]),
    "sensitive": ("mil05", [1, 1, 1, 1, 1, 1, 2, 2, 2]),
}


def collect(work, segments, split):
    rows = {}
    for profile, (mil, weights) in PROFILES.items():
        frames = []
        for uid, record in segments.items():
            if record["split"] != split:
                continue
            arrays = []
            for tag in ("pseudo", "rich", mil):
                for seed in (0, 1, 2):
                    path = work / f"scores_{split}" / f"{uid}_{tag}_s{seed}.npy"
                    if not path.exists():
                        raise ValueError(f"Missing score cache: {path}")
                    arrays.append(np.load(path))
            frames.append((uid, record, sum(a * w for a, w in zip(arrays, weights)) / sum(weights)))
        rows[profile] = frames
    return rows


def metrics(frames):
    target_all, score_all, target_valid, score_valid = [], [], [], []
    for uid, record, prediction in frames:
        n = len(prediction) + pipeline.LOOK
        y, valid, _, _ = pipeline.masks(record, n, False, "none")
        target_all.append(y[:len(prediction)])
        score_all.append(prediction)
        y2, valid2, _, _ = pipeline.masks(record, n, False, "outside")
        mask = valid2[:len(prediction)]
        target_valid.append(y2[:len(prediction)][mask])
        score_valid.append(prediction[mask])
    y = np.concatenate(target_all)
    p = np.concatenate(score_all)
    yv = np.concatenate(target_valid)
    pv = np.concatenate(score_valid)
    return {
        "videos": len(frames),
        "positive_frames": int(y.sum()),
        "frames": int(len(y)),
        "frame_ap": float(average_precision_score(y, p)),
        "frame_auc": float(roc_auc_score(y, p)),
        "valid_positive_frames": int(yv.sum()),
        "valid_frame_ap": float(average_precision_score(yv, pv)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--eval-split", choices=("train", "val", "test"), default="val")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    segments = json.loads((args.work / "segments.json").read_text())["videos"]
    result = {}
    for profile, frames in collect(args.work, segments, args.eval_split).items():
        result[profile] = metrics(frames)
    print(json.dumps(result, indent=2))
    if args.out:
        args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
