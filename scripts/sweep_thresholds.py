"""Sweep hysteresis thresholds and report recall, false alarms and delay."""
import argparse
import json
from pathlib import Path

import numpy as np

import siglip2_tcn_reproduce as pipeline

PROFILES = {"default": "mil07", "sensitive": "mil05"}


def load_scores(work, segments, split, mil):
    result = {}
    for uid, record in segments.items():
        if record["split"] != split:
            continue
        arrays = []
        for tag in ("pseudo", "rich", mil):
            for seed in (0, 1, 2):
                arrays.append(np.load(work / f"scores_{split}" / f"{uid}_{tag}_s{seed}.npy"))
        result[uid] = sum(arrays[:6]) + 2 * sum(arrays[6:])
        result[uid] = result[uid] / 12
    return result


def evaluate(scores, segments, high, low):
    matched = gt = false = 0
    delays = []
    negative_seconds = 0.0
    gt_seconds = 0.0
    covered_seconds = 0.0
    for uid, prediction in scores.items():
        record = segments[uid]
        duration = len(prediction) / pipeline.FPS + pipeline.LOOK / pipeline.FPS
        truth = pipeline.merge([(max(0.0, a), min(duration, b)) for a, b in record["positive"]], 30)
        alerts = pipeline.decode(prediction, high, low, 0)
        for start, end in truth:
            hits = [x for x, y in alerts if x <= end + 10 and y >= start - 2]
            if hits:
                delays.append(min(hits) - start)
                matched += 1
        false += sum(not any(x <= end + 10 and y >= start - 2 for start, end in truth) for x, y in alerts)
        gt += len(truth)
        gt_seconds += sum(b - a for a, b in truth)
        negative_seconds += duration - sum(b - a for a, b in truth)
        covered_seconds += sum(
            max(0.0, min(b, y) - max(a, x)) for a, b in truth for x, y in alerts
        )
    return {
        "high": high,
        "low": low,
        "recall": matched / gt if gt else None,
        "fa_per_hour": false * 3600 / negative_seconds if negative_seconds > 0 else None,
        "delay_p90_sec": float(np.percentile(delays, 90)) if delays else None,
        "coverage": covered_seconds / gt_seconds if gt_seconds else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--eval-split", choices=("train", "val", "test"), default="val")
    parser.add_argument("--profile", choices=tuple(PROFILES), default="default")
    parser.add_argument("--ratio", type=float, default=0.5)
    parser.add_argument("--high", type=float, nargs="+", default=[0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95])
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if not 0 < args.ratio <= 1:
        parser.error("Ratio must be in (0, 1].")
    segments = json.loads((args.work / "segments.json").read_text())["videos"]
    scores = load_scores(args.work, segments, args.eval_split, PROFILES[args.profile])
    rows = [evaluate(scores, segments, high, round(high * args.ratio, 4)) for high in args.high]
    print(json.dumps({"profile": args.profile, "split": args.eval_split, "rows": rows}, indent=2))
    if args.out:
        args.out.write_text(json.dumps({"profile": args.profile, "split": args.eval_split, "rows": rows}, indent=2) + "\n")


if __name__ == "__main__":
    main()
