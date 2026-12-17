"""Compare causal smoothing families on cached 421 ensemble scores."""
import argparse
import json
from pathlib import Path

import numpy as np

import siglip2_tcn_reproduce as pipeline


def smooth(series, kind, param):
    p = np.asarray(series, dtype=np.float64)
    n = len(p)
    if kind == "ma":
        k = int(param)
        prefix = np.r_[0., np.cumsum(p)]
        idx = np.arange(n)
        left = np.maximum(0, idx - k + 1)
        return (prefix[idx + 1] - prefix[left]) / (idx + 1 - left)
    if kind == "ema":
        a = float(param)
        out = np.empty(n, np.float64)
        acc = p[0]
        for i, value in enumerate(p):
            acc = value if i == 0 else a * value + (1 - a) * acc
            out[i] = acc
        return out
    if kind == "median":
        k = int(param)
        return np.array([np.median(p[max(0, i - k + 1):i + 1]) for i in range(n)])
    if kind == "tri":
        k = int(param)
        w = np.arange(1, k + 1, dtype=np.float64)
        w /= w.sum()
        out = np.empty(n, np.float64)
        for i in range(n):
            left = max(0, i - k + 1)
            ww = w[k - (i - left + 1):]
            out[i] = np.dot(p[left:i + 1], ww / ww.sum())
        return out
    if kind == "none":
        return p
    raise ValueError(kind)


def decode(series, high, low, min_duration=3., merge_gap=5.):
    start = None
    events = []
    for j, value in enumerate(series):
        time = (j + .5) / pipeline.FPS
        if start is None and value >= high:
            start = time
        elif start is not None and value < low:
            if time - start >= min_duration:
                events.append((start, time))
            start = None
    end = len(series) / pipeline.FPS
    if start is not None and end - start >= min_duration:
        events.append((start, end))
    return pipeline.merge(events, merge_gap)


def evaluate(scores, segments, split, kind, param, high, low):
    matched = gt = false = 0
    delays = []
    negative = gt_sec = covered = 0.
    for uid, record in segments.items():
        if record["split"] != split:
            continue
        raw = scores[uid]
        sm = smooth(raw, kind, param)
        duration = len(raw) / pipeline.FPS + pipeline.LOOK / pipeline.FPS
        truth = pipeline.merge([(max(0., a), min(duration, b))
                                for a, b in record["positive"]], 30)
        alerts = decode(sm, high, low)
        for a, b in truth:
            hits = [x for x, y in alerts if x <= b + 10 and y >= a - 2]
            if hits:
                delays.append(min(hits) - a)
                matched += 1
        false += sum(not any(x <= b + 10 and y >= a - 2 for a, b in truth)
                     for x, y in alerts)
        gt += len(truth)
        gt_sec += sum(b - a for a, b in truth)
        negative += duration - sum(b - a for a, b in truth)
        covered += sum(max(0., min(b, y) - max(a, x))
                       for a, b in truth for x, y in alerts)
    return {"recall": matched / gt if gt else None,
            "fa": false * 3600 / negative if negative > 0 else None,
            "p90": float(np.percentile(delays, 90)) if delays else None,
            "coverage": covered / gt_sec if gt_sec else None,
            "matched": matched, "gt": gt, "false": false}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--segments", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--target-fa", type=float, nargs="+", default=[2., 3., 4., 6.])
    args = parser.parse_args()
    segments = json.loads(args.segments.read_text())["videos"]
    caches = {split: np.load(args.cache / f"ens_final_{split}.npy", allow_pickle=True).item()
              for split in ("val", "test")}
    configs = [("ma", k) for k in (1, 3, 5, 7, 9, 11, 13)]
    configs += [("ema", a) for a in (.2, .3, .4, .5, .6, .7, .8)]
    configs += [("median", k) for k in (3, 5, 7, 9)]
    configs += [("tri", k) for k in (5, 7, 9)]
    rows = []
    for profile, low in (("default", .40), ("sensitive", .35)):
        for kind, param in configs:
            val_rows = []
            for high in np.arange(.20, .96, .01):
                m = evaluate(caches["val"], segments, "val", kind, param, float(high), low)
                val_rows.append((float(high), m))
            for target in args.target_fa:
                eligible = [(h, m) for h, m in val_rows if m["fa"] is not None and m["fa"] <= target]
                if not eligible:
                    continue
                high, vm = max(eligible, key=lambda item: item[1]["recall"])
                tm = evaluate(caches["test"], segments, "test", kind, param, high, low)
                rows.append({"profile": profile, "kind": kind, "param": param,
                             "target_fa": target, "high": round(high, 2), "low": low,
                             "val": vm, "test": tm})
    text = json.dumps(rows, indent=2) + "\n"
    if args.out:
        args.out.write_text(text)
    print("profile kind param target high val_recall val_fa test_recall test_fa test_p90 test_cov")
    for r in rows:
        print(r["profile"], r["kind"], r["param"], r["target_fa"], r["high"],
              round(r["val"]["recall"], 3), round(r["val"]["fa"], 2),
              round(r["test"]["recall"], 3), round(r["test"]["fa"], 2),
              round(r["test"]["p90"] or 0., 2), round(r["test"]["coverage"], 3))


if __name__ == "__main__":
    main()
