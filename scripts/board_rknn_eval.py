"""Board-side RKNN vision + numpy TCN evaluation."""
import argparse
import ctypes as C
import json
import os
import resource
import statistics
import sys
import time
from pathlib import Path

import numpy as np

from rknn_ctypes import CTX, InputOutputNum, TensorAttr, SDKVersion, RKInput, RKOutput, bind, describe
from tcn_numpy import NumpyHead

Q_IN, Q_OUT = 1, 2
TYPES = {np.dtype("float32"): 0, np.dtype("float16"): 1, np.dtype("int8"): 2, np.dtype("uint8"): 3,
         np.dtype("int16"): 4, np.dtype("uint16"): 5, np.dtype("int32"): 6, np.dtype("uint32"): 7,
         np.dtype("int64"): 8, np.dtype("bool"): 9}
WEIGHTS = [1, 1, 1, 1, 1, 1, 2, 2, 2]


def check(name, code):
    if code != 0:
        raise RuntimeError(f"{name} failed: {code}")


def feature_metrics(a, r):
    a, r = np.asarray(a, np.float64), np.asarray(r, np.float64)
    d = a - r
    cos_rows = (a * r).sum(-1) / np.maximum(np.linalg.norm(a, axis=-1) * np.linalg.norm(r, axis=-1), 1e-12)
    return {"frames": len(a), "cosine": float((a.ravel() @ r.ravel()) / max(np.linalg.norm(a) * np.linalg.norm(r), 1e-12)),
            "nrmse": float(np.sqrt((d ** 2).mean()) / max(np.sqrt((r ** 2).mean()), 1e-12)),
            "max_abs": float(np.abs(d).max()), "frame_cos_min": float(cos_rows.min())}


def rss_kb():
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1])
    return -1


def normalize(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def decode(scores, high=0.80, low=0.40, min_duration=3.0, merge_gap=5.0):
    start = None
    events = []
    for j, value in enumerate(scores):
        t = (j + 0.5) / 2
        if start is None and value >= high:
            start = t
        elif start is not None and value < low:
            if t - start >= min_duration:
                events.append([start, t])
            start = None
    end = len(scores) / 2
    if start is not None and end - start >= min_duration:
        events.append([start, end])
    merged = []
    for a, b in events:
        if merged and a <= merged[-1][1] + merge_gap:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return merged


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, default=Path("/opt/rk_eating/librknnrt.so"))
    parser.add_argument("--model", type=Path, default=Path("/opt/rk_eating/models/vision_siglip2_so400m_384.rknn"))
    parser.add_argument("--fixtures", type=Path, default=Path("/opt/rk_eating/fixtures"))
    parser.add_argument("--report", type=Path, default=Path("/opt/rk_eating/reports/board_eval.json"))
    parser.add_argument("--runs", type=int, default=5)
    args = parser.parse_args()
    if args.report.exists():
        raise FileExistsError(args.report)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    lib = bind(args.library)
    ctx = CTX()
    report = {"model": str(args.model), "model_bytes": args.model.stat().st_size,
              "library": str(args.library), "rss_before_kb": rss_kb()}
    t0 = time.monotonic()
    code = lib.rknn_init(C.byref(ctx), C.cast(C.c_char_p(str(args.model).encode()), C.c_void_p), 0, 8, None)
    report["init_s"] = time.monotonic() - t0
    check("rknn_init", code)
    check("set_core_mask", lib.rknn_set_core_mask(ctx, 7))
    version = SDKVersion()
    check("query_sdk", lib.rknn_query(ctx, 5, C.byref(version), C.sizeof(version)))
    report["runtime_api"] = version.api_version.decode(errors="replace")
    report["runtime_driver"] = version.drv_version.decode(errors="replace")
    counts = InputOutputNum()
    check("query_io", lib.rknn_query(ctx, 0, C.byref(counts), C.sizeof(counts)))
    inputs, outputs = [], []
    for query, count, collection in ((Q_IN, counts.n_input, inputs), (Q_OUT, counts.n_output, outputs)):
        for i in range(count):
            attr = TensorAttr(); attr.index = i
            check("query_attr", lib.rknn_query(ctx, query, C.byref(attr), C.sizeof(attr)))
            collection.append(attr)
    report["inputs"] = [describe(x) for x in inputs]
    report["outputs"] = [describe(x) for x in outputs]
    report["rss_after_init_kb"] = rss_kb()
    print(json.dumps({k: report[k] for k in ("init_s", "runtime_api", "inputs", "outputs", "rss_after_init_kb")}), flush=True)

    def run_one(pixel):
        array = np.ascontiguousarray(pixel, np.float32)
        fmt = 0
        if inputs[0].type == 3:
            # INT8 model with mean/std preprocessing: feed uint8 NHWC, not normalized float NCHW.
            image = np.clip((array * 0.5 + 0.5) * 255.0, 0, 255).round().astype(np.uint8)
            array = np.ascontiguousarray(image.transpose(0, 2, 3, 1))
            fmt = 1
        if array.size != inputs[0].n_elems:
            raise ValueError(f"input size {array.size} != {inputs[0].n_elems}")
        buf = (RKInput * 1)()
        buf[0].index, buf[0].buf, buf[0].size = 0, array.ctypes.data, array.nbytes
        buf[0].pass_through, buf[0].type, buf[0].fmt = 0, TYPES[array.dtype], fmt
        check("inputs_set", lib.rknn_inputs_set(ctx, 1, buf))
        start = time.monotonic()
        check("run", lib.rknn_run(ctx, None))
        elapsed = time.monotonic() - start
        out = (RKOutput * 1)()
        out[0].index, out[0].want_float = 0, 1
        check("outputs_get", lib.rknn_outputs_get(ctx, 1, out, None))
        try:
            ptr = C.cast(out[0].buf, C.POINTER(C.c_float))
            value = np.ctypeslib.as_array(ptr, shape=(outputs[0].n_elems,)).copy().reshape(list(outputs[0].dims[:outputs[0].n_dims]))
        finally:
            check("outputs_release", lib.rknn_outputs_release(ctx, 1, out))
        return value, elapsed

    # 1. feature fixtures
    pix = np.load(args.fixtures / "vision_fixtures_pixels.npy")
    ref = np.load(args.fixtures / "vision_fixtures_ref.npy")
    outputs_all, walls = [], []
    for _ in range(args.runs):
        o, w = run_one(pix[0:1]); walls.append(w)
    for i in range(len(pix)):
        o, w = run_one(pix[i:i+1])
        outputs_all.append(o.reshape(-1)); walls.append(w)
    feats = np.asarray(outputs_all)
    report["feature_fixtures"] = {**feature_metrics(feats, ref),
                                  "normalized": feature_metrics(normalize(feats), normalize(ref)),
                                  "median_ms": statistics.median(walls) * 1e3,
                                  "min_ms": min(walls) * 1e3, "max_ms": max(walls) * 1e3}
    print("feature_fixtures", json.dumps(report["feature_fixtures"]), flush=True)

    # 2. sequence: sample video pixels -> vision RKNN -> numpy TCN -> MA9 -> decode
    seq = np.load(args.fixtures / "sample_pixels.npy")
    seq_ref = np.load(args.fixtures / "sample_ref_features.npy")
    seq_scores = np.load(args.fixtures / "sample_ref_scores.npy")
    seq_out, seq_walls = [], []
    for i in range(len(seq)):
        o, w = run_one(seq[i:i+1]); seq_out.append(o.reshape(-1)); seq_walls.append(w)
    seq_feats = np.asarray(seq_out)
    report["sequence_features"] = {**feature_metrics(seq_feats, seq_ref),
                                   "normalized": feature_metrics(normalize(seq_feats), normalize(seq_ref)),
                                   "median_ms": statistics.median(seq_walls) * 1e3,
                                   "min_ms": min(seq_walls) * 1e3, "max_ms": max(seq_walls) * 1e3}
    print("sequence_features", json.dumps(report["sequence_features"]), flush=True)
    z = np.load(args.fixtures / "tcn_heads.npz")
    heads = []
    for tag in ("pseudo", "rich", "mil07"):
        for seed in (0, 1, 2):
            weights = {k.split(".", 1)[1]: z[f"{tag}_{seed}.{k.split('.', 1)[1]}"]
                       for k in z.files if k.startswith(f"{tag}_{seed}.")}
            heads.append(NumpyHead(weights))
    tcn_start = time.monotonic()
    raw = []
    for feat in normalize(seq_feats):
        raw.append(sum(w * h.step(feat) for w, h in zip(WEIGHTS, heads)) / 12)
    tcn_s = time.monotonic() - tcn_start
    raw = np.asarray(raw)
    ma = np.array([raw[max(0, i - 8):i + 1].mean() for i in range(len(raw))])
    events = decode(ma)
    report["sequence_scores"] = {"max_abs_raw_vs_ref": float(np.abs(raw - seq_scores).max()),
                                 "mean_abs_raw_vs_ref": float(np.abs(raw - seq_scores).mean()),
                                 "events": [[round(a, 3), round(b, 3)] for a, b in events],
                                 "raw_first20": [round(float(x), 4) for x in raw[:20]],
                                 "ma_first20": [round(float(x), 4) for x in ma[:20]],
                                 "tcn_total_s": tcn_s, "tcn_ms_per_frame": tcn_s / len(raw) * 1e3}
    report["rss_peak_kb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print("sequence_scores", json.dumps(report["sequence_scores"]), flush=True)
    args.report.write_text(json.dumps(report, indent=1) + "\n")
    print("wrote", args.report, "rss_peak_kb", report["rss_peak_kb"], flush=True)
    lib.rknn_destroy(ctx)


if __name__ == "__main__":
    main()
