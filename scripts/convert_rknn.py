"""ONNX -> RKNN2 2.5.0, rk3588, FP16 (no quantization), optimization_level=3 (same as the proven path).
"""
import argparse
import json
import time
import traceback
from pathlib import Path

import numpy as np
from rknn.api import RKNN

import hashlib


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--opt", type=int, default=3)
    ap.add_argument("--dynamic-input", default=None, help='JSON, e.g. [[[1,64,560],[1]],[[1,128,560],[1]]]')
    a = ap.parse_args()
    report_path = a.out.with_suffix(".convert.json")
    if a.out.exists() or report_path.exists():
        raise FileExistsError(a.out)
    rep = {"onnx": str(a.onnx), "onnx_sha256": sha(a.onnx), "target_platform": "rk3588", "do_quantization": False,
           "optimization_level": a.opt, "dynamic_input": a.dynamic_input, "steps": []}
    rknn = RKNN(verbose=True, verbose_file=str(a.out.with_suffix(".verbose.log")))
    try:
        for name, op in [("config", lambda: rknn.config(target_platform="rk3588", optimization_level=a.opt,
                                                              dynamic_input=json.loads(a.dynamic_input) if a.dynamic_input else None)),
                         ("load_onnx", lambda: rknn.load_onnx(model=str(a.onnx))),
                         ("build", lambda: rknn.build(do_quantization=False)),
                         ("export_rknn", lambda: rknn.export_rknn(str(a.out)))]:
            print("START", name, flush=True)
            t = time.time()
            r = op()
            rep["steps"].append({"step": name, "rc": r, "s": round(time.time() - t, 2)})
            print(rep["steps"][-1], flush=True)
            if r != 0:
                raise RuntimeError(f"{name} rc={r}")
        rep["rknn_bytes"] = a.out.stat().st_size
        rep["rknn_sha256"] = sha(a.out)
    except BaseException as e:
        rep["exception"] = repr(e)
        rep["traceback"] = traceback.format_exc()
        raise
    finally:
        report_path.write_text(json.dumps(rep, indent=1))
        rknn.release()


if __name__ == "__main__":
    main()
