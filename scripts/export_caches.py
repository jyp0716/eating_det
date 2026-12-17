"""Export per-head and per-profile ensemble caches as .npy dictionaries."""
import argparse
import json
from pathlib import Path

import numpy as np

import siglip2_tcn_reproduce as pipeline

WEIGHTS = {"default": ("mil07", [1, 1, 1, 1, 1, 1, 2, 2, 2]),
           "sensitive": ("mil05", [1, 1, 1, 1, 1, 1, 2, 2, 2])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", default=["val", "test"])
    parser.add_argument("--out-dir", type=Path)
    args = parser.parse_args()
    out = args.out_dir or args.work / "cache"
    out.mkdir(parents=True, exist_ok=True)
    segments = json.loads((args.work / "segments.json").read_text())["videos"]
    manifest = {}
    for split in args.splits:
        uids = [uid for uid, record in segments.items() if record["split"] == split]
        stream = {(tag, seed): {} for tag in ("pseudo", "rich", "mil07", "mil05")
                  for seed in (0, 1, 2)}
        for uid in uids:
            for (tag, seed) in stream:
                stream[(tag, seed)][uid] = np.load(
                    args.work / f"scores_{split}" / f"{uid}_{tag}_s{seed}.npy")
        for (tag, seed), values in stream.items():
            np.save(out / f"stream_{tag}_s{seed}_{split}.npy", values,
                    allow_pickle=True)
        for profile, (mil, weights) in WEIGHTS.items():
            ensemble = {}
            for uid in uids:
                arrays = [stream[(tag, seed)][uid]
                          for tag in ("pseudo", "rich", mil)
                          for seed in (0, 1, 2)]
                ensemble[uid] = sum(a * w for a, w in zip(arrays, weights)) / sum(weights)
            name = "ens_final" if profile == "default" else f"ens_{profile}"
            np.save(out / f"{name}_{split}.npy", ensemble, allow_pickle=True)
        manifest[split] = {"videos": len(uids), "uids": sorted(uids),
                           "stream": [f"stream_{t}_s{s}_{split}.npy"
                                      for t in ("pseudo", "rich", "mil07", "mil05")
                                      for s in (0, 1, 2)],
                           "ensembles": [f"ens_final_{split}.npy",
                                         f"ens_sensitive_{split}.npy"]}
    (out / "cache_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: v["videos"] for k, v in manifest.items()}, indent=2))


if __name__ == "__main__":
    main()
