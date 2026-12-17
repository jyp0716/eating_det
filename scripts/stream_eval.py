"""Streaming decoder/head verification against the offline replay."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import siglip2_tcn_reproduce as pipeline

PROFILES = {"default": ("mil07", .8, .4), "sensitive": ("mil05", .7, .35),
            "quiet": ("mil07", .85, .42), "very_quiet": ("mil07", .9, .45)}


def ensemble(work, split, uid, profile):
    mil, weights = {"default": ("mil07", [1, 1, 1, 1, 1, 1, 2, 2, 2]),
                    "sensitive": ("mil05", [1, 1, 1, 1, 1, 1, 2, 2, 2])}["default" if profile in ("quiet", "very_quiet") else profile]
    arrays = []
    for tag in ("pseudo", "rich", mil):
        for seed in (0, 1, 2):
            arrays.append(np.load(work / f"scores_{split}" / f"{uid}_{tag}_s{seed}.npy"))
    return sum(a * w for a, w in zip(arrays, weights)) / sum(weights)


def compare_events(offline, stream, tol=1e-9):
    if len(offline) != len(stream):
        return float("inf"), len(offline), len(stream)
    error = 0.0
    for (a, b), (c, d) in zip(offline, stream):
        error = max(error, abs(a - c), abs(b - d))
    return error, len(offline), len(stream)


@torch.inference_mode()
def streaming_head_scores(head, features, device, frames):
    """Scores for arrivals LOOK..LOOK+frames-1 from a stateful streaming head."""
    offline = pipeline.predict(head, features, device)
    stream = pipeline.StreamingHead(head, device)
    errors = []
    end = min(len(features), pipeline.LOOK + frames)
    for p in range(end):
        score = stream.step(features[p])
        if p >= pipeline.LOOK:
            errors.append(abs(score - float(offline[p - pipeline.LOOK])))
    return {"frames": len(errors), "max_abs_error": max(errors) if errors else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--eval-split", choices=("val", "test"), default="test")
    parser.add_argument("--verify", type=int, default=0,
                        help="Check only the first N videos; 0 checks all.")
    parser.add_argument("--verify-heads", action="store_true",
                        help="Also check a single head's streaming convolution against offline predict.")
    parser.add_argument("--head", default="base")
    parser.add_argument("--head-seed", type=int, default=0)
    parser.add_argument("--head-frames", type=int, default=256)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    segments = json.loads((args.work / "segments.json").read_text())["videos"]
    uids = [uid for uid, record in segments.items() if record["split"] == args.eval_split]
    if args.verify:
        uids = uids[:args.verify]
    result = {"split": args.eval_split, "verified_videos": len(uids), "profiles": {}}
    for profile, (_, high, low) in PROFILES.items():
        max_error = 0.0
        mismatches = 0
        offline_events = stream_events = 0
        for uid in uids:
            p = ensemble(args.work, args.eval_split, uid, profile)
            offline = pipeline.decode(p, high, low)
            online = pipeline.StreamingDecoder(high, low).run(p)
            error, n_off, n_on = compare_events(offline, online)
            offline_events += n_off
            stream_events += n_on
            if error > 1e-8:
                mismatches += 1
            max_error = max(max_error, error if np.isfinite(error) else 0.)
        result["profiles"][profile] = {
            "max_abs_error": max_error, "mismatched_videos": mismatches,
            "offline_events": offline_events, "stream_events": stream_events,
            "exact_parity": mismatches == 0,
        }
    if args.verify_heads:
        args_ns = argparse.Namespace(work=args.work, device="cuda" if torch.cuda.is_available() else "cpu")
        head = pipeline.load_head(args_ns, args.head, args.head_seed)
        data = pipeline.read_features(args.work, {uid: segments[uid] for uid in uids})
        checks = []
        for uid in uids:
            checks.append({"video_uid": uid, **streaming_head_scores(
                head, data[uid], args_ns.device, args.head_frames)})
        result["streaming_head"] = {"head": args.head, "seed": args.head_seed,
                                    "frames_per_video": args.head_frames, "checks": checks}
    text = json.dumps(result, indent=2) + "\n"
    print(text)
    if args.out:
        args.out.write_text(text)


if __name__ == "__main__":
    main()
