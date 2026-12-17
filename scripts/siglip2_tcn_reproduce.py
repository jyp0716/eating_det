"""Reconstruct the Ego4D visual eating/drinking alert pipeline."""
import argparse
import copy
from concurrent.futures import ThreadPoolExecutor
import itertools
import queue
import threading
import time
import csv
import hashlib
import json
import math
import random
import re
from pathlib import Path
from uuid import UUID

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

FPS, DIM, LOOK = 2, 1152, 4
MODEL = "google/siglip2-so400m-patch14-384"
POSITIVE = re.compile(
    r"^#C\s+C\s+(?:(?:is|was|then|now|also)\s+)*"
    r"(?:eat(?:s|ing)?|ate|eaten|drink(?:s|ing)?|drank|drunk|"
    r"sip(?:s|ping|ped)?|chew(?:s|ing|ed)?|bit(?:e|es|ing)?|"
    r"swallow(?:s|ing|ed)?|lick(?:s|ing|ed)?|tast(?:e|es|ing|ed)?|"
    r"tak(?:e|es|ing) (?:a|another) (?:bite|sip|drink)|"
    r"took (?:a|another) (?:bite|sip|drink)|"
    r"has (?:a|another) (?:bite|sip|drink)|"
    r"had (?:a|another) (?:bite|sip|drink))\b",
    re.I,
)
FOOD_WORDS = (
    r"cups?|mugs?|bottles?|food|plates?|bowls?|spoons?|forks?|knives|knife|"
    r"chopsticks?|bread|rice|noodles|drink|juice|water|tea|coffee|fruit|"
    r"vegetables?|snacks?|sandwich|apple|banana|pizza|meal|cereal|soup|salad|"
    r"eggs?|cheese|chicken|meat|fish|dessert|cake|cookies?|candy|chips|nuts|"
    r"yogurt|milk|soda|beer|wine|pan|pot|onion|potato|tomato|carrot|lettuce|"
    r"oil|salt|pepper|ingredients?|utensils?"
)
HANDLING = re.compile(
    r"^#[CO]\b.*?(?:hold|pick|carr|put|plac|pour|serv|cut|stir|wash|fill|"
    r"grab|open|close|take|use|mix|peel|chop|slice|prepare|cook)\w*\b"
    r".*\b(?:" + FOOD_WORDS + r")\b",
    re.I,
)
RICH = re.compile(
    r"\b(?:set[s]? the table|talk[s]?|table|fridge|refrigerator|cabinet|"
    r"cupboard|watch(?:es)? tv|phone|wipe[s]?|wash(?:es)? dishes|serve[s]?)\b",
    re.I,
)


def write_json(path, data):
    temp = path.with_suffix(".part")
    temp.write_text(json.dumps(data, indent=2) + "\n")
    temp.replace(path)


def merge(ranges, gap=0):
    merged = []
    for start, end in sorted(ranges):
        if end <= start:
            continue
        if merged and start <= merged[-1][1] + gap:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged


def narration_items(path):
    """Yield (uid, video) for either the redacted or the two-pass narration schema."""
    import ijson

    with path.open("rb") as handle:
        prefix = "videos" if re.match(rb"\s*\{\s*\"videos\"\s*:", handle.read(128)) else ""
    with path.open("rb") as handle:
        yield from ijson.kvitems(handle, prefix)


def narration(video, exclude_unsure=False):
    events = set()
    if isinstance(video, dict) and "narrations" in video:
        for item in video.get("narrations") or []:
            t, text = item.get("time"), (item.get("text") or "").strip()
            if t is None or not text or (exclude_unsure and "#unsure" in text.lower()):
                continue
            events.add((float(t), text))
    else:
        for name in ("narration_pass_1", "narration_pass_2"):
            for item in (video.get(name) or {}).get("narrations", []):
                t = item.get("timestamp_sec")
                text = (item.get("narration_text") or "").strip()
                if t is None or not text or (exclude_unsure and "#unsure" in text.lower()):
                    continue
                events.add((float(t), text))
    return sorted(events)


def labels(events):
    stamps = [t for t, s in events if t >= 0 and POSITIVE.search(s)]
    positive = [[max(0, a-1.5), b+1.5] for a, b in merge(
        [(t, t+1e-8) for t in stamps], 6)]
    candidates = {"hard": [], "rich": []}
    for t, s in events:
        if t < 0 or not (s.startswith("#C") or s.startswith("#O")) or any(abs(t-p) <= 10 for p in stamps):
            continue
        interval = [max(0, t-1.5), t+1.5]
        if HANDLING.search(s):
            candidates["hard"].append(interval)
        elif RICH.search(s):
            candidates["rich"].append(interval)
    return dict(positive=positive, hard=merge(candidates["hard"]),
                rich=merge(candidates["hard"] + candidates["rich"]), ext=[])


def prepare(args):
    with args.split.open(newline="") as f:
        rows = list(csv.DictReader(f))
    splits, groups = {}, {}
    for row in rows:
        uid, split = row["video_uid"], row["split"]
        if str(UUID(uid)) != uid or split not in ("train", "val", "test"):
            raise ValueError(f"Invalid UID or split: {uid} {split}")
        if uid in splits and splits[uid] != split:
            raise ValueError(f"Source video crosses splits: {uid}")
        splits[uid] = split
        if args.mode == "grouped":
            university, participant = row.get("university", ""), row.get("participant", "")
            if not university.strip() or not participant.strip():
                raise ValueError(f"Missing participant group for {uid}")
            group = (university, participant)
            if group in groups and groups[group] != split:
                raise ValueError(f"Participant crosses splits: {group}")
            groups[group] = split
    if args.mode == "grouped" and len(args.exclude) < 2:
        raise ValueError("Provide MQ validation and test source UID exclusions.")
    excluded = set()
    for path in args.exclude:
        if path.suffix == ".json":
            excluded.update(v["video_uid"] for v in json.loads(path.read_text())["videos"])
        else:
            excluded.update(path.read_text().split())
    if any(split == "train" and uid in excluded for uid, split in splits.items()):
        raise ValueError("Training split includes MQ holdout source videos.")
    available = ({str(UUID(uid)) for uid in args.available_uids.read_text().split()}
                 if args.available_uids else
                 {p.stem for p in args.raw.glob("*.mp4") if p.stat().st_size > 0})
    missing = splits.keys() - available
    if missing and args.mode == "grouped":
        raise ValueError(f"{len(missing)} source videos are missing.")
    chosen = splits.keys() & available
    result = {}
    for uid, video in narration_items(args.narration):
        if uid in chosen:
            result[uid] = {"split": splits[uid], **labels(narration(video, args.exclude_unsure))}
            if len(result) == len(chosen):
                break
    if not any(r["split"] == "train" and r["positive"] for r in result.values()) or not any(
            r["split"] == "val" and r["positive"] for r in result.values()):
        raise ValueError("Narration labels contain no positives in train or validation.")
    print({split: sum(r["split"] == split for r in result.values()) for split in ("train", "val", "test")})
    write_json(args.work / "segments.json", {"mode": args.mode, "videos": result})


def media_frames(path):
    import cv2

    cap = cv2.VideoCapture(str(path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps < FPS:
            raise ValueError(f"Invalid source fps: {path}: {fps}")
        index, step = -1, 0
        while True:
            target = round((step + .5) / FPS * fps)
            while index < target:
                if not cap.grab():
                    return
                index += 1
            ok, frame = cap.retrieve()
            if not ok:
                raise RuntimeError(f"Could not retrieve frame {index} from {path}")
            yield cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            step += 1
    finally:
        cap.release()


def preprocessed_batches(source, processor, size, workers, prefetch):
    def batches():
        while images := list(itertools.islice(source, size)):
            yield images

    if workers == 0:
        for images in batches():
            yield processor(images=images, return_tensors="pt").pixel_values
        return

    entries = queue.Queue(maxsize=prefetch)
    stop = threading.Event()
    done = object()
    local = threading.local()

    def prepare(images):
        if not hasattr(local, "processor"):
            local.processor = copy.deepcopy(processor)
        return local.processor(images=images, return_tensors="pt").pixel_values

    def publish(item):
        while not stop.is_set():
            try:
                entries.put(item, timeout=.25)
                return True
            except queue.Full:
                continue
        return False

    def produce(pool):
        try:
            for images in batches():
                if stop.is_set() or not publish(pool.submit(prepare, images)):
                    return
        except Exception as exc:
            publish(exc)
        finally:
            publish(done)

    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="siglip-preprocess") as pool:
        decoder = threading.Thread(target=produce, args=(pool,), name="siglip-decode", daemon=True)
        decoder.start()
        try:
            while True:
                entry = entries.get()
                if entry is done:
                    break
                if isinstance(entry, Exception):
                    raise entry
                yield entry.result()
        finally:
            stop.set()
            decoder.join()


@torch.inference_mode()
def extract(args, segments):
    from transformers import AutoImageProcessor, AutoModel

    model = str(args.checkpoint) if args.checkpoint else MODEL
    version = "default"
    if args.checkpoint:
        config = args.checkpoint / "config.json"
        weights = sorted(args.checkpoint.glob("*.safetensors"))
        if not weights or not config.is_file():
            raise ValueError(f"Missing local SigLIP2 config/weights: {args.checkpoint}")
        version = hashlib.sha256(config.read_bytes()).hexdigest()
        version += ":" + ",".join(f"{p.name}:{p.stat().st_size}:{p.stat().st_mtime_ns}" for p in weights)
    directory = args.work / "feats"
    directory.mkdir(exist_ok=True)
    signature = {"model": model, "version": version, "fps": FPS, "dimension": DIM}
    if args.benchmark_frames:
        signature["benchmark_frames"] = args.benchmark_frames
    marker = directory / "encoder.json"
    if marker.exists() and json.loads(marker.read_text()) != signature:
        raise ValueError("Existing feature cache uses a different encoder.")
    if not marker.exists():
        if any(directory.glob("*.npy")):
            raise ValueError("Existing feature cache has no encoder metadata.")
        write_json(marker, signature)
    pending = [(uid, args.raw / f"{uid}.mp4") for uid in segments
               if not (directory / f"{uid}.npy").exists()]
    if not pending:
        return
    processor = AutoImageProcessor.from_pretrained(model, local_files_only=bool(args.checkpoint))
    backbone = AutoModel.from_pretrained(model, local_files_only=bool(args.checkpoint)).to(args.device).eval()
    print(f"Extractor: {args.preprocess_workers} preprocessing workers, batch {args.batch}", flush=True)
    for uid, path in pending:
        if (directory / f"{uid}.npy").exists():
            continue
        chunks = []
        start = time.perf_counter()
        frames = media_frames(path)
        source = itertools.islice(frames, args.benchmark_frames) if args.benchmark_frames else frames
        try:
            for pixels in preprocessed_batches(source, processor, args.batch, args.preprocess_workers, args.prefetch):
                pixels = pixels.to(args.device)
                with torch.autocast("cuda", dtype=torch.float16, enabled=args.device.startswith("cuda")):
                    output = backbone.get_image_features(pixel_values=pixels)
                features = output if torch.is_tensor(output) else output.pooler_output
                if features.ndim != 2 or features.shape[1] != DIM:
                    raise ValueError(f"Expected {DIM} dimensions, got {features.shape}")
                norm = F.normalize(features.float(), dim=-1)
                if not torch.isfinite(norm).all():
                    raise ValueError(f"Non-finite features: {uid}")
                chunks.append(norm.cpu().numpy().astype(np.float16))
        finally:
            frames.close()
        if not chunks:
            raise ValueError(f"No feature frames: {uid}")
        target = directory / f"{uid}.npy"
        with target.with_suffix(".part").open("wb") as f:
            np.save(f, np.concatenate(chunks))
        target.with_suffix(".part").replace(target)
        count = sum(map(len, chunks))
        print(f"{uid}: {count} frames ({count / (time.perf_counter() - start):.1f} frames/s)", flush=True)


class CausalHead(nn.Sequential):
    def __init__(self, width=256, out_channels=1):
        layers = [nn.Conv1d(DIM, width, 1)]
        for dilation in (1, 2, 4, 8):
            layers.extend([nn.ConstantPad1d((2*dilation, 0), 0),
                           nn.Conv1d(width, width, 3, dilation=dilation),
                           nn.GELU(), nn.Dropout(.3)])
        super().__init__(*layers, nn.Conv1d(width, out_channels, 1))

    def forward(self, x):
        return super().forward(x.transpose(1, 2)).squeeze(1)


class StreamingHead:
    """Stateful frame-by-frame execution of a trained ``CausalHead``.

    Each dilated convolution keeps the causal padding history explicitly, so
    ``step`` reproduces the full-sequence ``predict`` output without access to
    future frames. The first call starts from zeros, matching the left padding
    used during training.
    """

    def __init__(self, head, device="cpu"):
        self.device = device
        self.convs = [module for module in head if isinstance(module, nn.Conv1d)]
        if len(self.convs) != 6:
            raise ValueError(f"Expected 6 conv layers in CausalHead, got {len(self.convs)}")
        self.buffers = []
        for conv in self.convs[1:-1]:
            dilation = conv.dilation[0]
            history = dilation * (conv.kernel_size[0] - 1)
            self.buffers.append(
                torch.zeros(1, conv.in_channels, history, device=device))
        self.head = head.eval().to(device)

    @torch.inference_mode()
    def step(self, feature):
        x = torch.as_tensor(np.asarray(feature, dtype=np.float32),
                            device=self.device).view(1, DIM, 1)
        hidden = self.convs[0](x)
        for index, conv in enumerate(self.convs[1:-1]):
            history = self.buffers[index]
            window = torch.cat((history, hidden), dim=2)
            hidden = F.gelu(conv(window))
            self.buffers[index] = window[:, :, -history.shape[2]:]
        logits = self.convs[-1](hidden)
        return float(logits[0, 0, 0].sigmoid().cpu())


def masks(record, n, rich=False, boundary_ignore="outside", pseudo_w=0.5, hard_w=1.0):
    seconds = (np.arange(n) + .5) / FPS
    target, valid = np.zeros(n, np.float32), np.ones(n, bool)
    weight, hard = np.ones(n, np.float32), np.zeros(n, bool)
    for start, end in record["ext"]:
        ext = (seconds >= start) & (seconds < end)
        target[ext], weight[ext] = 1, pseudo_w
    inside = np.zeros(n, bool)
    for start, end in record["positive"]:
        pos = (seconds >= start) & (seconds < end)
        target[pos], weight[pos] = 1, 1
        inside |= pos
        if boundary_ignore == "inside":
            valid &= (abs(seconds-start) > 2) & (abs(seconds-end) > 2)
    if boundary_ignore == "outside":
        for start, end in record["positive"]:
            near = ((seconds >= start - 2) & (seconds < start)) | ((seconds >= end) & (seconds <= end + 2))
            valid &= ~(near & ~inside)
    for start, end in record["rich" if rich else "hard"]:
        hard |= (seconds >= start) & (seconds < end)
    if hard_w != 1.0:
        weight[hard] *= hard_w
    return target, valid, weight, hard


def sample_slice(rng, n, positives, hard, rich, neg_frac=0.34):
    last = max(0, n - 256)
    kind = rng.random()
    anchor = positives if kind < .5 else (hard if rich and kind < .5 + neg_frac else ())
    if len(anchor):
        start = min(last, max(0, int(rng.choice(anchor))-128))
    else:
        start = rng.randint(0, last)
    return slice(start, start+256)


@torch.inference_mode()
def predict(head, features, device):
    head.eval()
    chunks = []
    for start in range(0, len(features), 4096):
        context = max(0, start-30)
        x = torch.from_numpy(np.array(features[context:start+4096], dtype=np.float32)).to(device)
        chunks.append(head(x.unsqueeze(0))[0, start-context:].sigmoid().cpu().numpy())
    return np.concatenate(chunks)[LOOK:]


def read_features(work, segments):
    result = {}
    for uid in segments:
        data = np.load(work / "feats" / f"{uid}.npy", mmap_mode="r", allow_pickle=False)
        if data.ndim != 2 or data.shape[1] != DIM or len(data) <= LOOK:
            raise ValueError(f"Invalid feature shape for {uid}: {data.shape}")
        result[uid] = data
    return result


def fit(args, segments, data, name, seed):
    from sklearn.metrics import average_precision_score

    random.seed(seed)
    torch.manual_seed(seed)
    rng = random.Random(seed)
    head = CausalHead().to(args.device)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=.05)
    rich = name == "rich"
    override = getattr(args, "mil_w", None)
    mil = (override if override is not None and name in ("mil07", "mil05")
           else {"mil07": .7, "mil05": .5}.get(name, 0.))
    train = {uid: masks(r, len(data[uid]), rich, args.boundary_ignore,
                        args.pseudo_w, args.hard_w)
             for uid, r in segments.items() if r["split"] == "train"}
    val = {uid: masks(r, len(data[uid]), False, args.boundary_ignore,
                      args.pseudo_w, args.hard_w)
           for uid, r in segments.items() if r["split"] == "val"}
    positives = sum(float(y[v].sum()) for y, v, _, _ in train.values())
    total = sum(int(v.sum()) for _, v, _, _ in train.values())
    if not 0 < positives < total:
        raise ValueError("Training needs positive and negative frames after boundary masking.")
    if not any(y[:len(y)-LOOK][v[:len(v)-LOOK]].any() for y, v, _, _ in val.values()):
        raise ValueError("Validation has no positive frames after boundary masking.")
    pos_weight = torch.tensor((total-positives)/positives, device=args.device)
    best = -1.
    history = []
    for epoch in range(args.epochs):
        head.train()
        trained, amount = 0, 0.
        uids = list(train)
        rng.shuffle(uids)
        windows = []
        for uid in uids:
            y, valid, weight, hard = train[uid]
            n = len(y)-LOOK
            for _ in range(3):
                span = sample_slice(rng, n, np.flatnonzero((y[:n]>0)&valid[:n]),
                                    np.flatnonzero(hard[:n]), rich, args.neg_frac)
                lo, hi = span.start, min(n, span.stop)
                windows.append((uid, lo, hi))

        for index in range(0, len(windows), args.head_batch):
            batch = windows[index:index+args.head_batch]
            x = np.zeros((len(batch), 256+LOOK, DIM), np.float32)
            target = np.zeros((len(batch), 256), np.float32)
            active = np.zeros_like(target, dtype=bool)
            weights = np.zeros_like(target)
            for b, (uid, lo, hi) in enumerate(batch):
                y, valid, weight, _ = train[uid]
                length = hi-lo
                x[b, :length+LOOK] = data[uid][lo:hi+LOOK]
                target[b, :length] = y[lo:hi]
                active[b, :length] = valid[lo:hi]
                weights[b, :length] = weight[lo:hi]
            if not active.any():
                continue
            x, y, valid, weight = (torch.from_numpy(v).to(args.device) for v in (x,target,active,weights))
            logits = head(x)[:, LOOK:]
            loss = (F.binary_cross_entropy_with_logits(logits[valid], y[valid],
                                                       pos_weight=pos_weight, reduction="none") * weight[valid]).mean()
            if mil:
                eligible = valid.any(dim=1)
                top = logits[eligible].masked_fill(~valid[eligible], float("-inf")).max(dim=1).values
                bag = ((y[eligible] > .5) & valid[eligible]).any(dim=1).float()
                loss = (1-mil)*loss + mil*F.binary_cross_entropy_with_logits(top, bag)
            if not torch.isfinite(loss):
                raise ValueError(f"Non-finite loss: {name} seed {seed}")
            opt.zero_grad()
            loss.backward()
            opt.step()
            trained += 1
            amount += loss.item()
        if not trained:
            raise ValueError(f"No eligible training windows: {name} seed {seed}")
        scores, truth = [], []
        event_tp = event_fp = event_gt = 0
        for uid, (y, valid, _, _) in val.items():
            pred = predict(head, data[uid], args.device)
            scores.extend(pred[valid[:len(pred)]])
            truth.extend(y[:len(pred)][valid[:len(pred)]])
            if getattr(args, "select_event", False):
                duration = len(pred) / FPS + LOOK / FPS
                gt = merge([(max(0., a), min(duration, b))
                            for a, b in segments[uid]["positive"]], 30)
                alerts = decode(pred, .8, .4)
                hit = [any(x <= b + 10 and y >= a - 2 for x, y in alerts)
                       for a, b in gt]
                event_gt += len(gt)
                event_tp += sum(hit)
                event_fp += sum(not any(x <= b + 10 and y >= a - 2 for a, b in gt)
                                for x, y in alerts)
        ap = float(average_precision_score(truth, scores))
        event_f1 = (2 * event_tp / (2 * event_tp + event_fp + event_gt - event_tp)
                    if event_gt else 0.)
        row = {"epoch": epoch+1, "loss": amount/trained, "validation_frame_ap": ap}
        if getattr(args, "select_event", False):
            row["validation_event_f1"] = event_f1
        history.append(row)
        print(name, seed, history[-1], flush=True)
        score = event_f1 if getattr(args, "select_event", False) else ap
        if score > best:
            best = score
            checkpoint = args.work / f"head_{name}_{seed}.pt"
            temporary = checkpoint.with_suffix(".part")
            torch.save({key: tensor.detach().cpu() for key, tensor in head.state_dict().items()}, temporary)
            temporary.replace(checkpoint)
    write_json(args.work / f"metrics_{name}_{seed}.json", history)


def expand(record, scores):
    seconds = (np.arange(len(scores))+.5)/FPS
    positive, hard = record["positive"], record["rich"]
    allowed = scores > .9
    for start,end in hard:
        allowed &= ~((seconds >= start)&(seconds < end))
    new_ranges = []
    for start,end in positive:
        left,right = np.searchsorted(seconds, [start,end])
        lo,hi = left,right
        while lo > 0 and left-lo < 120 and allowed[lo-1]:
            lo -= 1
        while hi < len(scores) and hi-right < 120 and allowed[hi]:
            hi += 1
        if lo < left:
            new_ranges.append([lo/FPS,start])
        if hi > right:
            new_ranges.append([end,hi/FPS])
    merged = merge(new_ranges)
    # Subtract all original positives even if two extended intervals meet.
    for start, end in positive:
        merged = [(a,b) for l,r in merged
                  for a,b in ((l,min(r,start)),(max(l,end),r)) if b>a]
    return merged


def load_head(args, name, seed):
    head = CausalHead()
    head.load_state_dict(torch.load(args.work / f"head_{name}_{seed}.pt", map_location="cpu", weights_only=True))
    return head.to(args.device)


def train_all(args, segments):
    data = read_features(args.work, segments)
    if args.profile == "base":
        fit(args, segments, data, "base", 0)
        return
    fit(args, segments, data, "base", 0)
    head = load_head(args, "base", 0)
    extended = {uid: {**record, "ext": expand(record, predict(head, data[uid], args.device))
                     if record["split"] == "train" else []}
                for uid,record in segments.items()}
    write_json(args.work / "segments_ext.json", extended)
    for name in ("pseudo", "rich", "mil07", "mil05"):
        for seed in (0, 1, 2):
            fit(args, extended if name == "pseudo" else segments, data, name, seed)


def smooth_probability(probability, smoothing="ma:9"):
    """Causal smoothing used before hysteresis. Supported: ma:k, ema:a, median:k, tri:k, none."""
    p = np.asarray(probability, dtype=np.float64)
    kind, _, value = smoothing.partition(":")
    if kind == "none":
        return p
    if kind == "ema":
        alpha = float(value)
        out = np.empty(len(p), dtype=np.float64)
        acc = p[0] if len(p) else 0.
        for index, score in enumerate(p):
            acc = score if index == 0 else alpha * score + (1 - alpha) * acc
            out[index] = acc
        return out
    window = int(value) if value else 9
    if kind == "ma":
        prefix = np.r_[0., np.cumsum(p)]
        index = np.arange(len(p))
        left = np.maximum(0, index - window + 1)
        return (prefix[index + 1] - prefix[left]) / (index + 1 - left)
    if kind == "median":
        return np.array([np.median(p[max(0, i - window + 1):i + 1]) for i in range(len(p))])
    if kind == "tri":
        weights = np.arange(1, window + 1, dtype=np.float64)
        weights /= weights.sum()
        out = np.empty(len(p), dtype=np.float64)
        for index in range(len(p)):
            left = max(0, index - window + 1)
            w = weights[window - (index - left + 1):]
            out[index] = np.dot(p[left:index + 1], w / w.sum())
        return out
    raise ValueError(f"Unknown smoothing: {smoothing}")


def decode(probability, high, low, warmup=0, smoothing="ma:9"):
    smoothed = smooth_probability(probability, smoothing)
    prefix = np.r_[0., np.cumsum(smoothed, dtype=np.float64)]
    start = None
    events = []
    for j in range(len(smoothed)):
        p = smoothed[j]
        time = (j+.5)/FPS
        if start is None and time >= warmup and p >= high:
            start = time
        elif start is not None and p < low:
            if time-start >= 3:
                events.append((start,time))
            start = None
    end = len(smoothed)/FPS
    if start is not None and end-start >= 3:
        events.append((start,end))
    return merge(events, 5)


class StreamingDecoder:
    """Frame-by-frame form of ``decode`` for the real-time path.

    ``decode`` is already causal; this class keeps only the rolling window and
    the hysteresis state so an online caller can feed one score at a time and
    emit an alert as soon as its end is observed.
    """

    def __init__(self, high, low, warmup=0, merge_gap=5, smoothing="ma:9"):
        self.high = float(high)
        self.low = float(low)
        self.warmup = float(warmup)
        self.merge_gap = float(merge_gap)
        self.smoothing = smoothing
        self.kind, _, self.value = smoothing.partition(":")
        self.window = []
        self.ema = None
        self.start = None
        self.events = []
        self.frames = 0

    def push(self, score):
        score = float(score)
        self.window.append(score)
        if self.kind == "none":
            p = score
        elif self.kind == "ema":
            alpha = float(self.value or 0.2)
            self.ema = score if self.ema is None else alpha * score + (1 - alpha) * self.ema
            p = self.ema
        else:
            window = int(self.value or 9)
            if len(self.window) > window:
                self.window.pop(0)
            if self.kind == "ma":
                p = sum(self.window) / len(self.window)
            elif self.kind == "median":
                p = float(np.median(self.window))
            elif self.kind == "tri":
                weights = np.arange(1, len(self.window) + 1, dtype=np.float64)
                p = float(np.dot(self.window, weights / weights.sum()))
            else:
                raise ValueError(f"Unknown smoothing: {self.smoothing}")
        time = (self.frames + .5) / FPS
        emitted = []
        if self.start is None and time >= self.warmup and p >= self.high:
            self.start = time
        elif self.start is not None and p < self.low:
            if time - self.start >= 3:
                emitted.append((self.start, time))
                self.events.append((self.start, time))
            self.start = None
        self.frames += 1
        return emitted

    def finish(self):
        end = self.frames / FPS
        if self.start is not None and end - self.start >= 3:
            self.events.append((self.start, end))
            self.start = None
        return merge(self.events, self.merge_gap)

    def run(self, probability):
        for score in probability:
            self.push(score)
        return self.finish()


def decode_hsmm(probability, q=3e-6, mu=5.0, sigma=0.9, merge_gap=5.0):
    """Offline HSMM/Viterbi correction over the ensemble probability.

    Two states: background and eating. A transition into an eating segment
    pays ``-log(q)``; the segment duration follows a log-normal prior with
    median ``mu`` seconds and log standard deviation ``sigma``. The observation
    model is a Bernoulli likelihood on ``probability``, and Viterbi finds the
    globally best alternating segmentation. This reconstructs the behaviour
    specified by the manual (q, mu, sigma and post-hoc only); the original
    implementation was not available, so the exact duration family is ours.
    """
    p = np.clip(np.asarray(probability, dtype=np.float64), 1e-6, 1 - 1e-6)
    logit = np.log(p / (1 - p))
    n = len(logit)
    if n == 0:
        return []
    prefix = np.r_[0., np.cumsum(logit)]
    max_duration = max(1, min(int(round(mu * math.exp(4 * sigma) * FPS)), int(120 * FPS)))
    durations = np.arange(1, max_duration + 1)
    seconds = durations / FPS
    duration_prior = (-0.5 * ((np.log(seconds) - math.log(mu)) / sigma) ** 2
                      - np.log(seconds * sigma * math.sqrt(2 * math.pi)))
    start_penalty = -math.log(q)
    dp = np.full(n + 1, -1e300, dtype=np.float64)
    back = np.zeros(n + 1, dtype=np.int64)
    dp[0] = 0.
    for t in range(1, n + 1):
        best, best_duration = dp[t - 1], 0
        m = min(max_duration, t)
        values = (dp[t - durations[:m]]
                  + (prefix[t] - prefix[t - durations[:m]])
                  + duration_prior[:m] - start_penalty)
        j = int(np.argmax(values))
        if float(values[j]) > best:
            best, best_duration = float(values[j]), int(durations[j])
        dp[t] = best
        back[t] = best_duration
    events = []
    t = n
    while t > 0:
        d = int(back[t])
        if d == 0:
            t -= 1
        else:
            events.append(((t - d + .5) / FPS, (t - .5) / FPS))
            t -= d
    events.reverse()
    return merge(events, merge_gap) if merge_gap > 0 else events


def replay(args, segments):
    data = read_features(args.work, segments)
    if not any(record["split"] == args.eval_split for record in segments.values()):
        raise ValueError(f"No videos in split {args.eval_split}.")
    heads = {tag: [load_head(args, tag, seed) for seed in (0,1,2)]
             for tag in ("pseudo","rich","mil07","mil05")}
    profiles = {"default": ("mil07",.8,.4), "sensitive": ("mil05",.7,.35),
                "quiet": ("mil07",.85,.42), "very_quiet": ("mil07",.9,.45)}
    if args.post == "hsmm":
        profiles = {"default": ("mil07", None, None),
                    "sensitive": ("mil05", None, None)}
    counts = {name: {"matched":0,"gt":0,"false":0,"negative_sec":0.,"gt_sec":0.,
                     "covered_sec":0.,"delays":[]} for name in profiles}
    csv_rows = []
    cache = args.work / f"scores_{args.eval_split}"
    cache.mkdir(exist_ok=True)
    for uid,record in segments.items():
        if record["split"] != args.eval_split:
            continue
        probabilities = {tag: [predict(head,data[uid],args.device) for head in group]
                         for tag,group in heads.items()}
        for tag, group in probabilities.items():
            for seed, values in enumerate(group):
                np.save(cache / f"{uid}_{tag}_s{seed}.npy", values)
        duration = len(data[uid])/FPS
        truth = merge([(max(0.,a),min(duration,b)) for a,b in record["positive"]],30)
        for name,(mil,high,low) in profiles.items():
            p = (sum(probabilities["pseudo"]+probabilities["rich"]) + 2*sum(probabilities[mil]))/12
            np.save(cache/f"{uid}_{name}.npy", p)
            if args.post == "hsmm":
                alerts = decode_hsmm(p, args.hsmm_q, args.hsmm_mu,
                                     args.hsmm_sigma, args.hsmm_merge)
            else:
                alerts = decode(p,high,low,args.warmup,args.smoothing)
            delays = [min(hits)-a for a,b in truth
                      if (hits := [x for x,y in alerts if x <= b+10 and y >= a-2])]
            stat = counts[name]
            stat["matched"] += len(delays)
            stat["gt"] += len(truth)
            stat["delays"].extend(delays)
            stat["false"] += sum(not any(x <= b+10 and y >= a-2 for a,b in truth) for x,y in alerts)
            truth_duration = sum(b-a for a,b in truth)
            stat["gt_sec"] += truth_duration
            stat["negative_sec"] += duration - truth_duration
            stat["covered_sec"] += sum(max(0., min(b,y)-max(a,x))
                                       for a,b in truth for x,y in alerts)
            csv_rows.extend((uid,name,a,b,a+LOOK/FPS) for a,b in alerts)
    suffix = args.suffix or ""
    with (args.work/f"alerts_{args.eval_split}{suffix}.csv").open("w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(("video_uid","profile","event_start_sec","event_end_sec","earliest_score_available_sec"))
        writer.writerows(csv_rows)
    for stat in counts.values():
        delays = stat.pop("delays")
        stat["recall"] = stat["matched"]/stat["gt"] if stat["gt"] else None
        stat["coverage"] = stat["covered_sec"]/stat["gt_sec"] if stat["gt_sec"] else None
        stat["fa_per_hour"] = stat["false"]*3600/stat["negative_sec"] if stat["negative_sec"]>0 else None
        stat["event_delay_p90_sec"] = float(np.percentile(delays,90)) if delays else None
    write_json(args.work/f"replay_{args.eval_split}{suffix}.json",counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare","extract","train","replay","run"))
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--available-uids", type=Path,
                        help="Prepare from a verified remote media inventory.")
    parser.add_argument("--narration", type=Path)
    parser.add_argument("--split", type=Path)
    parser.add_argument("--exclude-unsure", action="store_true",
                        help="Drop narrations containing #unsure (the legacy 139-label convention).")
    parser.add_argument("--exclude", action="append", type=Path, default=[])
    parser.add_argument("--mode", choices=("development","grouped"), default="grouped")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--preprocess-workers", type=int, default=3)
    parser.add_argument("--prefetch", type=int, default=5)
    parser.add_argument("--benchmark-frames", type=int,
                        help="Cap extraction per video in an isolated timing cache.")
    parser.add_argument("--head-batch", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--profile", choices=("base","all"), default="all")
    parser.add_argument("--pseudo-w", type=float, default=0.5,
                        help="Loss weight for expanded pseudo-positive frames.")
    parser.add_argument("--hard-w", type=float, default=1.0,
                        help="Loss weight multiplier for hard-negative frames.")
    parser.add_argument("--neg-frac", type=float, default=0.34,
                        help="Extra fraction of rich-head windows anchored on hard negatives.")
    parser.add_argument("--mil-w", type=float, default=None,
                        help="Override MIL loss weight for mil07/mil05 heads; default keeps 0.7/0.5.")
    parser.add_argument("--select-event", action="store_true",
                        help="Select the best checkpoint by validation event F1 instead of frame AP.")
    parser.add_argument("--eval-split", choices=("val","test"), default="test")
    parser.add_argument("--warmup", type=float, default=0)
    parser.add_argument("--smoothing", default="ma:9",
                        help="Causal score smoothing before hysteresis: ma:9, ema:0.2, median:9, tri:9, none.")
    parser.add_argument("--post", choices=("hysteresis", "hsmm"), default="hysteresis",
                        help="Offline post-processing: real-time hysteresis or HSMM correction.")
    parser.add_argument("--hsmm-q", type=float, default=3e-6,
                        help="HSMM event-start prior (default 3e-6).")
    parser.add_argument("--hsmm-mu", type=float, default=5.0,
                        help="HSMM log-normal duration median in seconds (default 5).")
    parser.add_argument("--hsmm-sigma", type=float, default=0.9,
                        help="HSMM log-normal duration log standard deviation (default 0.9).")
    parser.add_argument("--hsmm-merge", type=float, default=5.0,
                        help="Merge HSMM events separated by at most this many seconds.")
    parser.add_argument("--suffix", default="",
                        help="Suffix for replay/alerts output files, e.g. _hsmm.")
    parser.add_argument("--boundary-ignore", choices=("outside", "inside", "none"), default="outside",
                        help="Ignore ambiguous frames near positive boundaries. The legacy code used 'inside'.")
    args=parser.parse_args()
    if args.preprocess_workers < 0 or args.prefetch < 1:
        parser.error("Worker count must be nonnegative and prefetch must be positive.")
    if args.benchmark_frames is not None and (args.stage != "extract" or args.benchmark_frames < 1):
        parser.error("A positive --benchmark-frames is only valid for extract.")
    if args.available_uids and args.stage != "prepare":
        parser.error("--available-uids is only for the prepare stage.")
    if min(args.batch,args.head_batch,args.epochs) < 1 or args.warmup < 0:
        parser.error("Batch sizes and epochs must be positive. Warm-up must be nonnegative.")
    if args.post == "hsmm" and (args.hsmm_q <= 0 or args.hsmm_mu <= 0
                                or args.hsmm_sigma <= 0 or args.hsmm_merge < 0):
        parser.error("HSMM q, mu and sigma must be positive; merge must be nonnegative.")
    if args.pseudo_w < 0 or args.hard_w < 0 or not 0 <= args.neg_frac <= 0.5:
        parser.error("pseudo/hard weights must be nonnegative and neg-frac must be in [0, 0.5].")
    if args.mil_w is not None and not 0 <= args.mil_w <= 1:
        parser.error("mil-w must be in [0, 1].")
    torch.set_num_threads(2)
    args.work.mkdir(parents=True,exist_ok=True)
    if args.stage in ("prepare","run"):
        if not (args.raw or args.available_uids) or not (args.narration and args.split):
            parser.error("Preparing data requires --raw or --available-uids, plus --narration and --split.")
        prepare(args)
    if args.stage == "prepare":
        return
    segments=json.loads((args.work/"segments.json").read_text())["videos"]
    marker = args.work / "feats" / "encoder.json"
    if args.stage in ("train", "replay") and marker.exists() and "benchmark_frames" in json.loads(marker.read_text()):
        parser.error("Training and replay require full-length features, not a timing cache.")
    if args.stage in ("extract","run"):
        if not args.raw:
            parser.error("Extraction requires --raw.")
        extract(args,segments)
    if args.stage in ("train","run"):
        train_all(args,segments)
    if args.stage=="replay":
        replay(args,segments)


if __name__=="__main__":
    main()
