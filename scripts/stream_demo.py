"""Streaming real-time demo for the 9-head SigLIP2-TCN eating/drinking model.

Each frame is encoded once at 2 fps, nine stateful TCN heads run frame by frame,
and the causal hysteresis decoder produces triggers as soon as their end is seen.
Use a video file or a webcam index as ``--source``.
"""
import argparse
import csv
import json
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoImageProcessor, AutoModel

import siglip2_tcn_reproduce as pipeline

PROFILES = {
    "default": ("mil07", .80, .40),
    "sensitive": ("mil05", .70, .35),
    "quiet": ("mil07", .85, .42),
    "very_quiet": ("mil07", .90, .45),
    "ema": ("mil07", .70, .40),
}
WEIGHTS = [1, 1, 1, 1, 1, 1, 2, 2, 2]


def resolve_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_heads(model_dir, profile, device):
    mil = PROFILES[profile][0]
    tags = ["pseudo", "pseudo", "pseudo", "rich", "rich", "rich",
            mil, mil, mil]
    heads = []
    for index, (tag, seed) in enumerate(
            [(t, s) for t in ("pseudo", "rich", mil) for s in (0, 1, 2)]):
        path = model_dir / f"head_{tag}_{seed}.pt"
        if not path.exists():
            raise FileNotFoundError(path)
        head = pipeline.CausalHead()
        head.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        heads.append((pipeline.StreamingHead(head, device), WEIGHTS[index]))
    return heads


def load_encoder(encoder_dir, device):
    processor = AutoImageProcessor.from_pretrained(str(encoder_dir), local_files_only=True)
    backbone = AutoModel.from_pretrained(str(encoder_dir), local_files_only=True).to(device).eval()
    return processor, backbone


@torch.inference_mode()
def encode_frame(processor, backbone, rgb, device):
    pixels = processor(images=[rgb], return_tensors="pt").pixel_values.to(device)
    if device.type == "cuda":
        with torch.autocast("cuda", dtype=torch.float16, enabled=True):
            output = backbone.get_image_features(pixel_values=pixels)
    else:
        output = backbone.get_image_features(pixel_values=pixels)
    features = output if torch.is_tensor(output) else output.pooler_output
    norm = F.normalize(features.float(), dim=-1)
    return norm.squeeze(0).cpu().numpy().astype(np.float16)


def annotate(frame, text, active, score, event_text):
    image = cv2.resize(frame, (960, 540))
    color = (40, 40, 220) if active else (40, 160, 40)
    cv2.rectangle(image, (0, 0), (959, 52), color, -1)
    cv2.putText(image, text, (14, 24), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(image, f"score {score:.3f}", (14, 46), cv2.FONT_HERSHEY_SIMPLEX, .48, (255, 255, 255), 1, cv2.LINE_AA)
    if event_text:
        cv2.rectangle(image, (16, 74), (520, 112), (20, 20, 20), -1)
        cv2.putText(image, event_text, (24, 98), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 230, 120), 1, cv2.LINE_AA)
    return image


class H264Writer:
    """Write BGR frames to a QuickTime-friendly H.264 MP4 via ffmpeg."""

    def __init__(self, path, fps, size):
        import imageio_ffmpeg
        self.proc = subprocess.Popen(
            [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
             "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
             "-s", f"{size[0]}x{size[1]}", "-r", str(fps), "-i", "-", "-an",
             "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
             "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)],
            stdin=subprocess.PIPE)

    def write(self, frame):
        self.proc.stdin.write(frame.tobytes())

    def release(self):
        if self.proc is not None:
            self.proc.stdin.close()
            self.proc.wait()
            self.proc = None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="Video path or webcam index, e.g. 0.")
    parser.add_argument("--model-dir", type=Path, default=Path("models/siglip2_tcn_421"))
    parser.add_argument("--encoder", type=Path, default=Path("models/siglip2_so400m_384"))
    parser.add_argument("--profile", choices=tuple(PROFILES), default="default")
    parser.add_argument("--smoothing", default=None,
                        help="Causal smoothing: ma:9, ema:0.2, median:9, tri:9, none. "
                             "Defaults to ema:0.2 for the ema profile, ma:9 otherwise.")
    parser.add_argument("--high", type=float, help="Override the profile's enter threshold.")
    parser.add_argument("--low", type=float, help="Override the profile's exit threshold.")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-seconds", type=float, default=0., help="0 means whole video.")
    parser.add_argument("--no-pace", action="store_true", help="Do not sleep to real time for video files.")
    parser.add_argument("--display", action="store_true", help="Open an OpenCV window.")
    parser.add_argument("--output", type=Path, help="Annotated 2 fps output video.")
    parser.add_argument("--csv", type=Path, help="Write emitted triggers to CSV.")
    parser.add_argument("--features", type=Path,
                        help="Optional precomputed (T,1152) feature file; skips the encoder for a cached demo.")
    parser.add_argument("--warmup", type=float, default=0.)
    args = parser.parse_args()
    device = resolve_device(args.device)
    _, high, low = PROFILES[args.profile]
    smoothing = args.smoothing or ("ema:0.2" if args.profile == "ema" else "ma:9")
    if args.high is not None:
        high = args.high
    if args.low is not None:
        low = args.low
    print(f"device={device} profile={args.profile} smoothing={smoothing} "
          f"high={high} low={low} model={args.model_dir}", flush=True)
    cached = np.load(args.features) if args.features else None
    if cached is not None:
        print(f"cached features={args.features} shape={cached.shape} (encoder skipped)", flush=True)
        processor = backbone = None
    else:
        processor, backbone = load_encoder(args.encoder, device)
    heads = load_heads(args.model_dir, args.profile, device)
    decoder = pipeline.StreamingDecoder(high, low, warmup=args.warmup,
                                        smoothing=smoothing)
    scores = []
    events = []
    processing_times = []
    writer = None
    webcam = args.source.isdigit()
    cap = cv2.VideoCapture(int(args.source)) if webcam else None
    if webcam:
        if not cap.isOpened():
            raise SystemExit(
                f"Could not open camera {args.source}. Check macOS camera permission, "
                "that no other app is using it, or run a video with --source <file>.")
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        frames = None
    else:
        frames = pipeline.media_frames(Path(args.source))
    started = time.perf_counter()
    writer_kind = None
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        try:
            writer = H264Writer(args.output, pipeline.FPS, (960, 540))
            writer_kind = "h264"
        except Exception:
            writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*"mp4v"), pipeline.FPS, (960, 540))
            writer_kind = "mp4v"
            print("warning: imageio-ffmpeg unavailable; wrote MPEG-4 Part 2 (QuickTime may not open it)", flush=True)
    next_webcam = 0.
    index = 0
    try:
        while True:
            if webcam:
                ok, frame = cap.read()
                if not ok:
                    break
                now = time.perf_counter() - started
                if now < next_webcam:
                    time.sleep(min(.05, next_webcam - now))
                    continue
                next_webcam = now + 1. / pipeline.FPS
            else:
                try:
                    rgb_frame = next(frames)
                except StopIteration:
                    break
                frame = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR)
            source_time = (index + .5) / pipeline.FPS
            if args.max_seconds and source_time > args.max_seconds:
                break
            if not webcam and not args.no_pace:
                wait = source_time - (time.perf_counter() - started)
                if wait > 0:
                    time.sleep(wait)
            start = time.perf_counter()
            if cached is not None:
                if index >= len(cached):
                    break
                feature = cached[index]
            else:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                feature = encode_frame(processor, backbone, rgb, device)
            values = [float(stream.step(feature)) for stream, _ in heads]
            score = sum(w * v for (_, w), v in zip(heads, values)) / sum(WEIGHTS)
            processing_times.append(time.perf_counter() - start)
            if index >= pipeline.LOOK:
                target_index = index - pipeline.LOOK
                scores.append(score)
                emitted = decoder.push(score)
                for event in emitted:
                    events.append(event)
                    print(f"TRIGGER end target={event[0]:.2f}-{event[1]:.2f}s "
                          f"available={event[1] + pipeline.LOOK / pipeline.FPS:.2f}s "
                          f"score={score:.3f}", flush=True)
            else:
                target_index = None
            active = decoder.start is not None
            now = (index + .5) / pipeline.FPS
            event_text = ""
            if active:
                event_text = f"TRIGGER START {decoder.start + pipeline.LOOK / pipeline.FPS:.2f}s"
            elif events:
                a, b = events[-1]
                event_text = f"last {a:.2f}-{b:.2f}s"
            overlay = annotate(frame, f"t={now:.2f}s  {'EATING' if active else 'quiet'}", active, score, event_text)
            if writer is not None:
                writer.write(overlay)
            if args.display:
                cv2.imshow("SigLIP2-TCN streaming demo", overlay)
                if cv2.waitKey(1) & 0xFF == 27:
                    break
            if active or (events and events[-1][1] >= now - .6) or index % 4 == 0:
                print(f"t={now:.2f}s p={score:.3f} active={active} "
                      f"proc={processing_times[-1] * 1000:.0f}ms", flush=True)
            index += 1
    finally:
        events.extend(decoder.finish())
        if writer is not None:
            writer.release()
        if cap is not None:
            cap.release()
        if args.display:
            cv2.destroyAllWindows()
    # merge newly completed events and write artifacts
    events = pipeline.merge(events, 5)
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(("profile", "event_start_sec", "event_end_sec", "earliest_score_available_sec"))
            for a, b in events:
                w.writerow((args.profile, f"{a:.3f}", f"{b:.3f}", f"{a + pipeline.LOOK / pipeline.FPS:.3f}"))
    elapsed = time.perf_counter() - started
    total_frames = index
    avg_proc = float(np.mean(processing_times)) if processing_times else 0.
    summary = {
        "profile": args.profile, "smoothing": smoothing,
        "high": high, "low": low, "device": str(device), "frames": total_frames,
        "video_seconds": total_frames / pipeline.FPS, "wall_seconds": round(elapsed, 2),
        "avg_proc_ms": round(avg_proc * 1000, 1),
        "realtime_factor": round((total_frames / pipeline.FPS) / max(elapsed, 1e-6), 2),
        "triggers": len(events), "events": events,
    }
    if args.output:
        summary["output"] = str(args.output)
        summary["output_codec"] = writer_kind
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
