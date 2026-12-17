"""RK3588 board-side inference service for the eating-trigger web demo.

Exposes /api/health, /api/frame and /api/reset. A frame is decoded with Pillow,
run through the SigLIP2 RKNN vision tower, L2-normalized, passed through the
numpy TCN heads, then causal MA/EMA smoothing and hysteresis decoding.
"""
import argparse
import base64
import ctypes as C
import io
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
from PIL import Image

from rknn_ctypes import CTX, InputOutputNum, TensorAttr, RKInput, RKOutput, bind
from tcn_numpy import NumpyHead

FPS, LOOK = 2, 4
WEIGHTS = [1, 1, 1, 1, 1, 1, 2, 2, 2]
PROFILE_HEADS = {"default": "mil07", "quiet": "mil07", "very_quiet": "mil07", "ema": "mil07", "sensitive": "mil05"}
SESSIONS = {}
LOCK = threading.Lock()
RUNTIME = None


class Smoother:
    def __init__(self, spec):
        kind, _, value = (spec or "ma:9").partition(":")
        self.kind = kind
        self.value = float(value) if value else None
        self.window = []
        self.ema = None

    def push(self, score):
        score = float(score)
        if self.kind == "none":
            return score
        if self.kind == "ema":
            alpha = self.value or 0.2
            self.ema = score if self.ema is None else alpha * score + (1 - alpha) * self.ema
            return self.ema
        window = int(self.value or 9)
        self.window.append(score)
        if len(self.window) > window:
            self.window.pop(0)
        if self.kind == "ma":
            return sum(self.window) / len(self.window)
        if self.kind == "median":
            return float(np.median(self.window))
        if self.kind == "tri":
            weights = np.arange(1, len(self.window) + 1, dtype=np.float64)
            return float(np.dot(self.window, weights / weights.sum()))
        return score


class Decoder:
    """Wall-clock event times; durations and gaps stay in 2 fps frame units."""

    def __init__(self, high, low, smoothing):
        self.high = float(high)
        self.low = float(low)
        self.smoother = Smoother(smoothing)
        self.start_index = None
        self.start_wall = None
        self.frames = 0
        self.events = []

    def push(self, score, wall):
        probability = self.smoother.push(score)
        emitted = []
        if self.start_index is None and probability >= self.high:
            self.start_index = self.frames
            self.start_wall = wall
        elif self.start_index is not None and probability < self.low:
            if self.frames - self.start_index >= 6:
                event = [self.start_wall, wall]
                emitted.append(event)
                self.events.append(event)
            self.start_index = None
            self.start_wall = None
        self.frames += 1
        return emitted


class Session:
    def __init__(self, profile, smoothing, high, low):
        self.profile = profile
        self.smoothing = smoothing
        self.high = high
        self.low = low
        self.heads = RUNTIME.make_heads(profile)
        self.decoder = Decoder(high, low, smoothing)
        self.frames = 0

    def push(self, rgb, wall):
        feature = RUNTIME.infer(rgb)
        values = [float(head.step(feature)) for head, _ in self.heads]
        score = sum(weight * value for (_, weight), value in zip(self.heads, values)) / sum(
            weight for _, weight in self.heads)
        emitted = []
        if self.frames >= LOOK:
            emitted = self.decoder.push(score, wall)
        active = self.decoder.start_index is not None
        start = self.decoder.start_wall
        frames = self.frames
        self.frames += 1
        return {
            "profile": self.profile,
            "smoothing": self.smoothing,
            "high": self.high,
            "low": self.low,
            "frame": frames,
            "score": round(score, 4) if frames >= LOOK else None,
            "active": active,
            "start_target": round(start, 3) if start is not None else None,
            "start_available": round(start, 3) if start is not None else None,
            "events": [[round(a, 3), round(b, 3)] for a, b in emitted],
            "all_events": [[round(a, 3), round(b, 3)] for a, b in self.decoder.events],
            "backend": "rk3588",
            "device": "rk3588",
        }


class Runtime:
    def __init__(self, library, model, tcn_path):
        self.library = Path(library)
        self.model = Path(model)
        self.model_path = str(self.model)
        self.lock = threading.Lock()
        self.tcn_weights = np.load(tcn_path)
        self.lib = bind(self.library)
        self.ctx = CTX()
        started = time.monotonic()
        code = self.lib.rknn_init(C.byref(self.ctx), C.cast(C.c_char_p(self.model_path.encode()), C.c_void_p), 0, 8, None)
        if code != 0:
            raise RuntimeError(f"rknn_init {code}")
        self.lib.rknn_set_core_mask(self.ctx, 7)
        counts = InputOutputNum()
        self.lib.rknn_query(self.ctx, 0, C.byref(counts), C.sizeof(counts))
        self.inputs, self.outputs = [], []
        for query, count, collection in ((1, counts.n_input, self.inputs), (2, counts.n_output, self.outputs)):
            for index in range(count):
                attr = TensorAttr(); attr.index = index
                self.lib.rknn_query(self.ctx, query, C.byref(attr), C.sizeof(attr))
                collection.append(attr)
        self.load_seconds = round(time.monotonic() - started, 2)
        self.ready = True

    def make_heads(self, profile):
        tag = PROFILE_HEADS.get(profile, "mil07")
        heads = []
        index = 0
        for name in ("pseudo", "rich", tag):
            for seed in (0, 1, 2):
                weights = {k.split(".", 1)[1]: self.tcn_weights[f"{name}_{seed}.{k.split('.', 1)[1]}"]
                           for k in self.tcn_weights.files if k.startswith(f"{name}_{seed}.")}
                heads.append((NumpyHead(weights), WEIGHTS[index]))
                index += 1
        return heads

    def infer(self, rgb):
        image = Image.fromarray(rgb).resize((384, 384), Image.Resampling.BILINEAR)
        if self.inputs[0].type == 3:
            # INT8 model built with mean/std: feed uint8 NHWC RGB.
            pixel = np.ascontiguousarray(np.asarray(image, dtype=np.uint8))
            input_type, input_fmt = 3, 1
        else:
            array = np.asarray(image, dtype=np.float32) / 255.0
            array = (array - 0.5) / 0.5
            pixel = np.ascontiguousarray(array.transpose(2, 0, 1)[None, ...], dtype=np.float32)
            input_type, input_fmt = 0, 0
        with self.lock:
            buf = (RKInput * 1)()
            buf[0].index, buf[0].buf, buf[0].size = 0, pixel.ctypes.data, pixel.nbytes
            buf[0].pass_through, buf[0].type, buf[0].fmt = 0, input_type, input_fmt
            if self.lib.rknn_inputs_set(self.ctx, 1, buf) != 0:
                raise RuntimeError("rknn_inputs_set")
            if self.lib.rknn_run(self.ctx, None) != 0:
                raise RuntimeError("rknn_run")
            out = (RKOutput * 1)()
            out[0].index, out[0].want_float = 0, 1
            if self.lib.rknn_outputs_get(self.ctx, 1, out, None) != 0:
                raise RuntimeError("rknn_outputs_get")
            try:
                ptr = C.cast(out[0].buf, C.POINTER(C.c_float))
                feature = np.ctypeslib.as_array(ptr, shape=(self.outputs[0].n_elems,)).copy().reshape(-1)
            finally:
                self.lib.rknn_outputs_release(self.ctx, 1, out)
        feature = feature.astype(np.float32)
        feature /= max(float(np.linalg.norm(feature)), 1e-12)
        return feature


def send_json(handler, data, status=200):
    body = json.dumps(data, ensure_ascii=False).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(body)))
    handler.send_header("Cache-Control", "no-store")
    handler.end_headers()
    handler.wfile.write(body)


class Handler(BaseHTTPRequestHandler):
    server_version = "EatingRK3588/1.0"

    def log_message(self, fmt, *args):
        print("%s %s" % (self.address_string(), fmt % args), flush=True)

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path == "/api/health":
            send_json(self, {
                "ok": True, "backend": "rk3588", "device": "rk3588",
                "encoder_loaded": RUNTIME.ready, "load_seconds": RUNTIME.load_seconds,
                "profiles": list(PROFILE_HEADS), "model": str(RUNTIME.model),
            })
        else:
            send_json(self, {"error": "not found"}, 404)

    def do_POST(self):
        path = self.path.split("?", 1)[0]
        length = int(self.headers.get("Content-Length") or 0)
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            send_json(self, {"error": "bad json"}, 400)
            return
        if path == "/api/reset":
            with LOCK:
                SESSIONS.pop(body.get("session_id"), None)
            send_json(self, {"ok": True})
            return
        if path != "/api/frame":
            send_json(self, {"error": "not found"}, 404)
            return
        session_id = str(body.get("session_id") or "default")
        profile = body.get("profile") or "default"
        if profile not in PROFILE_HEADS:
            send_json(self, {"error": f"unknown profile: {profile}"}, 400)
            return
        smoothing = body.get("smoothing") or "ma:9"
        high = float(body.get("high", 0.90))
        low = float(body.get("low", 0.60))
        image = body.get("image") or ""
        if "," in image:
            image = image.split(",", 1)[1]
        try:
            raw = base64.b64decode(image)
            frame = Image.open(io.BytesIO(raw)).convert("RGB")
            rgb = np.asarray(frame, dtype=np.uint8)
        except Exception:
            send_json(self, {"error": "cannot decode image"}, 400)
            return
        wall = float(body.get("frame_time") or ((int(body.get("frame") or 0) + 0.5) / FPS))
        started = time.monotonic()
        with LOCK:
            session = SESSIONS.get(session_id)
            if session is None or (session.profile, session.smoothing, session.high, session.low) != (
                    profile, smoothing, high, low):
                session = Session(profile, smoothing, high, low)
                SESSIONS[session_id] = session
            try:
                result = session.push(rgb, wall)
            except Exception as exc:
                send_json(self, {"error": str(exc)}, 500)
                return
        result["infer_ms"] = round((time.monotonic() - started) * 1000, 1)
        send_json(self, result)


def main():
    global RUNTIME
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8770)
    parser.add_argument("--library", type=Path, default=Path("/opt/rk_eating/librknnrt.so"))
    parser.add_argument("--model", type=Path, default=Path("/opt/rk_eating/models/vision_siglip2_so400m_384.rknn"))
    parser.add_argument("--tcn", type=Path, default=Path("/opt/rk_eating/fixtures/tcn_heads.npz"))
    args = parser.parse_args()
    RUNTIME = Runtime(args.library, args.model, args.tcn)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.daemon_threads = True
    print(f"RK3588 edge service: http://{args.host}:{args.port}/ load={RUNTIME.load_seconds}s", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
