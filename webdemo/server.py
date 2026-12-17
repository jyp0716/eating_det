"""Local web demo for the 421 SigLIP2-TCN alert model.

Serves a camera-only browser UI; the browser captures frames and the server
runs the streaming model on them.
"""
import argparse
import base64
import collections
import json
import mimetypes
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import siglip2_tcn_reproduce as pipeline  # noqa: E402
from stream_demo import PROFILES, encode_frame, load_heads, load_encoder, resolve_device  # noqa: E402

SESSIONS = {}
SESSIONS_LOCK = threading.Lock()
CLOUD_LOG = collections.deque(maxlen=80)
HAND_STATE = None
HAND_LOCK = threading.Lock()
EDGE_HIGH = 0.75
EDGE_LOW = 0.375
EDGE_URL = ""

CLOUD_MODEL = os.environ.get("QWEN_MODEL", "qwen3.8-max")
CLOUD_BASE_URL = os.environ.get("QWEN_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
CLOUD_KEY_ENV = "QWEN_TOKEN_PLAN_CN_API_KEY"
CLOUD_CREDENTIALS = Path.home() / ".dsh" / ".credentials.yaml"
CLOUD_PROMPT = """你是进食行为检测器。只根据这一帧画面判断：画面中是否正在发生“吃东西或喝东西”的摄入动作（正在把食物或饮料送入口中、咀嚼或喝）。手里拿着东西、准备食物、看手机、说话都不算进食。
只输出一行 JSON，不要解释：{"trigger": true 或 false, "reason": "不超过20字"}"""
CLOUD_WINDOW_PROMPT = """这是一段约 3 秒窗口内按时间顺序排列的多帧画面，从左上到右下时间递增，每帧带有相对时间标注。请判断这 3 秒内是否发生了“吃东西或喝东西”的摄入动作（食物或饮料被送入口中、咀嚼或喝）；只是拿着食物或杯子、准备食物、看手机、说话都不算进食。
只输出一行 JSON，不要解释：{"trigger": true 或 false, "reason": "不超过20字"}"""


def cloud_api_key():
    key = os.environ.get(CLOUD_KEY_ENV, "").strip()
    if key:
        return key
    try:
        match = re.search(r"^\s*" + re.escape(CLOUD_KEY_ENV) + r":\s*(\S+)", CLOUD_CREDENTIALS.read_text(), re.M)
        return match.group(1).strip() if match else ""
    except OSError:
        return ""


def cloud_detect(image, window=0):
    key = cloud_api_key()
    if not key:
        raise RuntimeError("cloud key not configured")
    payload = {
        "model": CLOUD_MODEL,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": image}},
                {"type": "text", "text": CLOUD_WINDOW_PROMPT if window else CLOUD_PROMPT},
            ],
        }],
        "temperature": 0,
        "max_tokens": 128,
        "enable_thinking": False,
    }
    request = urllib.request.Request(
        CLOUD_BASE_URL.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
    )
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=35) as response:
        data = json.loads(response.read())
    latency = round((time.perf_counter() - started) * 1000)
    message = data["choices"][0]["message"]
    content = message.get("content") or ""
    trigger = None
    reason = ""
    clean = content.strip()
    clean = re.sub(r"^```(?:json)?\s*|\s*```$", "", clean, flags=re.I | re.S).strip()
    match = re.search(r"\{.*\}", clean, re.S)
    if match:
        try:
            parsed = json.loads(match.group(0))
            trigger = bool(parsed.get("trigger"))
            reason = str(parsed.get("reason") or "")
        except (json.JSONDecodeError, TypeError):
            trigger = None
    if trigger is None:
        found = re.search(r'"trigger"\s*:\s*(true|false)', clean, re.I)
        if found:
            trigger = found.group(1).lower() == "true"
    if trigger is None:
        trigger = bool(re.search(r"\btrue\b", clean, re.I)) and not bool(re.search(r"\bfalse\b", clean, re.I))
        reason = clean[:80]
    return {
        "ok": True,
        "model": data.get("model") or CLOUD_MODEL,
        "window": int(window or 0),
        "trigger": trigger,
        "label": "EATING" if trigger else "NOT_EATING",
        "reason": reason[:120],
        "latency_ms": latency,
        "usage": data.get("usage") or {},
    }


def edge_call(path, body=None, timeout=180):
    url = EDGE_URL.rstrip("/") + path
    if body is None:
        request = urllib.request.Request(url)
    else:
        request = urllib.request.Request(
            url, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


class Runtime:
    def __init__(self, model_dir, encoder_dir):
        self.model_dir = Path(model_dir)
        self.encoder_dir = Path(encoder_dir)
        self.device = resolve_device("auto")
        self.processor = None
        self.backbone = None
        self.heads = {}
        self.lock = threading.Lock()
        self.load_seconds = None

    def ensure_encoder(self):
        if self.backbone is None:
            started = time.perf_counter()
            self.processor, self.backbone = load_encoder(self.encoder_dir, self.device)
            self.load_seconds = round(time.perf_counter() - started, 2)

    def get_heads(self, profile):
        if profile not in self.heads:
            self.heads[profile] = load_heads(self.model_dir, profile, self.device)
        return self.heads[profile]


RUNTIME = None


class Session:
    def __init__(self, profile, smoothing, high, low):
        self.profile = profile
        self.smoothing = smoothing
        self.high = high
        self.low = low
        self.heads = RUNTIME.get_heads(profile)
        self.decoder = pipeline.StreamingDecoder(high, low, smoothing=smoothing)
        self.frames = 0
        self.scores = []
        self.events = []

    def push(self, rgb):
        with RUNTIME.lock:
            RUNTIME.ensure_encoder()
            feature = encode_frame(RUNTIME.processor, RUNTIME.backbone, rgb, RUNTIME.device)
            values = [float(stream.step(feature)) for stream, _ in self.heads]
            score = sum(weight * value for (_, weight), value in zip(self.heads, values)) / sum(
                weight for _, weight in self.heads)
            emitted = []
            if self.frames >= pipeline.LOOK:
                emitted = self.decoder.push(score)
                self.scores.append(round(score, 4))
                self.events.extend(emitted)
            active = self.decoder.start is not None
            start = self.decoder.start
            frames = self.frames
            self.frames += 1
        return {
            "profile": self.profile,
            "smoothing": self.smoothing,
            "high": self.high,
            "low": self.low,
            "frame": frames,
            "score": round(score, 4) if frames >= pipeline.LOOK else None,
            "active": active,
            "start_target": round(start, 3) if start is not None else None,
            "start_available": round(start + pipeline.LOOK / pipeline.FPS, 3) if start is not None else None,
            "events": [[round(a, 3), round(b, 3)] for a, b in emitted],
            "all_events": [[round(a, 3), round(b, 3)] for a, b in self.events],
        }


def send_json(handler, data, status=200):
    body = json.dumps(data, ensure_ascii=False).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(body)))
    handler.send_header("Cache-Control", "no-store")
    handler.end_headers()
    handler.wfile.write(body)


def send_file(handler, path, head_only=False, range_header=None):
    path = Path(path)
    if not path.is_file():
        send_json(handler, {"error": "not found"}, 404)
        return
    size = path.stat().st_size
    start, end = 0, size - 1
    status = 200
    if range_header:
        unit, _, spec = range_header.partition("=")
        if unit.strip().lower() == "bytes" and spec:
            left, _, right = spec.partition("-")
            try:
                if left:
                    start = int(left)
                    end = int(right) if right else size - 1
                else:
                    start = max(0, size - int(right))
                    end = size - 1
                if 0 <= start <= end < size:
                    status = 206
                else:
                    handler.send_response(416)
                    handler.send_header("Content-Range", f"bytes */{size}")
                    handler.end_headers()
                    return
            except ValueError:
                status = 200
                start, end = 0, size - 1
    length = end - start + 1
    handler.send_response(status)
    ctype = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
    handler.send_header("Content-Type", ctype)
    handler.send_header("Accept-Ranges", "bytes")
    handler.send_header("Cache-Control", "no-store")
    handler.send_header("Content-Length", str(length))
    if status == 206:
        handler.send_header("Content-Range", f"bytes {start}-{end}/{size}")
    handler.end_headers()
    if head_only:
        return
    with path.open("rb") as file:
        file.seek(start)
        remaining = length
        while remaining > 0:
            chunk = file.read(min(64 * 1024, remaining))
            if not chunk:
                break
            handler.wfile.write(chunk)
            remaining -= len(chunk)


class Handler(BaseHTTPRequestHandler):
    server_version = "EatingWebDemo/1.0"

    def log_message(self, fmt, *args):
        print("%s %s" % (self.address_string(), fmt % args), flush=True)

    def do_HEAD(self):
        self.route(head=True)

    def do_GET(self):
        self.route()

    def route(self, head=False):
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            send_file(self, ROOT / "webdemo" / "index.html", head_only=head)
        elif path in ("/app.js", "/style.css"):
            send_file(self, ROOT / "webdemo" / path.lstrip("/"), head_only=head)
        elif path == "/api/health":
            if EDGE_URL:
                try:
                    board = edge_call("/api/health", timeout=10)
                    send_json(self, {
                        "ok": True, "backend": "rk3588", "edge_url": EDGE_URL,
                        "device": "rk3588", "encoder_loaded": bool(board.get("encoder_loaded")),
                        "load_seconds": board.get("load_seconds"), "profiles": list(PROFILES),
                        "cloud_model": CLOUD_MODEL, "cloud_configured": bool(cloud_api_key()),
                    })
                except Exception as exc:
                    send_json(self, {"ok": False, "backend": "rk3588", "edge_url": EDGE_URL,
                                     "error": f"edge service unreachable: {exc}",
                                     "cloud_model": CLOUD_MODEL,
                                     "cloud_configured": bool(cloud_api_key())}, 502)
                return
            send_json(self, {
                "ok": True,
                "backend": "mps",
                "device": str(RUNTIME.device),
                "encoder_loaded": RUNTIME.backbone is not None,
                "load_seconds": RUNTIME.load_seconds,
                "profiles": list(PROFILES),
                "cloud_model": CLOUD_MODEL,
                "cloud_configured": bool(cloud_api_key()),
            })
        elif path == "/api/cloud/log":
            send_json(self, {"ok": True, "records": list(CLOUD_LOG)})
        elif path == "/api/hand":
            with HAND_LOCK:
                send_json(self, {"ok": True, "hand": HAND_STATE})
        elif path.startswith("/hands/"):
            name = Path(path).name
            if not name or name in (".", ".."):
                send_json(self, {"error": "not found"}, 404)
            else:
                send_file(self, ROOT / "webdemo" / "hands" / name, head_only=head)
        else:
            send_json(self, {"error": "not found"}, 404)

    def do_POST(self):
        path = self.path.split("?", 1)[0]
        if path == "/api/hand":
            length = int(self.headers.get("Content-Length") or 0)
            try:
                body = json.loads(self.rfile.read(length) or b"{}")
            except json.JSONDecodeError:
                send_json(self, {"error": "bad json"}, 400)
                return
            record = {
                "visible": bool(body.get("visible")),
                "count": int(body.get("count") or 0),
                "x": body.get("x"),
                "y": body.get("y"),
                "bbox": body.get("bbox"),
                "pixel": body.get("pixel"),
                "side": body.get("side"),
                "source": "browser-mediapipe",
                "received_at": round(time.time(), 3),
            }
            with HAND_LOCK:
                global HAND_STATE
                HAND_STATE = record
            send_json(self, {"ok": True})
            return
        if path == "/api/reset":
            length = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(length) or b"{}")
            if EDGE_URL:
                try:
                    edge_call("/api/reset", body=body, timeout=10)
                except Exception:
                    pass
            else:
                with SESSIONS_LOCK:
                    SESSIONS.pop(body.get("session_id"), None)
            send_json(self, {"ok": True})
            return
        if path == "/api/cloud":
            length = int(self.headers.get("Content-Length") or 0)
            try:
                body = json.loads(self.rfile.read(length) or b"{}")
            except json.JSONDecodeError:
                send_json(self, {"error": "bad json"}, 400)
                return
            image = body.get("image") or ""
            if not image.startswith("data:image/"):
                send_json(self, {"error": "image must be a data URL"}, 400)
                return
            if len(image) > 6_000_000:
                send_json(self, {"error": "image too large"}, 413)
                return
            try:
                window = int(body.get("window") or 0)
                result = cloud_detect(image, window=window)
                record = {
                    "time": time.strftime("%H:%M:%S"),
                    "window": window,
                    "label": result["label"],
                    "trigger": result["trigger"],
                    "reason": result["reason"],
                    "latency_ms": result["latency_ms"],
                }
                CLOUD_LOG.append(record)
                print("cloud %s" % json.dumps(record, ensure_ascii=False), flush=True)
                send_json(self, result)
            except urllib.error.HTTPError as exc:
                detail = ""
                try:
                    detail = exc.read().decode("utf-8", errors="replace")[:300]
                except Exception:
                    pass
                send_json(self, {"error": f"cloud http {exc.code}: {detail}"}, 502)
            except Exception as exc:
                send_json(self, {"error": str(exc)}, 502)
            return
        if path != "/api/frame":
            send_json(self, {"error": "not found"}, 404)
            return
        length = int(self.headers.get("Content-Length") or 0)
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            send_json(self, {"error": "bad json"}, 400)
            return
        if EDGE_URL:
            try:
                result = edge_call("/api/frame", body=body, timeout=180)
                send_json(self, result)
            except urllib.error.HTTPError as exc:
                detail = ""
                try:
                    detail = exc.read().decode("utf-8", errors="replace")[:300]
                except Exception:
                    pass
                send_json(self, {"error": f"edge http {exc.code}: {detail}"}, 502)
            except Exception as exc:
                send_json(self, {"error": f"edge service error: {exc}"}, 502)
            return
        session_id = str(body.get("session_id") or "default")
        profile = body.get("profile") or "default"
        if profile not in PROFILES:
            send_json(self, {"error": f"unknown profile: {profile}"}, 400)
            return
        smoothing = body.get("smoothing") or ("ema:0.2" if profile == "ema" else "ma:9")
        high = float(body.get("high", EDGE_HIGH))
        low = float(body.get("low", EDGE_LOW))
        image = body.get("image") or ""
        if "," in image:
            image = image.split(",", 1)[1]
        try:
            raw = base64.b64decode(image)
        except Exception:
            send_json(self, {"error": "bad image"}, 400)
            return
        frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            send_json(self, {"error": "cannot decode image"}, 400)
            return
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        with SESSIONS_LOCK:
            session = SESSIONS.get(session_id)
            if session is None or (session.profile, session.smoothing, session.high, session.low) != (
                    profile, smoothing, high, low):
                session = Session(profile, smoothing, high, low)
                SESSIONS[session_id] = session
        try:
            result = session.push(rgb)
        except Exception as exc:
            send_json(self, {"error": str(exc)}, 500)
            return
        send_json(self, result)


def main():
    global RUNTIME, EDGE_URL
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--model-dir", default=str(ROOT / "models" / "siglip2_tcn_421"))
    parser.add_argument("--encoder", default=str(ROOT / "models" / "siglip2_so400m_384"))
    parser.add_argument("--edge-url", default=os.environ.get("EDGE_URL", ""),
                        help="Forward /api/frame to a board inference service, e.g. http://<board-ip>:8770")
    args = parser.parse_args()
    EDGE_URL = args.edge_url.rstrip("/")
    if EDGE_URL:
        RUNTIME = None
        print(f"edge backend={EDGE_URL}", flush=True)
    else:
        RUNTIME = Runtime(args.model_dir, args.encoder)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.daemon_threads = True
    print(f"Web demo: http://{args.host}:{args.port}/", flush=True)
    if RUNTIME is not None:
        print(f"device={RUNTIME.device} model={RUNTIME.model_dir}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
