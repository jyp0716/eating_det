#!/usr/bin/env python3
"""Stdlib-only edge proxy for sharing the RK3588 demo.

Serves the web UI and forwards /api/frame and /api/reset to an RK3588
board_server.py. It needs no torch, transformers, OpenCV or model files.
Cloud comparison is not available in this lightweight proxy; the page
disables that toggle automatically.
"""
import argparse
import json
import mimetypes
import os
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

WEB_ROOT = Path(__file__).resolve().parent
EDGE_URL = ""
HAND_STATE = None
HAND_LOCK = threading.Lock()
EDGE_TIMEOUT = 60


def send_json(handler, payload, status=200):
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(body)))
    handler.send_header("Cache-Control", "no-store")
    handler.end_headers()
    if handler.command != "HEAD":
        handler.wfile.write(body)


def send_file(handler, path):
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        send_json(handler, {"error": "not found"}, 404)
        return
    mime = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
    if path.suffix == ".wasm":
        mime = "application/wasm"
    handler.send_response(200)
    handler.send_header("Content-Type", mime)
    handler.send_header("Content-Length", str(len(data)))
    handler.send_header("Cache-Control", "no-cache")
    handler.end_headers()
    if handler.command != "HEAD":
        handler.wfile.write(data)


def edge_request(method, path, body=None):
    url = EDGE_URL + path
    headers = {"Content-Type": "application/json"} if body is not None else {}
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=EDGE_TIMEOUT) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read()
    except Exception as error:  # connection refused, timeout, etc.
        return 502, json.dumps({"error": "RK3588 edge unreachable: %s" % error}, ensure_ascii=False).encode("utf-8")


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        print("%s - %s" % (self.address_string(), fmt % args), flush=True)

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/api/health":
            status, raw = edge_request("GET", "/api/health")
            try:
                data = json.loads(raw)
            except Exception:
                data = {"ok": False, "error": raw.decode("utf-8", "replace")[:200]}
            if isinstance(data, dict):
                data.setdefault("backend", "rk3588")
                data["cloud_configured"] = False
                data["mode"] = "edge-proxy"
            send_json(self, data, 200 if status == 200 else 502)
        elif path == "/api/hand":
            with HAND_LOCK:
                state = HAND_STATE
            send_json(self, {"ok": True, "hand": state})
        elif path.startswith("/hands/"):
            name = Path(path).name
            if not name or name in (".", ".."):
                send_json(self, {"error": "not found"}, 404)
            else:
                send_file(self, WEB_ROOT / "hands" / name)
        elif path in ("/", "/index.html"):
            send_file(self, WEB_ROOT / "index.html")
        elif path in ("/app.js", "/style.css"):
            send_file(self, WEB_ROOT / path.lstrip("/"))
        else:
            send_json(self, {"error": "not found"}, 404)

    def do_POST(self):
        path = urlparse(self.path).path
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length else b""
        if path == "/api/hand":
            try:
                data = json.loads(body or b"{}")
            except json.JSONDecodeError:
                send_json(self, {"error": "bad json"}, 400)
                return
            record = {
                "visible": bool(data.get("visible")),
                "count": int(data.get("count") or 0),
                "x": data.get("x"),
                "y": data.get("y"),
                "bbox": data.get("bbox"),
                "pixel": data.get("pixel"),
                "side": data.get("side"),
                "source": "browser-mediapipe",
                "received_at": round(time.time(), 3),
            }
            global HAND_STATE
            with HAND_LOCK:
                HAND_STATE = record
            send_json(self, {"ok": True})
        elif path in ("/api/frame", "/api/reset"):
            status, raw = edge_request("POST", path, body)
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)
        elif path == "/api/cloud":
            send_json(self, {"error": "云端对比未启用（轻量 edge proxy）"}, 503)
        else:
            send_json(self, {"error": "not found"}, 404)


def main():
    global EDGE_URL
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--edge-url", default=os.environ.get("EDGE_URL", "http://127.0.0.1:8770"))
    args = parser.parse_args()
    EDGE_URL = args.edge_url.rstrip("/")
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.daemon_threads = True
    print("Edge proxy: http://%s:%d/ -> %s (cloud disabled)" % (args.host, args.port, EDGE_URL), flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
