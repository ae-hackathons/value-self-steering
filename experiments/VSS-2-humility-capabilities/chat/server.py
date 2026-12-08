"""Local chat app for steered Qwen3-8B. Started by chat.sh; standard library only.

Serves index.html and /api/chat, which forwards to the steering server on the cluster through the ssh
tunnel. Every conversation is saved to logs/VSS-2/chat/sessions/<session>.json after each reply, with
the steering used for each reply. Adapted from the EA-1 saint project's chat/server.py.
"""
import argparse
import json
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

HERE = Path(__file__).parent
ap = argparse.ArgumentParser()
ap.add_argument("--upstream", required=True, help="e.g. http://localhost:8765")
ap.add_argument("--key", required=True)
ap.add_argument("--sessions", default="logs/VSS-2/chat/sessions")
ap.add_argument("--port", type=int, default=8766)
args = ap.parse_args()
SESSIONS = Path(args.sessions)
SESSIONS.mkdir(parents=True, exist_ok=True)
AUTH = {"Authorization": f"Bearer {args.key}"}


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/":
            return self._send(200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
        if path == "/api/vectors":
            try:
                with urllib.request.urlopen(urllib.request.Request(f"{args.upstream}/v1/models", headers=AUTH),
                                            timeout=30) as r:
                    return self._send(200, [m["id"] for m in json.loads(r.read())["data"]])
            except Exception as e:  # noqa: BLE001
                return self._send(502, {"error": f"{type(e).__name__}: {e}"})
        self._send(404, {"error": "not found"})

    def do_POST(self):
        if urlparse(self.path).path != "/api/chat":
            return self._send(404, {"error": "not found"})
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        req = {"messages": body["messages"], "steer": body.get("steer") or [],
               "temperature": float(body.get("temperature", 0.7)), "max_tokens": int(body.get("max_tokens", 1024)),
               "thinking": bool(body.get("thinking", False))}
        r = urllib.request.Request(f"{args.upstream}/v1/chat/completions", data=json.dumps(req).encode(),
                                   headers={"Content-Type": "application/json", **AUTH})
        try:
            with urllib.request.urlopen(r, timeout=300) as resp:  # a reply takes seconds; much longer means a dead tunnel
                out = json.loads(resp.read())
        except urllib.error.HTTPError as e:
            return self._send(502, {"error": e.read().decode()[:500]})
        except Exception as e:  # noqa: BLE001  (shown in the page)
            return self._send(502, {"error": f"{type(e).__name__}: {e}"})
        reply = out["choices"][0]["message"]["content"]
        session = body.get("session") or time.strftime("%Y%m%d-%H%M%S")
        f = SESSIONS / f"{session}.json"
        saved = json.loads(f.read_text()) if f.exists() else {"replies": []}
        saved["messages"] = body["messages"] + [{"role": "assistant", "content": reply}]
        saved["replies"].append({"steer": req["steer"], "temperature": req["temperature"], "thinking": req["thinking"]})
        f.write_text(json.dumps(saved, indent=1))
        self._send(200, {"reply": reply, "session": session})

    def log_message(self, *a):
        pass


print(f"chat app on http://localhost:{args.port}  (sessions saved to {SESSIONS})", flush=True)
ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()
