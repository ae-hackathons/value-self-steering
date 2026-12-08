"""Steered Qwen3-8B behind a small OpenAI-style chat endpoint, for interactive chat.

Runs on the laptop (Apple GPU, started by chat_local.sh) or on a cluster GPU node (serve.sbatch). One model in memory; each request chooses its own steering, applied as in
the experiments (hackday.drugs.library: per-layer vectors at layers 16-24, norm 4.0 x calibrated
scale x dose, added at every position, prompt and reply). Requests are served one at a time.

  GET  /v1/models             -> steerable vector names
  POST /v1/chat/completions   {"messages": [...], "steer": [["humility", 1.0], ...], "temperature": 0.7,
                               "max_tokens": 1024, "thinking": false}  (Bearer key required)
"""

import argparse
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))
from hackday.drugs.library import build_steering_vector, load_library  # noqa: E402

LIBRARIES = [ROOT / "experiments/schwartz-value-vectors/library_values_qwen3_8b.pt",
             HERE.parent / "library_controls_qwen3_8b.pt"]

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3-8B")
ap.add_argument("--port", type=int, required=True)
ap.add_argument("--key", required=True)
ap.add_argument("--host", default="0.0.0.0", help="127.0.0.1 when run on the laptop")
args = ap.parse_args()

libs = [load_library(p) for p in LIBRARIES]
NAMES = [n for lib in libs for n in lib.names()]
tok = AutoTokenizer.from_pretrained(args.model)
DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to(DEVICE).eval()
steer: dict[int, torch.Tensor] = {}


def hook(i: int):
    def fn(module, inputs, output):  # noqa: ANN001
        d = steer.get(i)
        if d is None:
            return None
        if isinstance(output, tuple):
            return (output[0] + d.to(output[0].dtype),) + tuple(output[1:])
        return output + d.to(output.dtype)
    return fn


for i, layer in enumerate(model.model.layers):
    layer.register_forward_hook(hook(i))
lock = threading.Lock()


def deltas(spec: list) -> dict[int, torch.Tensor]:
    out: dict[int, torch.Tensor] = {}
    for name, dose in spec:
        lib = next((lib for lib in libs if name in lib), None)
        if lib is None:
            raise ValueError(f"unknown vector {name!r}")
        sv = build_steering_vector(lib[name], float(dose))
        for j, L in enumerate(sv.layer_indices):
            out[L] = out.get(L, 0) + sv.activations[j].float().to(DEVICE) * float(sv.scale)
    return out


@torch.inference_mode()
def generate(body: dict) -> str:
    global steer
    prompt = tok.apply_chat_template(body["messages"], tokenize=False, add_generation_prompt=True,
                                     enable_thinking=bool(body.get("thinking", False)))
    enc = tok(prompt, return_tensors="pt", add_special_tokens=False).to(DEVICE)
    temp = float(body.get("temperature", 0.7))
    with lock:
        steer = deltas(body.get("steer") or [])
        try:
            out = model.generate(**enc, max_new_tokens=int(body.get("max_tokens", 1024)), do_sample=temp > 0,
                                 temperature=temp if temp > 0 else None, top_p=1.0, pad_token_id=tok.eos_token_id)
        finally:
            steer = {}
    return tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()


class Handler(BaseHTTPRequestHandler):
    def _send(self, code: int, body: dict) -> None:
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _authed(self) -> bool:
        if self.headers.get("Authorization") == f"Bearer {args.key}":
            return True
        self._send(401, {"error": "bad key"})
        return False

    def do_GET(self):  # noqa: N802
        if self._authed() and self.path == "/v1/models":
            self._send(200, {"data": [{"id": n} for n in NAMES]})

    def do_POST(self):  # noqa: N802
        if not self._authed():
            return
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        try:
            reply = generate(body)
        except Exception as e:  # noqa: BLE001  (shown in the page)
            return self._send(400, {"error": f"{type(e).__name__}: {e}"})
        self._send(200, {"choices": [{"message": {"role": "assistant", "content": reply}}]})

    def log_message(self, *a):  # noqa: ANN002
        pass


print(f"steered chat server on port {args.port}; vectors: {', '.join(NAMES)}", flush=True)
ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()
