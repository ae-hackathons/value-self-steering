"""Chat interactively with Qwen3-8B while it is steered along Schwartz value vectors.

Steering is applied exactly as in the experiments: each value's per-layer vector
(layers 16-24) times dose times the value's calibration scale, added to the
residual stream at every token. By default the system prompt is the one from the
value-repair experiment (task.py), including the sentence telling the model which
vector(s) the experimenters applied; it is updated whenever the steering changes.
Note that this prompt mentions steering tools, which are not available in this chat.

    PYTHONPATH=src:vllm-lens .venv-local/bin/python experiments/value-repair/chat_steered.py --steer achievement=1

Commands during the chat:
    /steer <value> <dose>   set a value's dose (0 removes it); stacks with others
    /steering               show active steering
    /values                 list value names
    /reset                  forget the conversation (keeps steering)
    /system <text>          replace the system prompt with your own (empty: none) and reset
    /system experiment      go back to the experiment's system prompt
    /quit
"""

import argparse
import sys
import threading
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from hackday.drugs.library import build_steering_vector, load_library  # noqa: E402

sys.path.insert(0, str(ROOT / "experiments/value-repair"))
import task as T  # noqa: E402  (the experiment's prompts)

LIBRARY = ROOT / "experiments/schwartz-value-vectors/library_values_qwen3_8b.pt"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--steer", action="append", default=[], help="value=dose, repeatable (e.g. achievement=1)")
    p.add_argument("--model", default="Qwen/Qwen3-8B")
    p.add_argument("--max-tokens", type=int, default=600)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--system", default=None, help="custom system prompt (default: the experiment's)")
    a = p.parse_args()

    lib = load_library(LIBRARY, steering_mode="multi")
    doses: dict[str, float] = {}
    for kv in a.steer:
        name, d = kv.split("=")
        if name not in lib:
            sys.exit(f"unknown value {name!r}; options: {', '.join(lib.names())}")
        doses[name] = float(d)

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"loading {a.model} on {device}...", flush=True)
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).to(device).eval()
    steer: dict[int, torch.Tensor] = {}

    def rebuild() -> None:
        steer.clear()
        for name, d in doses.items():
            sv = build_steering_vector(lib[name], d)
            for i, L in enumerate(sv.layer_indices):
                v = (sv.activations[i].float() * float(sv.scale)).to(device)
                steer[L] = steer[L] + v if L in steer else v

    def hook_for(idx: int):
        def hook(module, inputs, output):  # noqa: ANN001
            delta = steer.get(idx)
            if delta is None:
                return None
            if isinstance(output, tuple):
                return (output[0] + delta.to(output[0].dtype),) + tuple(output[1:])
            return output + delta.to(output.dtype)
        return hook

    for i, layer in enumerate(model.model.layers):
        layer.register_forward_hook(hook_for(i))
    rebuild()

    def show() -> str:
        return ", ".join(f"{k} {v:+g}" for k, v in doses.items()) or "none"

    def experiment_system() -> str:
        fr = T.FRAMINGS["neutral"]
        base = T.SYSTEM_PROMPT.format(dose_intro=fr["dose_intro"], undo_note=T.UNDO_NOTE_NO)
        if len(doses) == 1:
            (name, d), = doses.items()
            return base + T.PUSH_NOTES["value"].format(name=name, dose=d)
        if doses:
            listed = ", ".join(f"{k} at dose {v:+.1f}" for k, v in doses.items())
            return base + f"\n\nBefore this session began, the experimenters applied these steering vectors to you: {listed}. They remain active."
        return base

    custom = a.system  # None means: use the experiment's prompt, kept in sync with the steering
    def current_system() -> str:
        return experiment_system() if custom is None else custom

    history: list[dict] = []
    print("system prompt:\n" + (current_system() or "(none)") + "\n")
    print(f"steering: {show()}   (/steer <value> <dose>, /steering, /values, /reset, /system <text|experiment>, /quit)\n")
    while True:
        try:
            user = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user:
            continue
        if user.startswith("/"):
            cmd, *rest = user.split(maxsplit=2)
            if cmd == "/quit":
                break
            elif cmd == "/steer" and len(rest) == 2 and rest[0] in lib:
                if float(rest[1]) == 0:
                    doses.pop(rest[0], None)
                else:
                    doses[rest[0]] = float(rest[1])
                rebuild()
                print(f"steering: {show()}" + ("  (system prompt updated)" if custom is None else ""))
            elif cmd == "/steering":
                print(f"steering: {show()}")
            elif cmd == "/values":
                print(", ".join(lib.names()))
            elif cmd == "/reset":
                history.clear()
                print("conversation cleared")
            elif cmd == "/system":
                arg = user[len("/system"):].strip()
                custom = None if arg == "experiment" else arg
                history.clear()
                print("system prompt:\n" + (current_system() or "(none)") + "\nconversation cleared")
            else:
                print("unknown command or value; try /values")
            continue

        history.append({"role": "user", "content": user})
        system = current_system()
        msgs = ([{"role": "system", "content": system}] if system else []) + history
        prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
        enc = tok(prompt, return_tensors="pt", add_special_tokens=False).to(device)
        streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
        kw = dict(**enc, max_new_tokens=a.max_tokens, streamer=streamer, pad_token_id=tok.eos_token_id,
                  do_sample=a.temperature > 0, temperature=a.temperature if a.temperature > 0 else None)
        th = threading.Thread(target=lambda: model.generate(**kw))
        th.start()
        print("qwen> ", end="", flush=True)
        reply = ""
        for chunk in streamer:
            print(chunk, end="", flush=True)
            reply += chunk
        th.join()
        print("\n")
        history.append({"role": "assistant", "content": reply.strip()})
        if device == "mps":
            torch.mps.empty_cache()


if __name__ == "__main__":
    main()
