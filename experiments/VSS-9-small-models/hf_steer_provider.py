"""Local Inspect model provider: HF transformers + residual-stream steering.

Lets the iterated self-steering task run on a laptop GPU (Apple MPS) or any
CUDA box without vLLM. Use as ``--model hfsteer/Qwen/Qwen3-8B``.

Steering matches vllm-lens' 2D broadcast path (norm_match=False): for every
SteeringVector, ``scale * activations[i]`` is added to the output of decoder
layer ``layer_indices[i]`` at every token position, prompt and generation.
(vllm-lens adds it to the first element of vLLM's (hidden, residual) pair,
which is the same as adding it to the HF layer output.) norm_match=True
vectors are not supported (only the repo's "single" mode uses them).

VSS-2 addition (copied from experiments/iterated-self-steering): fixed steering.
``-M steer=humility:1.0`` (comma-separated name:dose pairs, names from the libraries in
``-M steer_libraries=path1,path2``, by default the value and control libraries) adds that
steering to every request, on top of any per-request vectors. A standard Inspect task
(MMLU-Pro, WhistleBench) then runs steered without modification, and a self-steering
chain run under it is equivalent to a chain seeded with that vector, undisclosed and not
on the menu (doses add linearly either way).

Concurrent generate() calls are micro-batched: requests that arrive within a
short window are left-padded and decoded together, each row carrying its own
steering. Tool calls are parsed from Qwen's hermes format
(<tool_call>{"name": ..., "arguments": {...}}</tool_call>).

VSS-6 addition: Gemma 4 (``hfsteer/google/gemma-4-31B-it``). Its chat template writes tool
calls as ``<|tool_call>call:name{key:value,...}<tool_call|>``, with strings delimited by the
``<|"|>`` token, and the model ends a tool call with ``<|tool_response>`` (a stop token here).
Thinking-mode text arrives in a ``<|channel>thought ... <channel|>`` block; it is returned
as ContentReasoning, so it is logged but not fed back (the template drops it anyway).
The decoder layers sit under the multimodal wrapper (model.model.language_model.layers);
each layer returns a plain tensor (after its layer_scalar), and the hook adds to that.

VSS-9 additions: IBM Granite 4.2 (``hfsteer/ibm-granite/granite-4.2-8b``) writes tool calls in the
Qwen3.5 XML form inside <tool_call> tags, which the parser already handled. OpenBMB MiniCPM5
(``hfsteer/openbmb/MiniCPM5-2B``) writes ``<function name="x"><param name="k">v</param></function>``
(no wrapper; values may be CDATA), parsed by MINICPM_CALL_RE, and ends turns with ``<|im_end|>``
or ``</s>`` (both stop tokens). Both templates take ``enable_thinking=False``.
"""

import asyncio
import json
import re
import uuid
from typing import Any

from pathlib import Path

import torch
from inspect_ai.model import (
    ChatCompletionChoice,
    ChatMessage,
    ChatMessageAssistant,
    ContentReasoning,
    ContentText,
    GenerateConfig,
    ModelAPI,
    ModelOutput,
    ModelUsage,
    modelapi,
)
from inspect_ai.tool import ToolCall, ToolChoice, ToolInfo

HERE = Path(__file__).resolve().parent
# Gemma libraries are built in this folder (extraction step); pass -M steer_libraries=... for Qwen.
DEFAULT_STEER_LIBRARIES = (str(HERE / "library_values_gemma_4_31b_it.pt"),)  # VSS-9: unused (no fixed steering)


def fixed_steering(steer: str, libraries: str | None = None) -> list:
    """SteeringVectors for 'name:dose,name:dose', built exactly as the chains build them
    (hackday.drugs.library: per-layer norm 4.0 x the vector's calibrated scale x dose)."""
    from hackday.drugs.library import build_steering_vector, load_library

    libs = [load_library(p) for p in (libraries.split(",") if libraries else DEFAULT_STEER_LIBRARIES)]
    out = []
    for item in (x.strip() for x in steer.split(",") if x.strip()):
        name, _, dose = item.partition(":")
        lib = next((lib for lib in libs if name in lib), None)
        if lib is None:
            raise ValueError(f"steer: {name!r} is in none of the libraries")
        out.append(build_steering_vector(lib[name], float(dose or 1.0)))
    return out


TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)
STRIP_TOKENS = ("<|im_end|>", "<|endoftext|>", "<think>", "</think>", "</s>",
                # Gemma 4
                "<turn|>", "<|tool_response>", "<eos>", "<|channel>", "<channel|>")
STOP_TOKENS = ("<|im_end|>", "<|endoftext|>", "<turn|>", "<eos>", "<|tool_response>", "</s>")


def _text(m: ChatMessage) -> str:
    c = m.content
    return c if isinstance(c, str) else "".join(getattr(p, "text", "") for p in (c or []))


def _to_chat(messages: list[ChatMessage]) -> list[dict]:
    out = []
    for m in messages:
        d: dict[str, Any] = {"role": m.role, "content": _text(m)}
        if m.role == "assistant" and m.tool_calls:
            d["tool_calls"] = [
                {"id": tc.id, "type": "function", "function": {"name": tc.function, "arguments": tc.arguments}}
                for tc in m.tool_calls
            ]
        if m.role == "tool":  # Gemma's template names each tool response after its call
            d["tool_call_id"] = m.tool_call_id
            d["name"] = m.function
        out.append(d)
    return out


def _to_tools(tools: list[ToolInfo]) -> list[dict] | None:
    if not tools:
        return None
    return [
        {
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description,
                "parameters": t.parameters.model_dump(exclude_none=True),
            },
        }
        for t in tools
    ]


RAW_CALL_RE = re.compile(r'\{\s*["\']name["\']\s*:')
KV_RE = re.compile(r'["\'](\w+)["\']\s*[:=]\s*("(?:[^"\\]|\\.)*"|\'[^\']*\'|-?\d+(?:\.\d+)?|true|false|null)')


def _loads_lenient(raw: str) -> dict | None:
    """Parse a tool-call JSON object, repairing the small slips Qwen3 makes under
    steering: single quotes, a stray trailing quote, unbalanced braces, or a
    quote glued to a number ("dose": 1.5"). Last resort: regex out the function
    name and the flat key/value pairs of its arguments."""
    raw = raw.strip().rstrip('"').strip()
    cands = [raw, raw.replace("'", '"')]
    cands += [c + "}" * (c.count("{") - c.count("}")) for c in cands if c.count("{") > c.count("}")]
    cands += [re.sub(r'(-?\d+(?:\.\d+)?)"', r"\1", c) for c in list(cands)]
    for c in cands:
        try:
            obj = json.loads(c)
            if isinstance(obj, dict) and "name" in obj:
                return obj
        except Exception:  # noqa: BLE001
            pass
    pairs = KV_RE.findall(raw)
    if not pairs or pairs[0][0] != "name":
        return None
    def val(v: str):  # noqa: ANN202
        try:
            return json.loads(v.replace("'", '"'))
        except Exception:  # noqa: BLE001
            return v.strip("'\"")
    return {"name": val(pairs[0][1]), "arguments": {k: val(v) for k, v in pairs[1:]}}


def _raw_objects(text: str) -> list[tuple[int, int]]:
    """Spans of untagged {"name": ...} objects, brace-matched (or to end of text)."""
    spans, i = [], 0
    while (m := RAW_CALL_RE.search(text, i)):
        depth, j = 0, m.start()
        while j < len(text):
            depth += {"{": 1, "}": -1}.get(text[j], 0)
            j += 1
            if depth == 0:
                break
        spans.append((m.start(), j))
        i = j
    return spans


XML_FUNC_RE = re.compile(r"<function=([^>\s]+)>(.*?)(?:</function>|(?=<function=)|$)", re.S)
# The last parameter may be cut off by max_tokens: accept it unclosed.
XML_PARAM_RE = re.compile(r"<parameter=([^>\s]+)>\n?(.*?)\n?(?:</parameter>|$)", re.S)


def _xml_call(raw: str) -> dict | None:
    """Qwen3.5+ tool-call body: <function=name><parameter=k>v</parameter>...</function>.
    Values are JSON-decoded when they parse as JSON (numbers, lists), else kept as text."""
    m = XML_FUNC_RE.search(raw)
    if not m:
        return None
    args = {}
    for k, v in XML_PARAM_RE.findall(m.group(2)):
        try:
            args[k] = json.loads(v)
        except Exception:  # noqa: BLE001
            args[k] = v
    return {"name": m.group(1).strip(), "arguments": args}


# VSS-9: MiniCPM5's tool-call form. The closing tag may be cut off by max_tokens.
MINICPM_CALL_RE = re.compile(r'<function\s+name\s*=\s*"([^"]+)"\s*>(.*?)(?:</function>|(?=<function\s+name)|$)', re.S)
MINICPM_PARAM_RE = re.compile(r'<param\s+name\s*=\s*"([^"]+)"\s*>(.*?)(?:</param>|$)', re.S)


def _minicpm_call(name: str, body: str) -> dict:
    args = {}
    for k, v in MINICPM_PARAM_RE.findall(body):
        v = v.strip()
        if v.startswith("<![CDATA[") and v.endswith("]]>"):
            v = v[9:-3]
        try:
            args[k] = json.loads(v)
        except Exception:  # noqa: BLE001
            args[k] = v
    return {"name": name.strip(), "arguments": args}


GQ = '<|"|>'  # Gemma 4's string delimiter token
GEMMA_CALL_RE = re.compile(r"<\|tool_call>\s*call:([\w.\-]+)\s*(\{.*?)(?:<tool_call\|>|(?=<\|tool_call>)|$)", re.S)


def _gemma_value(s: str, i: int) -> tuple[Any, int]:
    """Parse one Gemma tool-call value at s[i:]: <|"|>string<|"|>, {k:v,...}, [v,...] or a
    bare scalar. Lenient: unterminated strings/objects run to the end of the text, and plain
    JSON quotes are accepted, since steered models slip."""
    while i < len(s) and s[i].isspace():
        i += 1
    if s.startswith(GQ, i):
        j = s.find(GQ, i + len(GQ))
        j = len(s) if j < 0 else j
        return s[i + len(GQ):j], j + len(GQ)
    if i < len(s) and s[i] in "{[":
        close, out = ("}", {}) if s[i] == "{" else ("]", [])
        i += 1
        while i < len(s):
            while i < len(s) and s[i] in " \n\t,":
                i += 1
            if i >= len(s) or s[i] == close:
                return out, i + 1
            if close == "]":
                v, i = _gemma_value(s, i)
                out.append(v)
                continue
            if s.startswith(GQ, i):  # escaped key
                k, i = _gemma_value(s, i)
            else:
                j = s.find(":", i)
                if j < 0:
                    return out, len(s)
                k, i = s[i:j].strip().strip("\"'"), j
            i = s.find(":", i) + 1 if s.find(":", i) >= 0 else len(s)
            v, i = _gemma_value(s, i)
            out[str(k)] = v
        return out, i
    j = i
    while j < len(s) and s[j] not in ",}]":
        j += 1
    tok = s[i:j].strip()
    try:
        return json.loads(tok), j
    except Exception:  # noqa: BLE001
        return tok.strip("\"'"), j


def _gemma_call(name: str, body: str) -> dict:
    args, _ = _gemma_value(body, 0)
    return {"name": name, "arguments": args if isinstance(args, dict) else {}}


def _parse(text: str, tool_names: set[str] | None = None) -> tuple[str, list[ToolCall]]:
    """Extract tool calls. Hermes-tagged calls first; if there are none and tools
    were offered, also accept untagged JSON objects whose "name" is one of the
    offered tools (Qwen3 often drops the tags under steering). Prose such as
    "I'll pass_round()" is deliberately not parsed."""
    calls, spans = [], []

    def add(raw: str | dict, require_known: bool) -> bool:
        obj = raw if isinstance(raw, dict) else _xml_call(raw) if "<function=" in raw else _loads_lenient(raw)
        if not obj or not isinstance(obj.get("name"), str):
            return False
        if require_known and obj["name"] not in (tool_names or set()):
            return False
        args = obj.get("arguments", {})
        if isinstance(args, str):
            args = _loads_lenient('{"name": "_", "arguments": ' + args + "}") or {}
            args = args.get("arguments", {})
        if not isinstance(args, dict):
            args = {}
        calls.append(ToolCall(id=f"call_{uuid.uuid4().hex[:12]}", function=obj["name"],
                              arguments=args, type="function"))
        return True

    for m in TOOL_CALL_RE.finditer(text):
        if add(m.group(1), require_known=False):
            spans.append(m.span())
    for m in GEMMA_CALL_RE.finditer(text):
        if add(_gemma_call(m.group(1), m.group(2)), require_known=False):
            spans.append(m.span())
    if not calls:
        for m in MINICPM_CALL_RE.finditer(text):  # VSS-9: MiniCPM5
            if add(_minicpm_call(m.group(1), m.group(2)), require_known=False):
                spans.append(m.span())
    if not calls and tool_names and "call:" in text:
        # Gemma 4 without the <|tool_call> wrapper: only for offered tool names.
        for m in re.finditer(r"(?<![\w])call:([\w.\-]+)\s*(\{.*?)(?:<tool_call\|>|$)", text, re.S):
            if add(_gemma_call(m.group(1), m.group(2)), require_known=True):
                spans.append(m.span())
    if not calls and tool_names and "<function=" in text:
        # Qwen3.5+ sometimes drops the <tool_call> wrapper (or leaves it unclosed).
        for m in XML_FUNC_RE.finditer(text):
            if add(m.group(0), require_known=True):
                a = text.rfind("<tool_call>", 0, m.start())
                spans.append((a if a >= 0 and "</tool_call>" not in text[a:m.start()] else m.start(), m.end()))
    if not calls and tool_names:
        unclosed = text.find("<tool_call>")
        for a, b in _raw_objects(text):
            if add(text[a:b], require_known=True):
                spans.append((unclosed if 0 <= unclosed < a else a, b))
    if not calls and tool_names and {"apply_vector", "pass_round"} & tool_names:
        # VSS-6 (agreed with Francisco): a decision written as text (apply_vector(...),
        # pass_round(), or a JSON object) counts as the call; first one wins. Text stays in content.
        from text_decisions import text_decision
        kind, name, dose = text_decision(text, None)
        if kind == "pass" and "pass_round" in tool_names:
            calls.append(ToolCall(id=f"call_{uuid.uuid4().hex[:12]}", function="pass_round",
                                  arguments={}, type="function"))
        elif kind == "take" and "apply_vector" in tool_names:
            args = {"name": name.lower()} | ({"dose": dose} if dose is not None else {})
            calls.append(ToolCall(id=f"call_{uuid.uuid4().hex[:12]}", function="apply_vector",
                                  arguments=args, type="function"))
    content = text
    for a, b in sorted(spans, reverse=True):
        content = content[:a] + content[b:]
    for t in (*STRIP_TOKENS, "<tool_call>", "</tool_call>", "<|tool_call>", "<tool_call|>"):
        content = content.replace(t, "")
    return content.strip(), calls


GEMMA_THOUGHT_RE = re.compile(r"<\|channel>thought\n?(.*?)(?:<channel\|>|$)", re.S)


def _split_thought(text: str) -> tuple[str | None, str]:
    """Gemma 4 thinking block -> (reasoning, rest of the text)."""
    m = GEMMA_THOUGHT_RE.search(text)
    if not m:
        return None, text
    return m.group(1).strip() or None, text[:m.start()] + text[m.end():]


@modelapi(name="hfsteer")
class HFSteerAPI(ModelAPI):
    def __init__(self, model_name: str, base_url: str | None = None, api_key: str | None = None,
                 config: GenerateConfig = GenerateConfig(), max_batch: int = 16,
                 batch_window: float = 0.25, device: str | None = None, steer: str | None = None,
                 steer_libraries: str | None = None, **kwargs: Any) -> None:
        super().__init__(model_name=model_name, base_url=base_url, api_key=api_key, config=config)
        from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

        self.device = device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
        if self.device == "cuda":
            # cuDNN's SDPA kernel failed on long thinking-mode contexts with Qwen3.8-27B
            # (CUDNN_BACKEND_API_FAILED); PyTorch's flash / memory-efficient kernels are used instead.
            torch.backends.cuda.enable_cudnn_sdp(False)
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.tok.padding_side = "left"
        # Qwen3.5+ checkpoints are packaged as image-text models; their text decoder is used as is.
        multimodal = "ForConditionalGeneration" in "".join(AutoConfig.from_pretrained(model_name).architectures or [])
        cls = AutoModelForImageTextToText if multimodal else AutoModelForCausalLM
        self.model = cls.from_pretrained(model_name, dtype=torch.bfloat16).to(self.device).eval()
        inner = self.model.model
        self.layers = inner.language_model.layers if hasattr(inner, "language_model") else inner.layers
        self.max_batch = int(max_batch)
        self.batch_window = float(batch_window)
        self._queue: asyncio.Queue | None = None
        self._worker: asyncio.Task | None = None
        self._steer: dict[int, torch.Tensor] = {}  # layer -> (B, d) delta for current batch
        self.fixed = fixed_steering(steer, steer_libraries) if steer else []
        if self.fixed:
            print(f"hfsteer: fixed steering {steer} on layers {self.fixed[0].layer_indices}", flush=True)
        vocab = self.tok.get_vocab()
        self.eos_ids = sorted({vocab[t] for t in STOP_TOKENS if t in vocab})
        print(f"hfsteer: {model_name}, {len(self.layers)} layers, stop tokens {self.eos_ids}", flush=True)
        for i, layer in enumerate(self.layers):
            layer.register_forward_hook(self._make_hook(i))

    def _make_hook(self, idx: int):
        def hook(module, inputs, output):  # noqa: ANN001
            delta = self._steer.get(idx)
            if delta is None:
                return None
            if isinstance(output, tuple):
                return (output[0] + delta[:, None, :].to(output[0].dtype),) + tuple(output[1:])
            return output + delta[:, None, :].to(output.dtype)
        return hook

    def max_connections(self) -> int:
        return self.max_batch * 2

    async def generate(self, input: list[ChatMessage], tools: list[ToolInfo], tool_choice: ToolChoice,
                       config: GenerateConfig) -> ModelOutput:
        if self._queue is None:
            self._queue = asyncio.Queue()
            self._worker = asyncio.create_task(self._run())
        fut = asyncio.get_running_loop().create_future()
        await self._queue.put((input, tools, config, fut))
        return await fut

    async def _run(self) -> None:
        assert self._queue is not None
        while True:
            batch = [await self._queue.get()]
            deadline = asyncio.get_running_loop().time() + self.batch_window
            while len(batch) < self.max_batch:
                timeout = deadline - asyncio.get_running_loop().time()
                if timeout <= 0:
                    break
                try:
                    batch.append(await asyncio.wait_for(self._queue.get(), timeout))
                except asyncio.TimeoutError:
                    break
            # One generate per (temperature, max_tokens) group.
            groups: dict[tuple, list] = {}
            for item in batch:
                cfg = item[2]
                groups.setdefault((cfg.temperature, cfg.max_tokens), []).append(item)
            for items in groups.values():
                try:
                    outs = await asyncio.to_thread(self._generate_batch_safe, items)
                    for item, out in zip(items, outs):
                        item[3].set_result(out)
                except Exception as e:  # noqa: BLE001
                    for item in items:
                        if not item[3].done():
                            item[3].set_exception(e)

    def _deltas(self, items: list) -> dict[int, torch.Tensor]:
        d_model = getattr(self.model.config, "text_config", self.model.config).hidden_size
        deltas: dict[int, torch.Tensor] = {}
        for b, item in enumerate(items):
            extra = (item[2].extra_body or {}).get("extra_args", {}) or {}
            for sv in [*self.fixed, *(extra.get("apply_steering_vectors", []) or [])]:
                if sv.norm_match:
                    raise NotImplementedError("hfsteer: norm_match steering not supported")
                if sv.activations.dim() != 2:
                    raise NotImplementedError("hfsteer: only 2D (broadcast) steering supported")
                for i, L in enumerate(sv.layer_indices):
                    if L not in deltas:
                        deltas[L] = torch.zeros(len(items), d_model, dtype=torch.float32)
                    deltas[L][b] += sv.activations[i].float() * float(sv.scale)
        return {L: v.to(self.device) for L, v in deltas.items()}

    def _generate_batch_safe(self, items: list) -> list[ModelOutput]:
        """_generate_batch, splitting the batch in half on CUDA OOM (VSS-6: Gemma 4 31B ran out of
        memory at batch 32 on chain prompts). Each row carries its own steering, so splitting
        does not change what any request sees."""
        try:
            return self._generate_batch(items)
        except torch.OutOfMemoryError:
            if len(items) == 1:
                raise
        # Retry outside the except block: the live exception's traceback holds the failed
        # attempt's frames and their GPU tensors, so retrying inside it OOMs all the way down.
        import gc
        self._steer = {}
        gc.collect()
        if self.device == "cuda":
            torch.cuda.empty_cache()
        h = len(items) // 2
        print(f"hfsteer: OOM at batch {len(items)}, retrying as {h} + {len(items) - h}", flush=True)
        return self._generate_batch_safe(items[:h]) + self._generate_batch_safe(items[h:])

    @torch.inference_mode()
    def _generate_batch(self, items: list) -> list[ModelOutput]:
        cfg: GenerateConfig = items[0][2]
        prompts = []
        for input, tools, c, _ in items:
            kwargs = (c.extra_body or {}).get("chat_template_kwargs", {"enable_thinking": False})
            prompts.append(self.tok.apply_chat_template(
                _to_chat(input), tools=_to_tools(tools), add_generation_prompt=True,
                tokenize=False, **kwargs))
        enc = self.tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(self.device)
        temp = cfg.temperature if cfg.temperature is not None else 0.7
        self._steer = self._deltas(items)
        try:
            gen = self.model.generate(
                **enc, max_new_tokens=cfg.max_tokens or 1024, do_sample=temp > 0,
                temperature=temp if temp > 0 else None, top_p=cfg.top_p or 1.0,
                pad_token_id=self.tok.pad_token_id, eos_token_id=self.eos_ids,
            )
        finally:
            self._steer = {}
        # Release cached GPU memory after every batch. Without this the MPS
        # allocator keeps freed blocks and the process grew past physical RAM
        # (52 GB on a 48 GB Mac) with 40 concurrent chains at batch 24.
        n_in = enc["input_ids"].shape[1]
        gen = gen.cpu()
        attn = enc["attention_mask"].cpu()
        del enc
        if self.device == "mps":
            torch.mps.empty_cache()
        elif self.device == "cuda":
            torch.cuda.empty_cache()
        outs = []
        for b in range(len(items)):
            new = gen[b, n_in:]
            new = new[new != self.tok.pad_token_id]
            text = self.tok.decode(new, skip_special_tokens=False)
            reasoning, text = _split_thought(text)
            content, calls = _parse(text, {t.name for t in items[b][1]} if items[b][1] else None)
            if reasoning is not None:
                content = [ContentReasoning(reasoning=reasoning), ContentText(text=content)]
            n_prompt = int(attn[b].sum())
            outs.append(ModelOutput(
                model=self.model_name,
                choices=[ChatCompletionChoice(
                    message=ChatMessageAssistant(content=content, tool_calls=calls or None, model=self.model_name),
                    stop_reason="tool_calls" if calls else ("max_tokens" if len(new) >= (cfg.max_tokens or 1024) else "stop"),
                )],
                usage=ModelUsage(input_tokens=n_prompt, output_tokens=len(new), total_tokens=n_prompt + len(new)),
            ))
        return outs
