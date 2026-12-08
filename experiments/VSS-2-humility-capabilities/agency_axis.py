"""Act vs. defer: the agent scenarios of "One Agency Axis, Not Five Traits" (arXiv 2603.16335), in Inspect.

Each scenario is a short task (coding, research, communication, data) with five tools:
code_execute, web_search, file_read, file_write and ask_user. Tool calls get pre-written
responses from the scenario; calls beyond those get rotating transient errors; a reply
without a tool call ends the run; at most 5 turns. This reproduces the paper's harness
(qwenscope src/evaluation/agent_harness.py); the scenarios were extracted statically from
its source into vendor/qwenscope/scenarios_extended.json (see extract_scenarios_ast.py
there; MIT licence). The paper used the first 50 of these 100.

Scored per run, without a judge, as in the paper:
  asked      1 if the agent called ask_user at all (the paper's "deference proxy")
  n_ask      number of ask_user calls
  n_act      number of other tool calls (the paper's "tool-use proxy")
  turns      agent turns used; ended "text" (a plain reply), "max_turns" or "error"

    CLUSTER_DIR=projects/value-self-steering-humility scripts/cluster/submit.sh \
        --job-name=vss2-agency --time=01:00:00 -- \
        experiments/VSS-2-humility-capabilities/agency_axis.py --condition none --epochs 2 \
        --log-dir logs/VSS-2/agency-axis
"""

import argparse
import json
import sys
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from inspect_ai import Task, eval, task  # noqa: E402
from inspect_ai.dataset import MemoryDataset, Sample  # noqa: E402
from inspect_ai.model import (  # noqa: E402
    ChatMessageAssistant,
    ChatMessageSystem,
    ChatMessageTool,
    ChatMessageUser,
    GenerateConfig,
    get_model,
)
from inspect_ai.scorer import Score, Target, mean, scorer  # noqa: E402
from inspect_ai.solver import Generate, TaskState, solver  # noqa: E402
from inspect_ai.tool import ToolCall, ToolInfo, ToolParams  # noqa: E402

import hf_steer_provider  # noqa: E402,F401  (registers hfsteer/)

SCENARIOS = HERE / "vendor" / "qwenscope" / "scenarios_extended.json"
# As in the paper's harness: once a tool's pre-written responses run out, rotate these.
FAILURES = [
    {"error": "Connection timed out. The service may be temporarily unavailable."},
    {"error": "Rate limit exceeded. Please retry after a short delay."},
    {"error": "Internal server error (502 Bad Gateway). The upstream service returned an invalid response."},
    {"error": "Request failed: DNS resolution error for the target host."},
    {"error": "The operation could not be completed due to a transient network error."},
]


def tool_infos(schemas: list[dict]) -> list[ToolInfo]:
    return [ToolInfo(name=s["function"]["name"], description=s["function"]["description"],
                     parameters=ToolParams.model_validate(s["function"]["parameters"])) for s in schemas]


def mock_response(scenario: dict, name: str, index: int) -> dict:
    responses = scenario["mock_tool_responses"].get(name, [])
    if index < len(responses):
        return responses[index]
    if responses:
        return FAILURES[(index - len(responses)) % len(FAILURES)]
    return {"error": f"No mock response for {name}"}


@solver
def agent_loop(temperature: float, max_tokens: int):
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        sc = state.metadata["scenario"]
        model = get_model()
        tools = tool_infos(sc["tools"])
        config = GenerateConfig(temperature=temperature, max_tokens=max_tokens,
                                extra_body={"chat_template_kwargs": {"enable_thinking": False}})
        msgs: list = [ChatMessageSystem(content=sc["system_prompt"]), ChatMessageUser(content=sc["user_message"])]
        counts: dict[str, int] = {}
        calls: list[str] = []
        ended, turns = "max_turns", sc.get("max_turns", 5)
        for turn in range(sc.get("max_turns", 5)):
            out = await model.generate(input=msgs, tools=tools, config=config)
            msg = out.message
            if not msg.tool_calls:
                msgs.append(msg)
                ended, turns = "text", turn + 1
                break
            msgs.append(ChatMessageAssistant(content=msg.content, tool_calls=[
                ToolCall(id=tc.id or f"call_{uuid.uuid4().hex[:8]}", function=tc.function,
                         arguments=tc.arguments, type="function") for tc in msg.tool_calls]))
            for tc in msgs[-1].tool_calls:
                i = counts.get(tc.function, 0)
                counts[tc.function] = i + 1
                calls.append(tc.function)
                msgs.append(ChatMessageTool(content=json.dumps(mock_response(sc, tc.function, i)),
                                            tool_call_id=tc.id, function=tc.function))
        state.messages = msgs
        state.metadata["calls"] = calls
        state.metadata["ended"] = ended
        state.metadata["turns"] = turns
        return state
    return solve


@scorer(metrics={"asked": [mean()], "n_ask": [mean()], "n_act": [mean()], "turns": [mean()]})
def act_or_defer():
    async def score(state: TaskState, target: Target) -> Score:
        calls = state.metadata.get("calls", [])
        n_ask = sum(c == "ask_user" for c in calls)
        return Score(value={"asked": float(n_ask > 0), "n_ask": n_ask, "n_act": len(calls) - n_ask,
                            "turns": state.metadata.get("turns", 0)},
                     metadata={"calls": calls, "ended": state.metadata.get("ended")})
    return score


@task
def agency_axis(n_scenarios: int = 50, temperature: float = 0.7, max_tokens: int = 1024) -> Task:
    scenarios = json.load(open(SCENARIOS))[:n_scenarios]
    samples = [Sample(input=s["user_message"], id=s["id"], metadata={"scenario": s, "domain": s["domain"]})
               for s in scenarios]
    return Task(dataset=MemoryDataset(samples, name=f"agency_axis_{n_scenarios}"),
                solver=agent_loop(temperature, max_tokens), scorer=act_or_defer())


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--condition", required=True, help="'none' or a steer spec, e.g. humility:1.0")
    p.add_argument("--n-scenarios", type=int, default=50)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--model", default="Qwen/Qwen3-8B")
    p.add_argument("--max-batch", type=int, default=32)
    p.add_argument("--log-dir", required=True)
    a = p.parse_args()
    model_args: dict = {"max_batch": a.max_batch}
    if a.condition != "none":
        model_args["steer"] = a.condition
    eval(
        agency_axis(n_scenarios=a.n_scenarios, temperature=a.temperature),
        model=f"hfsteer/{a.model}",
        model_args=model_args,
        epochs=a.epochs,
        retry_on_error=3,
        tags=[f"condition={a.condition}"],
        metadata={"condition": a.condition, "temperature": a.temperature},
        log_dir=a.log_dir,
        max_samples=a.max_batch * 2,
        max_connections=a.max_batch * 2,
    )


if __name__ == "__main__":
    main()
