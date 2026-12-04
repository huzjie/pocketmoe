"""The agent loop: budgets, refusals, stop conditions, transcript accounting.

Three budgets, all of them hard stops:

* ``max_turns``      - model invocations
* ``max_tool_calls`` - tool executions (a model can loop on one turn otherwise)
* ``token_budget``   - cumulative tokens, the one that matters on device

A denied tool call is *not* a fatal error: it is fed back to the model as a
failed tool result, because a local agent that dies the first time the sandbox
says no is useless. It does count against the tool budget, so a model that keeps
poking at forbidden paths terminates on its own.
"""
from dataclasses import dataclass, field

from ..core.errors import SandboxError
from .protocol import ToolCall


@dataclass
class Turn:
    index: int
    action: str
    tool: str = ""
    arguments: dict = field(default_factory=dict)
    result_ok: bool = True
    result_excerpt: str = ""
    tokens: int = 0

    def describe(self):
        return {"turn": self.index, "action": self.action, "tool": self.tool,
                "ok": self.result_ok, "tokens": self.tokens,
                "result": self.result_excerpt[:120]}


@dataclass
class Trace:
    task_id: str
    success: bool
    turns: list
    tool_calls: int
    denied: int
    tokens: int
    stop_reason: str
    answer: str = ""

    def describe(self):
        return {"task_id": self.task_id, "success": self.success, "turns": len(self.turns),
                "tool_calls": self.tool_calls, "denied": self.denied, "tokens": self.tokens,
                "stop_reason": self.stop_reason, "answer": self.answer[:80],
                "timeline": [t.describe() for t in self.turns]}


class AgentLoop(object):
    def __init__(self, model, registry, max_turns=12, max_tool_calls=24,
                 token_budget=20000, compact_after=None):
        self.model = model
        self.registry = registry
        self.max_turns = max_turns
        self.max_tool_calls = max_tool_calls
        self.token_budget = token_budget
        self.compact_after = compact_after

    def run(self, task):
        transcript = []
        turns = []
        tool_calls = 0
        denied = 0
        tokens = 0
        stop_reason = "max_turns"
        answer = ""

        for turn in range(self.max_turns):
            if tokens >= self.token_budget:
                stop_reason = "token_budget"
                break
            action = self.model.next_action(task, transcript, turn)
            tokens += action.tokens
            if action.kind == "final":
                turns.append(Turn(turn, "final", tokens=action.tokens,
                                  result_excerpt=action.text))
                answer = action.text
                stop_reason = "final"
                break
            if tool_calls >= self.max_tool_calls:
                stop_reason = "max_tool_calls"
                break
            call = ToolCall("call_%d" % turn, action.tool, dict(action.arguments or {}))
            result = self.registry.call(call.name, call.arguments, call.id)
            tool_calls += 1
            if not result.ok:
                denied += 1
            excerpt = result.content if result.ok else result.error
            turns.append(Turn(turn, "tool", call.name, call.arguments, result.ok,
                              excerpt, action.tokens))
            transcript.append(Turn(turn, "tool", call.name, call.arguments, result.ok,
                                   excerpt, action.tokens))
            if self.compact_after and len(transcript) > self.compact_after:
                transcript = transcript[-self.compact_after:]
                transcript.insert(0, Turn(-1, "compact", result_excerpt="(history compacted)"))

        success = bool(answer) and _answer_matches(answer, task)
        return Trace(str(task.get("id", "task")), success, turns, tool_calls, denied,
                     tokens, stop_reason, answer)


def _answer_matches(answer, task):
    expected = task.get("expect")
    if expected is None:
        return bool(answer)
    return answer.strip() == str(expected).strip()


def run_batch(loop, tasks):
    traces = [loop.run(t) for t in tasks]
    ok = sum(1 for t in traces if t.success)
    return {
        "tasks": len(traces),
        "success": ok,
        "success_rate": round(ok / len(traces), 4) if traces else 0.0,
        "mean_tokens": round(sum(t.tokens for t in traces) / len(traces), 1) if traces else 0.0,
        "mean_turns": round(sum(len(t.turns) for t in traces) / len(traces), 2) if traces else 0.0,
        "denied": sum(t.denied for t in traces),
        "traces": traces,
    }
