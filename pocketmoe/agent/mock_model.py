"""Deterministic agent policy used by examples, tests and benchmarks.

It is not a language model and does not pretend to be: given a task and the
transcript so far it emits the next action, and its competence is a single
``skill`` parameter. That is enough to exercise the loop (turn budget, tool
budget, refusal handling, stop conditions) without a 15B model in the dependency
list, and it makes the agent benchmarks reproducible.

Two deliberate inefficiencies, because a policy that never wastes a turn makes
the budget machinery untestable:

* with probability ``(1 - skill)`` it re-reads a file it already read;
* after the transcript exceeds ``context_window`` tokens it starts losing track
  (success probability drops), which is what makes compaction measurable.
"""
from dataclasses import dataclass

from ..core.rng import unit_float
from .protocol import ToolCall


@dataclass
class Action:
    kind: str                  # "tool" | "final"
    tool: str = ""
    arguments: dict = None
    text: str = ""
    tokens: int = 32

    def describe(self):
        return {"kind": self.kind, "tool": self.tool, "arguments": self.arguments,
                "text": self.text, "tokens": self.tokens}


class MockAgentModel(object):
    def __init__(self, skill=0.75, context_window=8192, seed=0, tokens_per_turn=48):
        self.skill = skill
        self.context_window = context_window
        self.seed = seed
        self.tokens_per_turn = tokens_per_turn
        self.calls = 0

    def _degradation(self, transcript_tokens):
        if transcript_tokens <= self.context_window:
            return 1.0
        over = (transcript_tokens - self.context_window) / float(self.context_window)
        return max(0.35, 1.0 - 0.45 * over)

    def next_action(self, task, transcript, turn):
        self.calls += 1
        tokens_used = sum(t.tokens for t in transcript)
        eff = self.skill * self._degradation(tokens_used)
        noise = unit_float("act", self.seed, task.get("id"), turn)

        if turn == 0:
            return Action("tool", "fs_list", {"path": task.get("path", ".")},
                          tokens=self.tokens_per_turn)
        if turn == 1:
            target = task.get("target", "README.md")
            return Action("tool", "fs_read", {"path": target}, tokens=self.tokens_per_turn)
        if noise < (1.0 - eff) * 0.5 and turn < 4:
            # wasteful re-read: the mistake compaction and metering are for
            return Action("tool", "fs_read",
                          {"path": task.get("target", "README.md"), "max_lines": 200},
                          tokens=self.tokens_per_turn)
        if noise < eff:
            return Action("final", text=task.get("answer", "done"),
                          tokens=max(8, self.tokens_per_turn // 2))
        return Action("tool", "fs_grep", {"pattern": task.get("needle", "TODO")},
                      tokens=self.tokens_per_turn)
