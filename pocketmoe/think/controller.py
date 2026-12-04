"""Hybrid thinking controller.

The model card advertises a hybrid thinking mode, and the sampling presets differ
between think and non-think. The controller decides, per request:

* ``fast``   - answer directly. Cheapest, and correct for most agent steps.
* ``think``  - spend a thinking budget first.
* ``hybrid`` - think only if the request looks hard (length, code markers, math
               markers, multi-constraint phrasing).
* ``auto``   - hybrid, but the difficulty gate is calibrated against remaining
               budget: if the budget is nearly gone, downgrade to fast.

The difficulty gate is a small deterministic scoring function, not a model. It is
there to be *tunable and inspectable* - the alternative (let the model decide how
long to think) is what the published harness work argues for, but it needs the
model to be good at it; on a 2.5B-active model an explicit gate is the safer
default, and the numbers here let you check whether it pays.
"""
import re
from dataclasses import dataclass

MODES = ("fast", "think", "hybrid", "auto")

HARD_MARKERS = (
    "prove", "proof", "derive", "why does", "explain step", "optimise", "optimize",
    "refactor", "debug", "root cause", "trade-off", "compare", "design",
    "证明", "推导", "为什么", "优化", "重构", "排查", "根因", "权衡", "设计",
)
CODE_MARKERS = ("```", "def ", "class ", "SELECT ", "import ", "function ", "=>")
MATH_MARKERS = ("∑", "∫", "\\frac", "^2", "prime", "modulo", "mod ")


def difficulty(text, context_tokens=0):
    """0..1 heuristic. Printed by the CLI so the gate is inspectable."""
    text = text or ""
    score = 0.0
    lowered = text.lower()
    # One hard marker should be enough to buy thinking: at 0.06 each, a prompt like
    # "debug why the counter overflows" scored 0.07 and the gate never opened, which
    # made hybrid mode indistinguishable from fast. 0.15 each, capped at 0.50, means
    # a single intent word clears the 0.10 gate and three saturate it.
    score += min(0.50, 0.15 * sum(1 for m in HARD_MARKERS if m in lowered))
    score += min(0.20, 0.05 * sum(1 for m in CODE_MARKERS if m in text))
    score += min(0.15, 0.05 * sum(1 for m in MATH_MARKERS if m in text))
    score += min(0.15, len(text) / 4000.0)
    score += min(0.15, context_tokens / 32000.0)
    return round(min(1.0, score), 4)


@dataclass
class ThinkPlan:
    mode: str
    think_tokens: int
    answer_tokens: int
    difficulty: float
    reason: str

    def describe(self):
        return {"mode": self.mode, "think_tokens": self.think_tokens,
                "answer_tokens": self.answer_tokens, "difficulty": self.difficulty,
                "reason": self.reason}


class ThinkController(object):
    def __init__(self, mode="hybrid", think_budget=2048, answer_budget=1024,
                 threshold=0.10, min_think=128):
        if mode not in MODES:
            raise ValueError("mode must be one of %s" % (MODES,))
        self.mode = mode
        self.think_budget = think_budget
        self.answer_budget = answer_budget
        self.threshold = threshold
        self.min_think = min_think

    def plan(self, text, context_tokens=0, budget_remaining=None):
        d = difficulty(text, context_tokens)
        if self.mode == "fast":
            return ThinkPlan("fast", 0, self.answer_budget, d, "mode=fast")
        if self.mode == "think":
            return ThinkPlan("think", self.think_budget, self.answer_budget, d, "mode=think")
        if d < self.threshold:
            return ThinkPlan("fast", 0, self.answer_budget, d,
                             "difficulty %.2f < %.2f" % (d, self.threshold))
        think = int(self.min_think + (self.think_budget - self.min_think) * (d - self.threshold)
                    / max(1e-6, 1.0 - self.threshold))
        reason = "difficulty %.2f >= %.2f" % (d, self.threshold)
        if self.mode == "auto" and budget_remaining is not None and budget_remaining < think + 128:
            return ThinkPlan("fast", 0, self.answer_budget, d,
                             "budget %d < think %d, downgraded" % (budget_remaining, think))
        return ThinkPlan("think", think, self.answer_budget, d, reason)
