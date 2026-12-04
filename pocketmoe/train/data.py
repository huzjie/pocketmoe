"""Data pipeline: verifiability, reward trust, difficulty calibration.

The published JustRL-II pipeline has three filters before any RL happens. They
are cheap to describe and easy to skip, and skipping them is why long-CoT RL
"rises then degrades": noisy samples teach the model to be confidently wrong.

``Verifiable``  a checker exists and is deterministic (unit test, exact match,
                constraint solver) - not a model judge with a temperature.
``Trusted``     the checker does not systematically reward the wrong answer
                (leaked answers, ambiguous prompts, off-by-one parsers).
``Calibrated``  success rate inside the band where the policy can actually learn
                from it (~0.05..0.95); 0% and 100% tasks contribute zero advantage
                and only cost tokens.
"""
from dataclasses import dataclass, field

from ..core.rng import unit_float


@dataclass
class Sample:
    sid: str
    verifiable: bool = True
    trusted: bool = True
    difficulty: float = 0.5      # P(success) estimate for the current policy
    tokens: int = 512
    tags: tuple = ()

    def describe(self):
        return {"sid": self.sid, "verifiable": self.verifiable,
                "trusted": self.trusted, "difficulty": self.difficulty,
                "tokens": self.tokens}


@dataclass
class FilterReport:
    kept: list = field(default_factory=list)
    dropped: dict = field(default_factory=dict)
    tokens_before: int = 0
    tokens_after: int = 0

    def describe(self):
        return {"kept": len(self.kept), "dropped": self.dropped,
                "tokens_before": self.tokens_before, "tokens_after": self.tokens_after,
                "drop_rate": round(len(self.dropped) / max(1, len(self.kept) + sum(self.dropped.values())), 4)
                if self.kept or self.dropped else 0.0}


def filter_samples(samples, low=0.05, high=0.95):
    report = FilterReport()
    report.tokens_before = sum(s.tokens for s in samples)
    for s in samples:
        if not s.verifiable:
            report.dropped["unverifiable"] = report.dropped.get("unverifiable", 0) + 1
            continue
        if not s.trusted:
            report.dropped["reward_untrusted"] = report.dropped.get("reward_untrusted", 0) + 1
            continue
        if s.difficulty < low:
            report.dropped["too_easy"] = report.dropped.get("too_easy", 0) + 1
            continue
        if s.difficulty > high:
            report.dropped["too_hard"] = report.dropped.get("too_hard", 0) + 1
            continue
        report.kept.append(s)
    report.tokens_after = sum(s.tokens for s in report.kept)
    return report


def synthesize(n=200, seed=0, bad_ratio=0.3):
    """Synthetic pool with the three defect types mixed in."""
    out = []
    for i in range(n):
        u = unit_float("syn", seed, i)
        dif = unit_float("dif", seed, i)
        if u < bad_ratio / 3:
            out.append(Sample("s%d" % i, verifiable=False, difficulty=dif))
        elif u < 2 * bad_ratio / 3:
            out.append(Sample("s%d" % i, trusted=False, difficulty=dif))
        elif u < bad_ratio:
            out.append(Sample("s%d" % i, difficulty=0.99 if dif > 0.5 else 0.01))
        else:
            out.append(Sample("s%d" % i, difficulty=0.05 + 0.9 * dif, tokens=256 + int(512 * dif)))
    return out


def curriculum_order(samples, stage=0, stages=3):
    """Sort easy-to-hard, but keep every stage non-empty (avoid a stuck front)."""
    ordered = sorted(samples, key=lambda s: s.difficulty)
    n = len(ordered)
    lo = int(n * stage / stages)
    hi = int(n * (stage + 1) / stages)
    window = ordered[lo:hi] or ordered
    return window
