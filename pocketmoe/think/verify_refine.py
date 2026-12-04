"""Generate - verify - refine, the test-time scaling loop the model card describes.

The published claim: the model proposes a solution path, checks its own
derivation, and fixes the holes, which is how a 2.5B-active model reaches gold
medal level on proof problems. The engineering content here is the accounting:

* every round costs tokens, and a verifier that is wrong 30% of the time *adds*
  variance instead of removing it;
* so the loop needs a stopping rule that is not "run 5 rounds": stop when the
  verifier is confident, or when marginal accuracy per 1000 tokens drops.

``RefineResult`` reports accuracy, tokens and the marginal gain per round so the
stopping rule can be evaluated instead of asserted.
"""
from dataclasses import dataclass, field

from ..core.rng import unit_float


@dataclass
class Round:
    index: int
    candidate: str
    verified: bool
    tokens: int
    accepted: bool

    def describe(self):
        return {"round": self.index, "verified": self.verified,
                "tokens": self.tokens, "accepted": self.accepted}


@dataclass
class RefineResult:
    answer: str
    correct: bool
    tokens: int
    rounds: list
    stopped: str

    def describe(self):
        return {"answer": self.answer, "correct": self.correct, "tokens": self.tokens,
                "rounds": len(self.rounds), "stopped": self.stopped,
                "timeline": [r.describe() for r in self.rounds]}


class MockProblem(object):
    """A problem with a known answer, solved with probability by a solver."""

    def __init__(self, pid, answer, difficulty=0.5, seed=0):
        self.pid = pid
        self.answer = str(answer)
        self.difficulty = difficulty
        self.seed = seed

    def propose(self, round_index, think_tokens):
        """Longer thinking improves the chance of a correct proposal."""
        base = 0.35 + 0.45 * (1.0 - self.difficulty)
        gain = min(0.35, think_tokens / 4000.0)
        p = min(0.98, base + gain)
        if unit_float("prop", self.seed, self.pid, round_index) < p:
            return self.answer, True
        return "%s (variant %d)" % (self.answer, round_index), False

    def verify(self, candidate, round_index, verifier_skill=0.8):
        """Verifier says 'looks right' with prob skill if truly right, and lies
        with prob 1-skill if wrong - that asymmetry is what makes it useful."""
        truly_right = candidate == self.answer
        u = unit_float("ver", self.seed, self.pid, round_index)
        if truly_right:
            return u < verifier_skill
        return u < (1.0 - verifier_skill)


class VerifyRefine(object):
    def __init__(self, max_rounds=3, think_tokens=1024, verifier_skill=0.8,
                 min_marginal_gain=0.02):
        self.max_rounds = max_rounds
        self.think_tokens = think_tokens
        self.verifier_skill = verifier_skill
        self.min_marginal_gain = min_marginal_gain

    def solve(self, problem):
        rounds = []
        best = None
        tokens = 0
        prev_conf = 0.0
        stopped = "max_rounds"
        for i in range(self.max_rounds):
            candidate, _ = problem.propose(i, self.think_tokens)
            cost = self.think_tokens + 64
            tokens += cost
            verified = problem.verify(candidate, i, self.verifier_skill)
            rounds.append(Round(i, candidate, verified, cost, verified))
            if verified:
                best = candidate
                stopped = "verified"
                break
            conf = (i + 1) / float(self.max_rounds)
            if conf - prev_conf < self.min_marginal_gain:
                stopped = "marginal_gain"
                break
            prev_conf = conf
        if best is None:
            # never verified: keep the best-effort text but mark it wrong, and
            # say so. Shipping an unverified answer as "correct" is how a
            # verifier loop looks great in a demo and fails in production.
            best = rounds[-1].candidate if rounds else ""
            return RefineResult(best, False, tokens, rounds, "unverified")
        return RefineResult(best, best == problem.answer, tokens, rounds, stopped)


def accuracy_curve(total_rounds=4, problems=40, verifier_skill=0.8, think_tokens=1024, seed=0):
    """Accuracy and token cost as the round budget grows. The stopping table."""
    rows = []
    for rounds in range(1, total_rounds + 1):
        vr = VerifyRefine(max_rounds=rounds, verifier_skill=verifier_skill,
                          think_tokens=think_tokens)
        correct = tokens = 0
        for i in range(problems):
            p = MockProblem("p%d" % i, "A%d" % i, difficulty=0.55, seed=seed)
            res = vr.solve(p)
            correct += 1 if res.correct else 0
            tokens += res.tokens
        rows.append({"rounds": rounds, "accuracy": round(correct / float(problems), 4),
                     "tokens_per_problem": round(tokens / float(problems), 1)})
    for i in range(1, len(rows)):
        d_acc = rows[i]["accuracy"] - rows[i - 1]["accuracy"]
        d_tok = rows[i]["tokens_per_problem"] - rows[i - 1]["tokens_per_problem"]
        rows[i]["marginal_acc_per_1k_tokens"] = round(1000 * d_acc / d_tok, 4) if d_tok else 0.0
    rows[0]["marginal_acc_per_1k_tokens"] = None
    return rows
