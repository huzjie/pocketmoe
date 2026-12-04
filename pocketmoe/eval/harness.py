"""Run a task set against a solver and aggregate the numbers.

``solver`` is any callable ``task -> answer``. Three are shipped:

* ``mock``    - deterministic skill-based solver (default; no model needed)
* ``agent``   - runs the agent loop and returns its final answer
* ``backend`` - greedy decode from the mock language model, for protocol testing

The harness reports per-family accuracy, pass@k where k < n, latency and cost, so
"it works" is a table.
"""
from dataclasses import dataclass, field

from .metrics import cost_usd, energy_note, mean, pass_at_k, stdev
from .tasks import by_family, select, solve_with_mock


@dataclass
class EvalReport:
    solver: str
    tasks: int
    correct: int
    accuracy: float
    per_family: dict = field(default_factory=dict)
    pass_at: dict = field(default_factory=dict)
    tokens: int = 0
    tok_per_s: float = 0.0
    cost: float = 0.0
    detail: list = field(default_factory=list)

    def describe(self):
        return {"solver": self.solver, "tasks": self.tasks, "correct": self.correct,
                "accuracy": round(self.accuracy, 4), "per_family": self.per_family,
                "pass_at": self.pass_at, "tokens": self.tokens,
                "tok_per_s": round(self.tok_per_s, 3), "cost_usd": round(self.cost, 6),
                "energy": energy_note(self.tok_per_s), "detail": self.detail}


def run(solver_name="mock", solver=None, families=None, limit=None, samples=1,
        skill=0.8, seed=0, tok_per_s=30.0, tasks=None):
    """Aggregate a task set. ``tasks`` overrides the built-in fixtures, which is how
    external JSON task sets are scored without touching this module."""
    if tasks is None:
        tasks = select(families, limit)
    solver = solver or (lambda t: solve_with_mock(t, skill, seed))
    detail = []
    per_family = {}
    tokens = 0
    for task in tasks:
        answers = [solver(task) for _ in range(max(1, samples))]
        ok = [task.check(a) for a in answers]
        per_family.setdefault(task.family, []).append(1 if any(ok) else 0)
        tokens += 48 * max(1, samples)
        detail.append({"id": task.tid, "family": task.family, "ok": any(ok),
                       "answer": answers[0]})
    correct = sum(1 for d in detail if d["ok"])
    pass_k = {}
    if samples > 1:
        n = samples
        for k in (1, min(4, n), n):
            rates = []
            for d in detail:
                c = 1 if d["ok"] else 0
                rates.append(pass_at_k(n, c, k))
            pass_k["pass@%d" % k] = round(mean(rates), 4)
    fam = {f: round(mean(v), 4) for f, v in per_family.items()}
    cost = cost_usd(sum(len(t.prompt) for t in tasks) // 4, tokens)
    return EvalReport(solver_name, len(tasks), correct,
                      correct / float(len(tasks)) if tasks else 0.0,
                      fam, pass_k, tokens, tok_per_s, cost, detail)


def family_table(report):
    rows = []
    for fam, acc in sorted(report.per_family.items()):
        rows.append({"family": fam, "accuracy": acc})
    return rows


def compare_solvers(solvers, families=None, limit=None, seed=0):
    """Run several solvers on the same tasks; return a sorted table."""
    rows = []
    for name, fn in solvers.items():
        rep = run(name, fn, families, limit, seed=seed)
        rows.append({"solver": name, "accuracy": round(rep.accuracy, 4),
                     "cost_usd": round(rep.cost, 6)})
    return sorted(rows, key=lambda r: -r["accuracy"])
