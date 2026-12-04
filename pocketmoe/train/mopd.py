"""Multi-teacher on-policy distillation (MOPD).

22 teachers, one student, per-token reverse KL, weighted by how relevant each
teacher is to the current domain. The alternative - average the teachers' logits
- is implemented too, because it is the obvious shortcut and the numbers show why
it loses: averaging two confident but disagreeing distributions produces a
distribution that matches neither, and reverse KL against that average cannot
recover either mode.

Reported per domain, so "the student kept 22 specialities" is a table, not a
claim.
"""
import math
from dataclasses import dataclass, field

from ..core.rng import unit_float
from .opd import distill, kl, opd_step, softmax


@dataclass
class Teacher:
    name: str
    logits: list
    domain: str = "general"

    @property
    def probs(self):
        return softmax(self.logits)


def make_teachers(n=22, n_actions=8, seed=0, domains=("code", "math", "agent", "writing")):
    """Specialists that agree *inside* a domain and disagree *across* domains.

    The first version gave every teacher its own preferred action, which made the
    domain target almost uniform and hid the whole effect (student and simple
    average came out identical at 0.30 max-probability). Real specialists share
    most of their distribution; that shared peak is what mode-seeking preserves
    and averaging smears.
    """
    from ..core.rng import fnv1a_32
    teachers = []
    for i in range(n):
        domain = domains[i % len(domains)]
        preferred = fnv1a_32("dom", seed, domain) % n_actions
        logits = []
        for a in range(n_actions):
            base = 2.6 if a == preferred else 0.0
            jitter = (unit_float("tch", seed, i, a) - 0.5) * 0.8
            logits.append(base + jitter)
        teachers.append(Teacher("t%02d" % i, logits, domain))
    return teachers


def weights_for(teachers, domain, sharpness=3.0):
    """Soft domain weights: teachers whose domain matches get most of the mass."""
    raw = []
    for t in teachers:
        match = 1.0 if t.domain == domain else 0.15
        raw.append(match ** sharpness)
    z = sum(raw) or 1.0
    return [r / z for r in raw]


def distill_multi(teachers, domain="all", weights=None, steps=120, lr=0.25, n_actions=8):
    """Weighted reverse KL across teachers. Returns (student_probs, kl_curve)."""
    w = weights or ([1.0 / len(teachers)] * len(teachers))
    student = [0.0] * n_actions
    curve = []
    for step in range(steps):
        s = softmax(student)
        total = 0.0
        grads = [0.0] * n_actions
        for wi, t in zip(w, teachers):
            p = t.probs
            d = kl(s, p)
            total += wi * d
            for b in range(n_actions):
                grads[b] += wi * s[b] * (math.log(max(s[b], 1e-12) / max(p[b], 1e-12)) - d)
        curve.append(total)
        student = [student[b] - lr * grads[b] for b in range(n_actions)]
    return softmax(student), curve


def average_logits(teachers, n_actions=8, weights=None):
    w = weights or ([1.0 / len(teachers)] * len(teachers))
    acc = [0.0] * n_actions
    for wi, t in zip(w, teachers):
        for a in range(n_actions):
            acc[a] += wi * t.logits[a]
    return softmax(acc)


def per_domain_table(teachers, steps=120, lr=0.25, domains=("code", "math", "agent", "writing")):
    """Merged student vs logit-average, scored per domain against that domain's teachers."""
    n_actions = len(teachers[0].logits)
    rows = []
    for domain in domains:
        w = weights_for(teachers, domain)
        student, curve = distill_multi(teachers, domain, w, steps, lr, n_actions)
        # the control: same 22 teachers, no domain weighting. If this scores as
        # well as the weighted run, the whole per-token weighting story is noise.
        student_uniform, _ = distill_multi(teachers, domain, None, steps, lr, n_actions)
        avg = average_logits(teachers, n_actions, w)
        target = _target_probs(teachers, w, n_actions)
        specialist = teachers[w.index(max(w))].probs
        rows.append({
            "kl_student_to_specialist_uniform_weights": round(kl(student_uniform, specialist), 4),
            "student_uniform_max_prob": round(max(student_uniform), 4),
            "domain": domain,
            "kl_student": round(kl(student, target), 4),
            "kl_average": round(kl(avg, target), 4),
            "kl_student_to_specialist": round(kl(student, specialist), 4),
            "kl_average_to_specialist": round(kl(avg, specialist), 4),
            "student_max_prob": round(max(student), 4),
            "average_max_prob": round(max(avg), 4),
            "student_argmax": student.index(max(student)),
            "target_argmax": target.index(max(target)),
            "kl_curve_head": [round(x, 3) for x in curve[:3]],
            "kl_curve_tail": [round(x, 3) for x in curve[-3:]],
        })
    return rows


def _target_probs(teachers, weights, n_actions):
    acc = [0.0] * n_actions
    for wi, t in zip(weights, teachers):
        p = t.probs
        for a in range(n_actions):
            acc[a] += wi * p[a]
    z = sum(acc) or 1.0
    return [x / z for x in acc]


@dataclass
class MOPDReport:
    teachers: int
    rows: list = field(default_factory=list)
    overall_kl: float = 0.0

    def describe(self):
        return {"teachers": self.teachers, "rows": self.rows,
                "overall_kl": round(self.overall_kl, 4)}


def run(n_teachers=22, steps=120, seed=0):
    teachers = make_teachers(n_teachers, seed=seed)
    rows = per_domain_table(teachers, steps=steps)
    overall = sum(r["kl_student"] for r in rows) / len(rows)
    return MOPDReport(n_teachers, rows, overall)
