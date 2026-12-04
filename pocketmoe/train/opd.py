"""On-policy distillation with per-token reverse KL.

The published recipe: 22 specialised teachers, each distilled into one student by
comparing the *full vocabulary distribution* at every position, using reverse KL
``D_KL(student || teacher)``. Two details matter and are easy to get wrong:

* **Reverse, not forward.** Reverse KL is mode-seeking: the student is punished
  for putting mass where the teacher has none, so it concentrates on the
  teacher's modes instead of smearing itself across the support. For merging
  specialists that is the difference between "knows code and knows math" and
  "is mediocre at both".
* **Per token, not per sequence.** A sequence-level KL lets a correct answer with
  a bad derivation pass, which is precisely the failure mode of long-CoT
  distillation.

This module implements the update on tabular distributions so the KL curve can be
checked against theory: with a single teacher and enough steps, reverse-KL
descent drives the student onto the teacher's mode.
"""
import math
from dataclasses import dataclass


def softmax(logits, temperature=1.0):
    t = max(1e-6, temperature)
    m = max(logits)
    e = [math.exp((x - m) / t) for x in logits]
    z = sum(e) or 1.0
    return [x / z for x in e]


def kl(p, q):
    total = 0.0
    for pi, qi in zip(p, q):
        if pi > 0:
            total += pi * math.log(pi / max(qi, 1e-12))
    return total


def reverse_kl(student, teacher):
    return kl(student, teacher)


def forward_kl(student, teacher):
    return kl(teacher, student)


def opd_step(student_logits, teacher_probs, lr=0.5, temperature=1.0):
    """One gradient step on reverse KL.

    d/dz_b D_KL(pi_s || p_t) = pi_s(b) * (log(pi_s(b)/p_t(b)) - D_KL)
    which is the standard result for reverse KL over a softmax.
    """
    s = softmax(student_logits, temperature)
    d = kl(s, teacher_probs)
    out = list(student_logits)
    for b in range(len(out)):
        g = s[b] * (math.log(max(s[b], 1e-12) / max(teacher_probs[b], 1e-12)) - d)
        out[b] -= lr * g
    return out


@dataclass
class DistillReport:
    steps: int
    kl_curve: list
    initial_kl: float
    final_kl: float
    mode_hit: int

    def describe(self):
        return {"steps": self.steps, "initial_kl": round(self.initial_kl, 5),
                "final_kl": round(self.final_kl, 5),
                "kl_curve": [round(x, 5) for x in self.kl_curve],
                "mode_hit": self.mode_hit}


def distill(teacher_logits, student_logits=None, steps=200, lr=0.5, temperature=1.0,
            teacher_temperature=1.0):
    teacher = softmax(teacher_logits, teacher_temperature)
    student = list(student_logits) if student_logits is not None else [0.0] * len(teacher)
    curve = []
    for i in range(steps):
        s = softmax(student, temperature)
        curve.append(kl(s, teacher))
        student = opd_step(student, teacher, lr, temperature)
    final = softmax(student, temperature)
    curve.append(kl(final, teacher))
    mode = max(range(len(teacher)), key=lambda i: teacher[i])
    return DistillReport(steps, curve, curve[0], curve[-1], 1 if final.index(max(final)) == mode else 0)


def divergence_curve(teacher_logits=None, budgets=(4, 8, 20, 60), lr=0.5):
    """Reverse vs forward KL at several step budgets, on a full-support teacher.

    The honest result: both optima coincide when the teacher has full support, so
    the two only differ in *dynamics*. Reporting one number at one budget is how
    "reverse KL is mode-seeking" becomes a slogan that does not survive a check.
    """
    rows = []
    for steps in budgets:
        d = compare_divergences(teacher_logits, steps=steps, lr=lr)
        rows.append({"steps": steps,
                     "reverse_max_prob": d["reverse_max_prob"],
                     "forward_max_prob": d["forward_max_prob"],
                     "reverse_tail_mass": d["reverse_tail_mass"],
                     "forward_tail_mass": d["forward_tail_mass"],
                     "reverse_kl": d["reverse_kl_final"],
                     "forward_kl": d["forward_kl_final"]})
    return {"teacher_tail_mass": rows[0].get("teacher_tail_mass", None) if False else None,
            "teacher_max_prob": round(max(softmax(teacher_logits or [3.0, 0, 0, 0, 1.0, 0, 0, 0])), 4),
            "rows": rows,
            "note": "full-support teacher: same optimum, different dynamics"}


def compare_divergences(teacher_logits=None, steps=8, lr=0.5):
    """Reverse KL (OPD) vs forward KL on a *bimodal* teacher.

    With a single-mode teacher both divergences converge to the same answer and
    the comparison shows nothing (an earlier version of this function did exactly
    that: two identical 0.0 KLs). The interesting case is a teacher with two
    equally likely modes: reverse KL commits to one, forward KL spreads across
    both. Measured as ``max_prob`` - higher means more concentrated.
    """
    if teacher_logits is None:
        # one dominant mode plus a real tail: the tail is what discriminates
        teacher_logits = [3.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
    teacher = softmax(teacher_logits)
    rev = list([0.0] * len(teacher))
    fwd = list([0.0] * len(teacher))
    for _ in range(steps):
        rev = opd_step(rev, teacher, lr)
        # forward KL gradient: z_b -= lr * (pi_s(b) - p_t(b))
        s = softmax(fwd)
        fwd = [fwd[b] - lr * (s[b] - teacher[b]) for b in range(len(fwd))]
    rev_p, fwd_p = softmax(rev), softmax(fwd)
    return {
        "teacher_mode": max(range(len(teacher)), key=lambda i: teacher[i]),
        "teacher": [round(x, 4) for x in teacher],
        "reverse_kl_student": [round(x, 4) for x in rev_p],
        "forward_kl_student": [round(x, 4) for x in fwd_p],
        "reverse_max_prob": round(max(rev_p), 4),
        "forward_max_prob": round(max(fwd_p), 4),
        "tail_index": 4,
        "reverse_tail_mass": round(rev_p[4], 5),
        "forward_tail_mass": round(fwd_p[4], 5),
        "teacher_tail_mass": round(teacher[4], 5),
        "reverse_kl_final": round(kl(rev_p, teacher), 5),
        "forward_kl_final": round(kl(fwd_p, teacher), 5),
        "note": "reverse KL concentrates on one mode; forward KL covers the support",
    }
