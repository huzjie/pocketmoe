"""End-to-end training comparison: GRPO vs JustRL-II on the same chain task.

This is the module the benchmark calls. It returns everything needed to answer
"is token-level credit assignment worth it here" with numbers rather than
adjectives:

* success curve over iterations for both methods
* gradient-norm mean and std (stability, not just final score)
* advantage spread inside a trajectory (how much per-step signal exists)
* the same comparison with ``length_adaptive`` off, to isolate that term
"""
from dataclasses import dataclass, field

from .grpo import train_grpo
from .justrl import JustRLConfig, train_justrl
from .tasks import evaluate_policy, make_tasks
from .policy import TabularPolicy


@dataclass
class Comparison:
    length: int
    iterations: int
    grpo: dict = field(default_factory=dict)
    justrl: dict = field(default_factory=dict)
    justrl_no_length_scale: dict = field(default_factory=dict)
    delta_success: float = 0.0

    def describe(self):
        return {"length": self.length, "iterations": self.iterations,
                "grpo": self.grpo, "justrl": self.justrl,
                "justrl_no_length_scale": self.justrl_no_length_scale,
                "delta_success": round(self.delta_success, 4)}


def compare(length=10, n_actions=2, tasks=8, iterations=250, group=32, seed=0,
            eval_tasks=24):
    train = make_tasks(tasks, length, n_actions, seed=seed)
    eval_set = make_tasks(eval_tasks, length, n_actions, seed=seed + 777)

    g = train_grpo(length, n_actions, train, iterations=iterations, group=group,
                   seed=seed, eval_tasks=eval_tasks)
    j = train_justrl(length, n_actions, train,
                     JustRLConfig(iterations=iterations, group=group, seed=seed,
                                  eval_tasks=eval_tasks))
    j2 = train_justrl(length, n_actions, train,
                      JustRLConfig(iterations=iterations, group=group, seed=seed,
                                   length_adaptive=False, eval_tasks=eval_tasks))

    baseline = evaluate_policy(TabularPolicy(length, n_actions, seed=seed), eval_set)
    gd, jd = g.describe(), j.describe()
    gd["baseline_success"] = round(baseline, 4)
    jd["baseline_success"] = round(baseline, 4)
    # the ablation starts from the same untrained policy, so it reports the same
    # baseline; leaving it out made the comparison table look like it had a
    # different starting point, which is exactly the kind of asymmetry that turns
    # an ablation into an advertisement.
    ablation = _rebuild(j2.describe(), eval_set)
    ablation["baseline_success"] = round(baseline, 4)
    return Comparison(length, iterations, gd, jd, ablation,
                      jd["final_success"] - gd["final_success"])


def _rebuild(desc, eval_set):
    desc = dict(desc)
    desc["note"] = "length_adaptive=False: the ablation for the sqrt(L) term"
    return desc


def length_scaling(max_length=16, iterations=60, seed=0):
    """Gradient norm vs chain length, with and without the 1/sqrt(L) term."""
    rows = []
    for length in range(2, max_length + 1, 2):
        tasks = make_tasks(6, length, 5, seed=seed)
        on = train_justrl(length, 5, tasks, JustRLConfig(iterations=iterations, seed=seed,
                                                         length_adaptive=True, eval_every=0))
        off = train_justrl(length, 5, tasks, JustRLConfig(iterations=iterations, seed=seed,
                                                          length_adaptive=False, eval_every=0))
        rows.append({"length": length,
                     "grad_norm_scaled": round(on.describe()["mean_grad_norm"], 4),
                     "grad_norm_raw": round(off.describe()["mean_grad_norm"], 4)})
    return rows
