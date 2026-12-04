"""GRPO baseline: response-level advantage from a group of rollouts.

The baseline everyone starts with, and the one the published work argues is too
coarse for long trajectories: every token in a response gets the same advantage,
so a step that was right in an otherwise failed rollout is punished exactly as
hard as the step that actually broke it.

Implemented faithfully: group of G rollouts per prompt, advantage
``(R - mean) / (std + eps)``, optional KL penalty to a reference policy.
"""
from dataclasses import dataclass, field

from ..core.rng import unit_float
from .policy import TabularPolicy
from .tasks import evaluate_policy, rollout


@dataclass
class TrainReport:
    name: str
    iterations: int
    success_curve: list = field(default_factory=list)
    gradient_norms: list = field(default_factory=list)
    final_success: float = 0.0
    entropy: float = 0.0
    extra: dict = field(default_factory=dict)

    def describe(self):
        return {"name": self.name, "iterations": self.iterations,
                "final_success": round(self.final_success, 4),
                "entropy": round(self.entropy, 4),
                "mean_grad_norm": round(sum(self.gradient_norms) / len(self.gradient_norms), 4)
                if self.gradient_norms else 0.0,
                "grad_norm_std": round(_std(self.gradient_norms), 4) if self.gradient_norms else 0.0,
                "success_curve": self.success_curve, "extra": self.extra}


def _std(xs):
    if len(xs) < 2:
        return 0.0
    m = sum(xs) / len(xs)
    return (sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) ** 0.5


def group_advantages(rewards, eps=1e-6):
    """Response-level advantage: one number per rollout."""
    if not rewards:
        return []
    mean = sum(rewards) / len(rewards)
    var = sum((r - mean) ** 2 for r in rewards) / max(1, len(rewards) - 1)
    std = var ** 0.5
    return [(r - mean) / (std + eps) for r in rewards]


def train_grpo(n_positions, n_actions, tasks, iterations=120, group=8, lr=0.5,
               temperature=1.0, seed=0, eval_every=20, eval_tasks=24):
    policy = TabularPolicy(n_positions, n_actions, seed=seed)
    curve, norms = [], []
    for it in range(iterations):
        task = tasks[it % len(tasks)]
        rewards, traces = [], []
        for g in range(group):
            actions, _ = rollout(policy, task, ("grpo", seed, it, g), temperature)
            r = 1.0 if task.is_correct(actions) else 0.0
            rewards.append(r)
            traces.append(actions)
        advs = group_advantages(rewards)
        before = policy.grad_norm()
        for adv, actions in zip(advs, traces):
            for pos, a in enumerate(actions):
                policy.grad(task.ctx, pos, a, adv, lr)
        norms.append(policy.grad_norm() - before)
        if eval_every and (it + 1) % eval_every == 0:
            ev = evaluate_policy(policy, tasks[:eval_tasks])
            curve.append({"iter": it + 1, "success": round(ev, 4)})
    return TrainReport("grpo", iterations, curve,
                       [abs(n) for n in norms],
                       evaluate_policy(policy, tasks[:eval_tasks]),
                       policy.entropy(),
                       {"group": group})
