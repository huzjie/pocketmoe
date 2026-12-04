"""JustRL-II: token-level credit assignment with a learned critic.

Three pieces, all of them necessary:

1. **Learned critic.** V(s_t) from a critic trained on the same rollouts. The
   advantage for step t is ``R - V(t)``, not ``R - group_mean``: a step taken at
   position 6 of an 8-step chain that failed is judged against the fact that
   *most* rollouts that reached position 6 were already doomed.
2. **Length-adaptive advantage.** Divide by ``sqrt(L)``. Without it the gradient
   norm grows roughly with ``sqrt(L)``, so a batch mixing short and long tasks is
   dominated by the long ones and the short ones stop learning.
3. **Group structure kept.** Advantages are still computed inside a group of
   rollouts of the same prompt, then rescaled - the published scheme keeps GRPO's
   variance reduction and adds the critic on top, rather than replacing it.

The measurable claim: on long sparse-reward chains, JustRL-II reaches higher
success in the same number of iterations, with *lower* gradient-norm variance.
"""
from dataclasses import dataclass

from .critic import LinearCritic
from .grpo import TrainReport, group_advantages
from .policy import TabularPolicy
from .tasks import evaluate_policy, rollout


@dataclass
class JustRLConfig(object):
    iterations: int = 120
    group: int = 8
    lr: float = 0.5
    temperature: float = 1.0
    critic_lr: float = 0.15
    length_adaptive: bool = True
    critic_blend: float = 0.7
    seed: int = 0
    eval_every: int = 20
    eval_tasks: int = 24


def train_justrl(n_positions, n_actions, tasks, cfg=None):
    cfg = cfg or JustRLConfig()
    policy = TabularPolicy(n_positions, n_actions, seed=cfg.seed)
    critic = LinearCritic(n_positions, cfg.critic_lr)
    curve, norms, adv_spread = [], [], []

    for it in range(cfg.iterations):
        task = tasks[it % len(tasks)]
        rewards, traces = [], []
        for g in range(cfg.group):
            actions, _ = rollout(policy, task, ("justrl", cfg.seed, it, g), cfg.temperature)
            rewards.append(1.0 if task.is_correct(actions) else 0.0)
            traces.append(actions)

        group_adv = group_advantages(rewards)
        before = policy.grad_norm()
        for adv_group, actions, r in zip(group_adv, traces, rewards):
            length_scale = (task.length ** 0.5) if cfg.length_adaptive else 1.0
            step_advs = []
            for pos, a in enumerate(actions):
                v = critic.value(pos)
                # blend the critic with the group baseline: at the start the
                # critic is untrained, and a pure critic advantage is noise
                adv = (1.0 - cfg.critic_blend) * adv_group + cfg.critic_blend * (r - v)
                adv /= length_scale
                step_advs.append(adv)
                policy.grad(task.ctx, pos, a, adv, cfg.lr)
            adv_spread.append(step_advs)
            # critic target: did this trajectory succeed, from this position on
            for pos in range(len(actions)):
                critic.update(pos, r)
        norms.append(abs(policy.grad_norm() - before))
        if cfg.eval_every and (it + 1) % cfg.eval_every == 0:
            curve.append({"iter": it + 1,
                          "success": round(evaluate_policy(policy, tasks[:cfg.eval_tasks]), 4)})

    spread = _mean_std(adv_spread)
    return TrainReport("justrl-ii", cfg.iterations, curve, norms,
                       evaluate_policy(policy, tasks[:cfg.eval_tasks]),
                       policy.entropy(),
                       {"critic": critic.describe(), "advantage_spread": round(spread, 4),
                        "length_adaptive": cfg.length_adaptive})


def _mean_std(rows):
    """Mean within-trajectory advantage spread: token-level signal, quantified."""
    spreads = []
    for row in rows:
        if not row:
            continue
        m = sum(row) / len(row)
        spreads.append((sum((x - m) ** 2 for x in row) / len(row)) ** 0.5)
    return sum(spreads) / len(spreads) if spreads else 0.0
