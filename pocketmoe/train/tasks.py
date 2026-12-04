"""A sparse-reward chain task, small enough to train tabularly in seconds.

Why this and not a real RL environment: the published post-training story is
"millions of interactive environments, then JustRL-II for stable long-horizon RL".
You cannot reproduce that in a repo, but you *can* reproduce the algorithmic
question it raises - **on a long sparse-reward chain, does token-level credit
assignment beat response-level?** - with a task where the credit structure is
known exactly, so the answer is not confounded by environment noise.

``ChainTask`` has L steps, A candidate actions per step, and reward 1 only if all
L steps are right. The entropy of that reward signal is why a 2.5B model
"rises then collapses" in naive RL: as L grows, the probability of ever seeing a
successful rollout falls exponentially, and a response-level baseline gives the
same advantage to a step you got right and one you got wrong.
"""
from dataclasses import dataclass, field

from ..core.rng import weighted_pick


@dataclass
class ChainTask:
    tid: str
    length: int
    correct: tuple
    n_actions: int = 5
    ctx: int = 0

    def is_correct(self, actions):
        return tuple(actions[: self.length]) == tuple(self.correct)


def make_tasks(n, length=8, n_actions=5, seed=0, n_contexts=4):
    """Tasks come in ``n_contexts`` families; the family is visible to the policy.

    Without a visible context the optimal policy is "pick the modal action at each
    position", which caps success at ~1/n_actions and makes every RL method look
    identical - the first version of this module did exactly that and both GRPO
    and JustRL-II plateaued at 0.375 with no difference between them. The context
    is what makes the task learnable, so the *credit assignment* question is what
    is left to measure.
    """
    tasks = []
    for i in range(n):
        ctx = i % n_contexts
        correct = tuple((ctx * 3 + s * 7 + (0 if i < n_contexts else 0)) % n_actions
                        for s in range(length))
        tasks.append(ChainTask("t%d_%d" % (seed, i), length, correct, n_actions, ctx))
    return tasks


def rollout(policy, task, rng_parts=(), temperature=1.0):
    """Sample one trajectory. Returns (actions, logprob_sum)."""
    actions = []
    logp = 0.0
    for pos in range(task.length):
        probs = policy.probs(task.ctx, pos, temperature)
        a = weighted_pick(list(range(task.n_actions)), probs,
                          "roll", rng_parts, pos, len(actions))
        actions.append(a)
        logp += _log(probs[a] or 1e-9)
    return actions, logp


def _log(x):
    import math
    return math.log(x)


def evaluate_policy(policy, tasks):
    """Greedy success rate - what you would ship."""
    ok = 0
    for task in tasks:
        actions = [policy.argmax(task.ctx, pos) for pos in range(task.length)]
        if task.is_correct(actions):
            ok += 1
    return ok / float(len(tasks)) if tasks else 0.0


@dataclass
class TaskSet(object):
    tasks: list = field(default_factory=list)
    length: int = 8
    n_actions: int = 5

    def eval_split(self, n=32, seed=9999):
        return make_tasks(n, self.length, self.n_actions, seed)
