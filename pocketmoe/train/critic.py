"""Learned critic: value of being at step t of a chain.

Input features are one-hot(position) plus a bias, so the critic can only learn
"how likely is a rollout that reached step t to end in success". That is exactly
the quantity a token-level advantage needs, and it is also the smallest thing
that cannot be represented by a response-level baseline.

Fitted by online least squares with a running target - no libraries, closed form
update per observation, which is all a phone trainer can afford.
"""
from dataclasses import dataclass


@dataclass
class LinearCritic(object):
    n_positions: int
    lr: float = 0.15
    weights: list = None
    bias: float = 0.0
    n_updates: int = 0
    mse: float = 0.0

    def __post_init__(self):
        if self.weights is None:
            self.weights = [0.5] * self.n_positions

    def value(self, pos):
        return self.weights[min(pos, self.n_positions - 1)] + self.bias

    def update(self, pos, target):
        pred = self.value(pos)
        err = target - pred
        i = min(pos, self.n_positions - 1)
        self.weights[i] += self.lr * err
        self.bias += self.lr * err * 0.25
        self.n_updates += 1
        # exponential moving average of squared error, for the report
        self.mse = 0.98 * self.mse + 0.02 * err * err if self.n_updates > 1 else err * err
        return err

    def curve(self):
        return [round(self.value(i), 4) for i in range(self.n_positions)]

    def describe(self):
        return {"values": self.curve(), "bias": round(self.bias, 4),
                "mse": round(self.mse, 4), "updates": self.n_updates}
