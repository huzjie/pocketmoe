"""Synthetic token stream with topic locality.

Why this module exists: a prefetch predictor that also sees the *previous*
token's features can only beat one that does not, if consecutive tokens share
structure. Real text does (a sentence stays on a topic for a dozen tokens), and
random token ids do not - which is how a plausible model ends up "proving" that
the published prefetch trick is worthless.

So the simulator's input distribution is explicit: tokens are drawn from a small
hot set per topic, topics drift every ``topic_len`` tokens, and every token
carries a topic vector its features are mixed with. Change ``jump`` and you
change how much temporal signal the predictor has; that knob is in the config,
not hidden in the code.
"""
from dataclasses import dataclass

from ..core.rng import fnv1a_32, unit_float
from .features import FEAT_DIM, normalize


@dataclass
class Token:
    index: int
    token_id: int
    topic: tuple
    topic_id: int
    pos: int


def topic_vector(topic_id, dim=FEAT_DIM):
    raw = [(fnv1a_32("topic", topic_id, i) / 4294967296.0) * 2 - 1 for i in range(dim)]
    return tuple(normalize(raw))


class TokenStream(object):
    def __init__(self, seed=0, vocab=2000, topic_len=16, n_topics=12,
                 hot_set=24, jump=0.12, dim=FEAT_DIM):
        self.seed = seed
        self.vocab = vocab
        self.topic_len = max(1, topic_len)
        self.n_topics = n_topics
        self.hot_set = hot_set
        self.jump = jump
        self.dim = dim
        self.topics = [topic_vector(t, dim) for t in range(n_topics)]

    def token(self, index):
        pos = index % self.topic_len
        base_topic = index // self.topic_len
        if self.jump and unit_float("jump", self.seed, base_topic) < self.jump:
            base_topic += 1 + fnv1a_32(self.seed, "j", base_topic) % 3
        topic_id = base_topic % self.n_topics
        if unit_float("hot", self.seed, index) < 0.6:
            slot = fnv1a_32("slot", self.seed, topic_id, index // self.topic_len, pos) % self.hot_set
            token_id = (topic_id * 97 + slot * 13) % max(1, self.vocab)
        else:
            token_id = fnv1a_32("id", self.seed, index) % max(1, self.vocab)
        return Token(index, token_id, self.topics[topic_id], topic_id, pos)

    def items(self, n):
        return [self.token(i) for i in range(n)]

    def __iter__(self):
        i = 0
        while True:
            yield self.token(i)
            i += 1
