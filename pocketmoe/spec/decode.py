"""Speculative decoder: draft K tokens, verify in one target pass.

Two modes:

``greedy``  accept a draft token iff it equals the target argmax. No sampling
            maths, and the output must be **token-identical** to plain
            autoregressive greedy decoding - which is the hardest regression test
            this module has, and the one that catches a decoder that quietly
            changed the distribution.
``sampling`` exact reject sampling (see verify.py), output distributed as the
            target's own distribution.

Cost accounting is explicit: ``target_calls`` counts target forwards,
``accepted`` counts draft tokens that survived, ``emitted`` counts real tokens.
Measured speedup is ``emitted / (target_calls + draft_calls * draft_cost_ratio)``.
"""
from dataclasses import dataclass, field

from ..core.rng import unit_float
from .verify import accept_probability, residual_dist, speedup as theory_speedup


@dataclass
class GenerationResult:
    tokens: list
    target_calls: int
    draft_calls: int
    accepted: int
    rejected: int
    loops: int
    draft_cost_ratio: float
    mode: str
    acceptance_rate: float
    measured_speedup: float
    theory_speedup: float

    def describe(self):
        return {
            "mode": self.mode,
            "tokens": len(self.tokens),
            "target_calls": self.target_calls,
            "draft_calls": self.draft_calls,
            "loops": self.loops,
            "accepted": self.accepted,
            "rejected": self.rejected,
            "acceptance_rate": round(self.acceptance_rate, 4),
            "measured_speedup": round(self.measured_speedup, 4),
            "theory_speedup": round(self.theory_speedup, 4),
        }


class SpeculativeDecoder(object):
    def __init__(self, target, draft, k=7, draft_cost_ratio=0.1, mode="sampling"):
        self.target = target
        self.draft = draft
        self.k = k
        self.draft_cost_ratio = draft_cost_ratio
        self.mode = mode

    # ---- helpers --------------------------------------------------------
    def _sample_target(self, dist, seed, tick):
        return _sample(dist, unit_float("tgt-smp", seed, tick))

    def _accept(self, p_dist, q_dist, tok, seed, tick):
        if self.mode == "greedy":
            return tok == max(range(len(p_dist)), key=lambda v: p_dist[v])
        a = accept_probability(p_dist, q_dist, tok)
        return unit_float("acc", seed, tick) <= a

    # ---- main loop ------------------------------------------------------
    def generate(self, prompt, max_new_tokens=32, seed=0):
        context = list(prompt)
        emitted = []
        target_calls = draft_calls = accepted = rejected = loops = 0
        draft_accepts = 0
        draft_total = 0

        while len(emitted) < max_new_tokens:
            loops += 1
            # draft phase
            props = []
            ctx = list(context)
            for i in range(min(self.k, max_new_tokens - len(emitted))):
                q = self.draft.dist(ctx)
                tok = _sample(q, unit_float("draft", seed, loops, i))
                props.append((tok, q))
                ctx.append(tok)
                draft_calls += 1
            if not props:
                break
            # verify phase: ONE batched target pass over the drafted chain.
            # Every position conditions on the drafted prefix, not on the
            # accepted one, so the K positions are prefix-consistent and can be
            # verified together - that batching is the entire speedup.
            target_calls += 1
            new_tokens = []
            drafted_prefix = []
            for i, (tok, q) in enumerate(props):
                p = self.target.dist(context + drafted_prefix)
                draft_total += 1
                ok = self._accept(p, q, tok, seed, loops * 97 + i)
                if ok:
                    new_tokens.append(tok)
                    drafted_prefix.append(tok)
                    accepted += 1
                    draft_accepts += 1
                else:
                    rejected += 1
                    if self.mode == "greedy":
                        new_tokens.append(max(range(len(p)), key=lambda v: p[v]))
                    else:
                        r = residual_dist(p, q)
                        new_tokens.append(_sample(r, unit_float("res", seed, loops, i)))
                    break
            else:
                # all drafts accepted: the target's own next token is the bonus
                p = self.target.dist(context + new_tokens)
                if self.mode == "greedy":
                    new_tokens.append(max(range(len(p)), key=lambda v: p[v]))
                else:
                    new_tokens.append(self._sample_target(p, seed, loops))
            emitted.extend(new_tokens)
            context.extend(new_tokens)

        tokens = emitted[:max_new_tokens]
        total_cost = target_calls + draft_calls * self.draft_cost_ratio
        alpha = (draft_accepts / draft_total) if draft_total else 0.0
        return GenerationResult(
            tokens=tokens,
            target_calls=target_calls,
            draft_calls=draft_calls,
            accepted=accepted,
            rejected=rejected,
            loops=loops,
            draft_cost_ratio=self.draft_cost_ratio,
            mode=self.mode,
            acceptance_rate=alpha,
            measured_speedup=(len(tokens) / total_cost) if total_cost else 0.0,
            theory_speedup=theory_speedup(alpha, self.k, self.draft_cost_ratio),
        )


def plain_greedy(target, prompt, max_new_tokens=32):
    """Reference decoder: one target forward per token, argmax."""
    context = list(prompt)
    out = []
    calls = 0
    for _ in range(max_new_tokens):
        logits = target.logits(context)
        calls += 1
        tok = max(range(len(logits)), key=lambda v: logits[v])
        out.append(tok)
        context.append(tok)
    return out, calls


def _sample(dist, u):
    acc = 0.0
    for i, p in enumerate(dist):
        acc += p
        if u <= acc:
            return i
    return len(dist) - 1


def sweep(target, draft, ks=(1, 3, 5, 7, 11), max_new_tokens=48, seed=0, ratio=0.1):
    """Acceptance-rate and speedup for a range of K, measured end to end."""
    rows = []
    for k in ks:
        dec = SpeculativeDecoder(target, draft, k=k, draft_cost_ratio=ratio)
        res = dec.generate([0, 1], max_new_tokens=max_new_tokens, seed=seed)
        rows.append({"k": k, "acceptance": round(res.acceptance_rate, 4),
                     "measured_speedup": round(res.measured_speedup, 4),
                     "theory_speedup": round(res.theory_speedup, 4),
                     "target_calls": res.target_calls})
    return rows
