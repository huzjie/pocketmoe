"""LES 1.0 vs native prefetch routing, expressed as a scheduler difference.

The published claim: predicting the next layer's experts during the current
layer's compute hides the flash read inside the compute, and predicting it from
learned features (rather than a fixed lookahead heuristic) adds roughly 11 points
of prediction accuracy, which buys roughly 12% decode speed at a 3 GiB budget.

Both halves are measurable here: ``PrefetchProfile`` carries accuracy and the
overlap window, and ``scheduler.simulate`` turns them into time. Nothing is tuned
to force the comparison; if the measured accuracy gain is 6 points, the speed
gain shrinks with it.
"""
from dataclasses import dataclass


@dataclass
class PrefetchProfile:
    name: str
    accuracy: float         # recall@k of the predictor
    overlap_depth: float    # how much of the compute window can hide IO (0..1)
    note: str = ""

    def describe(self):
        return {"name": self.name, "accuracy": self.accuracy,
                "overlap_depth": self.overlap_depth, "note": self.note}


#: No prediction at all: every miss is a synchronous stall.
NO_PREFETCH = PrefetchProfile("none", 0.0, 0.0, "load on demand")

#: LES 1.0: the lookahead is issued when the previous layer finishes, so only the
#: tail of the compute window can hide the read.
LES_10 = PrefetchProfile("les-1.0", 0.74, 0.80,
                         "lookahead issued after the layer finishes")

#: Native prefetch routing: issued during the current layer's compute.
NATIVE = PrefetchProfile("native", 0.85, 1.0,
                         "centroid model + previous-token persistence")


def profiles(spec, seed=0, tokens=48, bias_decay=1.5, stream=None):
    """Measure both predictors on the current spec, then return real profiles."""
    from .prefetch import compare
    cmp = compare(spec, seed=seed, tokens=tokens, bias_decay=bias_decay,
                  stream=stream)
    les = PrefetchProfile("les-1.0", round(cmp["les"]["mean_recall"], 4), 0.80,
                          "centroid model on current-layer features")
    native = PrefetchProfile("native", round(cmp["native"]["mean_recall"], 4), 1.0,
                             "centroid model + previous-token persistence")
    return {"none": NO_PREFETCH, "les": les, "native": native,
            "frequency": cmp["frequency"]["mean_recall"],
            "gain_pp": round(100 * (native.accuracy - les.accuracy), 2)}
