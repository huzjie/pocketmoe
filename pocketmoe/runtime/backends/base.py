"""The contract a real backend has to satisfy.

Deliberately small: four methods. A backend that needs more than this is a backend that is
trying to own the scheduler, and the scheduler lives in ``moe``.
"""
from dataclasses import dataclass, field


@dataclass
class Capability:
    """What a backend can actually do, as data rather than as documentation."""

    name: str
    formats: tuple = ()
    devices: tuple = ()
    streaming: bool = True
    batched_verify: bool = False
    max_batch: int = 1
    notes: str = ""

    def supports(self, fmt, device_kind):
        fmt_ok = not self.formats or fmt in self.formats or "any" in self.formats
        dev_ok = not self.devices or device_kind in self.devices or "any" in self.devices
        return fmt_ok and dev_ok

    def describe(self):
        return {"name": self.name, "formats": list(self.formats),
                "devices": list(self.devices), "streaming": self.streaming,
                "batched_verify": self.batched_verify, "max_batch": self.max_batch,
                "notes": self.notes}


class BackendAdapter(object):
    """Base class. Every method raises unless overridden, including ``load``.

    Raising instead of returning a default is intentional: a backend that silently returns
    zeros would make a broken install look like a working one with terrible performance.
    """

    capability = Capability("abstract")

    def __init__(self, config=None):
        self.config = config or {}
        self.loaded = False

    # ---- lifecycle -----------------------------------------------------
    def load(self, model_path=None):
        raise NotImplementedError(
            "%s: this adapter is declared but not implemented in this build; the mock "
            "backend is the one that ships" % self.capability.name)

    def close(self):
        self.loaded = False

    # ---- inference -----------------------------------------------------
    def logits(self, token_ids, positions=None):
        raise NotImplementedError

    def generate(self, prompt_ids, max_tokens=32, sampler=None):
        raise NotImplementedError

    def verify_batch(self, prompt_ids, draft_ids):
        """Verify several drafted tokens in one forward pass.

        Exists as a separate method because it is the single most common way speculative
        decoding silently loses all of its speedup: a backend that only offers per-token
        ``logits`` forces the caller into serial verification.
        """
        raise NotImplementedError

    # ---- introspection -------------------------------------------------
    def describe(self):
        return {"capability": self.capability.describe(), "loaded": self.loaded}
