"""Shared state for one CLI invocation: config, resolved targets, output mode."""
from ..core import config as config_mod
from ..core import presets
from ..core import devices
from ..core import quant as quant_mod


class Targets(object):
    """The five things almost every command needs, already resolved."""

    __slots__ = ("spec", "quant", "cold_quant", "device", "ctx", "kv_bits")

    def __init__(self, spec, quant, cold_quant, device, ctx, kv_bits):
        self.spec = spec
        self.quant = quant
        self.cold_quant = cold_quant
        self.device = device
        self.ctx = ctx
        self.kv_bits = kv_bits

    def as_dict(self):
        return {"spec": self.spec.name, "quant": self.quant,
                "cold_quant": self.cold_quant,
                "device": getattr(self.device, "name", None),
                "ctx": self.ctx, "kv_bits": self.kv_bits}


class Context(object):
    def __init__(self, args):
        self.args = args
        self.verbose = bool(getattr(args, "verbose", False))
        self.as_json = bool(getattr(args, "json", False))
        self.cfg = _load(args)

    # ---- targets -------------------------------------------------------
    def targets(self):
        a = self.args
        cfg = self.cfg
        spec = cfg.spec
        quant = getattr(a, "quant", None) or cfg.get("quant")
        if quant not in quant_mod.REGISTRY:
            raise SystemExit("unknown quant %r (have %s)"
                             % (quant, ", ".join(sorted(quant_mod.REGISTRY))))
        cold = getattr(a, "cold_quant", None)
        if cold is None:
            cold = cfg.get("cold_quant")
        dev_name = getattr(a, "device", None) or cfg.get("device")
        device = devices.get(dev_name)
        ctx = getattr(a, "ctx", None)
        ctx = int(ctx if ctx is not None else cfg.get("budget.ctx"))
        kv_bits = getattr(a, "kv_bits", None)
        kv_bits = int(kv_bits if kv_bits is not None else cfg.get("budget.kv_bits"))
        return Targets(spec, quant, cold, device, ctx, kv_bits)

    # ---- output --------------------------------------------------------
    def emit(self, obj, renderer=None):
        """JSON when asked, otherwise let the command format a human view."""
        from ..utils.jsonio import dumps
        if self.as_json:
            print(dumps(obj))
            return
        if renderer is not None:
            text = renderer(obj)
            if text:
                print(text)

    def note(self, msg):
        if self.verbose:
            import sys
            sys.stderr.write(msg + "\n")


def _load(args):
    path = getattr(args, "config", None)
    if path:
        return config_mod.load(path)
    preset = getattr(args, "preset", None)
    if preset:
        return presets.get(preset)
    return config_mod.load_text("name: default\n")
