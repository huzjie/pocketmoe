"""Config loading with defaults, validation and dotted access."""
import os

from . import miniyaml
from .errors import ConfigError
from .spec import get_spec

DEFAULTS = {
    "name": "unnamed",
    "spec": "minicpm5-15b-a2.5b",
    "quant": "q4_k_m",
    "cold_quant": None,
    "device": "iphone18promax",
    "budget": {
        "ctx": 8192,
        "kv_bits": 8,
        "scratch_mb": 192,
        "runtime_mb": 96,
        "headroom_ratio": 0.06,
        "rss_gib": None,
    },
    "routing": {
        "hit_rate": 0.85,
        "prefetch_accuracy": 1.0,
        "lookahead_layers": 1,
        "skew": 1.8,
    },
    "decode": {
        "batch": 1,
        "draft_tokens": 7,
        "draft_accept": 0.72,
    },
    "agent": {
        "max_turns": 12,
        "max_tool_calls": 24,
        "timeout_s": 90,
        "sandbox_root": ".",
        "allow_shell": False,
    },
    "think": {
        "mode": "hybrid",
        "budget_tokens": 2048,
        "verify_rounds": 1,
    },
    "server": {
        "host": "127.0.0.1",
        "port": 8080,
    },
}


def _merge(base, over):
    out = dict(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


class Config(object):
    def __init__(self, data, source="<inline>"):
        self.data = data
        self.source = source
        self.spec = get_spec(data.get("spec", DEFAULTS["spec"]))

    def get(self, path, default=None):
        node = self.data
        for part in path.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def require(self, path):
        sentinel = object()
        value = self.get(path, sentinel)
        if value is sentinel:
            raise ConfigError("missing required key %r" % path, source=self.source)
        return value

    def with_overrides(self, **overrides):
        flat = {}
        for k, v in overrides.items():
            node = flat
            parts = k.split("__")
            for p in parts[:-1]:
                node = node.setdefault(p, {})
            node[parts[-1]] = v
        return Config(_merge(self.data, flat), self.source)

    def describe(self):
        return {
            "name": self.data.get("name"),
            "source": self.source,
            "spec": self.spec.name,
            "quant": self.data.get("quant"),
            "device": self.data.get("device"),
            "ctx": self.get("budget.ctx"),
            "hit_rate": self.get("routing.hit_rate"),
        }


def load(path, defaults=None):
    if not os.path.exists(path):
        raise ConfigError("config not found: %s" % path, path=path)
    raw = miniyaml.load_file(path)
    if not isinstance(raw, dict):
        raise ConfigError("config root must be a mapping", path=path)
    data = _merge(defaults or DEFAULTS, raw)
    _validate(data, path)
    return Config(data, path)


def load_text(text, source="<text>"):
    raw = miniyaml.loads(text)
    if not isinstance(raw, dict):
        raise ConfigError("config root must be a mapping", source=source)
    data = _merge(DEFAULTS, raw)
    _validate(data, source)
    return Config(data, source)


def _validate(data, source):
    from .quant import REGISTRY as QUANTS
    from .devices import PROFILES
    if data.get("spec") not in __import__("pocketmoe.core.spec", fromlist=["SPECS"]).SPECS:
        raise ConfigError("unknown spec %r" % data.get("spec"), source=source)
    if data.get("quant") not in QUANTS:
        raise ConfigError("unknown quant %r" % data.get("quant"), source=source)
    if data.get("cold_quant") is not None and data.get("cold_quant") not in QUANTS:
        raise ConfigError("unknown cold_quant %r" % data.get("cold_quant"), source=source)
    if data.get("device") not in PROFILES:
        raise ConfigError("unknown device %r" % data.get("device"), source=source)
    hr = data.get("routing", {}).get("hit_rate")
    if hr is not None and not (0.0 <= float(hr) <= 1.0):
        raise ConfigError("routing.hit_rate must be within [0,1]", source=source)
    ctx = data.get("budget", {}).get("ctx")
    if ctx is not None and int(ctx) <= 0:
        raise ConfigError("budget.ctx must be positive", source=source)


def dump(cfg, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(miniyaml.dumps(cfg.data))
        fh.write("\n")
