"""Named deployment presets.

Each preset is a full config dict: copy one, change the device, and the numbers
in ``python -m pocketmoe plan`` move for a reason you can name.
"""
from .config import DEFAULTS, _merge, Config

_RAW = {
    "phone_3gb": {
        "name": "phone-3gb-q4",
        "device": "iphone18promax",
        "quant": "q4_k_m",
        "budget": {"ctx": 8192, "kv_bits": 8, "headroom_ratio": 0.06},
        "routing": {"hit_rate": 0.85, "prefetch_accuracy": 1.0, "skew": 1.8},
    },
    "phone_3gb_q3": {
        "name": "phone-3gb-q3",
        "device": "iphone18promax",
        "quant": "q3_gud",
        "budget": {"ctx": 8192, "kv_bits": 8},
        "routing": {"hit_rate": 0.81, "prefetch_accuracy": 1.0, "skew": 1.6},
    },
    "phone_3gb_mixed": {
        "name": "phone-3gb-q4-hot-int2-cold",
        "device": "iphone18promax",
        "quant": "q4_k_m",
        "cold_quant": "int2",
        "budget": {"ctx": 8192, "kv_bits": 8},
        "routing": {"hit_rate": 0.74, "prefetch_accuracy": 1.0, "skew": 1.5},
        "note": "4-bit hot set + 2-bit cold copy; the mix that reconciles 30 tok/s with 3 GiB",
    },
    "phone_longctx": {
        "name": "phone-longctx-paged",
        "device": "iphone18promax",
        "quant": "q4_k_m",
        "budget": {"ctx": 131072, "kv_bits": 4, "headroom_ratio": 0.04},
        "routing": {"hit_rate": 0.62, "prefetch_accuracy": 0.95, "skew": 1.9},
        "note": "512K is reached by paging, not by resident KV",
    },
    "snapdragon_6gb": {
        "name": "snapdragon-6gb",
        "device": "snapdragon_x2_elite",
        "quant": "q4_k_m",
        "budget": {"ctx": 32768, "kv_bits": 8},
        "routing": {"hit_rate": 0.93, "prefetch_accuracy": 1.0},
    },
    "laptop_16gb": {
        "name": "laptop-16gb",
        "device": "m4_air_16gb",
        "quant": "q4_k_m",
        "budget": {"ctx": 131072, "kv_bits": 8},
        "routing": {"hit_rate": 1.0, "prefetch_accuracy": 1.0},
    },
    "edge_board": {
        "name": "rk3588-edge",
        "device": "rk3588",
        "quant": "q3_gud",
        "budget": {"ctx": 4096, "kv_bits": 8},
        "routing": {"hit_rate": 0.45, "prefetch_accuracy": 0.7, "skew": 1.4},
    },
    "server_reference": {
        "name": "h100-reference",
        "device": "server_h100",
        "quant": "bf16",
        "budget": {"ctx": 65536, "kv_bits": 16},
        "routing": {"hit_rate": 1.0, "prefetch_accuracy": 1.0},
    },
}


def names():
    return sorted(_RAW)


def get(name):
    if name not in _RAW:
        raise KeyError("unknown preset %r (have: %s)" % (name, ", ".join(names())))
    return Config(_merge(DEFAULTS, _RAW[name]), "preset:%s" % name)


def all_presets():
    return {n: get(n) for n in names()}
