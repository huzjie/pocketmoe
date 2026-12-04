"""Backend registry and the compatibility answer."""
from ..backend import BACKENDS
from .base import BackendAdapter, Capability
from .llamacpp import LlamaCppAdapter
from .litert import LiteRtAdapter
from .mlx import MlxAdapter
from .vllm import VllmAdapter

REGISTRY = {}


def register(adapter_cls):
    REGISTRY[adapter_cls.capability.name] = adapter_cls
    return adapter_cls


for _cls in (LlamaCppAdapter, MlxAdapter, LiteRtAdapter, VllmAdapter):
    register(_cls)


def get(name):
    if name not in REGISTRY:
        raise KeyError("unknown backend %r (have %s)"
                       % (name, ", ".join(sorted(REGISTRY))))
    return REGISTRY[name]


def available():
    return sorted(REGISTRY)


def listing():
    return [{"name": k, **v.capability.describe()} for k, v in sorted(REGISTRY.items())]


def compatibility(quant, device_kind):
    """Which declared backends claim to support this format on this device kind."""
    rows = []
    for name, cls in sorted(REGISTRY.items()):
        cap = cls.capability
        rows.append({"backend": name, "ok": cap.supports(quant, device_kind),
                     "batched_verify": cap.batched_verify,
                     "note": cap.notes})
    mock = BACKENDS.get("mock")
    if mock is not None:
        rows.insert(0, {"backend": "mock", "ok": True, "batched_verify": True,
                        "note": mock.note})
    return rows
