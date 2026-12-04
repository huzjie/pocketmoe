"""llama.cpp / GGUF adapter (declared, not implemented)."""
from .base import BackendAdapter, Capability


class LlamaCppAdapter(BackendAdapter):
    capability = Capability(
        name="llama.cpp",
        formats=("q2_k", "q3_gud", "q4_k_m", "q6_k", "q8_0"),
        devices=("phone", "laptop", "sbc", "edge"),
        streaming=True,
        batched_verify=True,
        max_batch=8,
        notes="GGUF; the practical path for 2-4 bit weights on ARM. Batched verification "
              "via llama_batch means speculative decoding is viable here.",
    )

    def load(self, model_path=None):
        try:
            import llama_cpp                                   # noqa: F401
        except ImportError:
            return super(LlamaCppAdapter, self).load(model_path)
        raise NotImplementedError("llama.cpp integration is out of scope for this build")
