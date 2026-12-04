"""vLLM / SGLang adapter (declared, not implemented)."""
from .base import BackendAdapter, Capability


class VllmAdapter(BackendAdapter):
    capability = Capability(
        name="vllm",
        formats=("gptq4", "awq4", "fp16", "bf16"),
        devices=("server",),
        streaming=True,
        batched_verify=True,
        max_batch=256,
        notes="server only; included because it is the reference for what batched "
              "verification should look like, not because it runs on a phone.",
    )

    def load(self, model_path=None):
        try:
            import vllm                                         # noqa: F401
        except ImportError:
            return super(VllmAdapter, self).load(model_path)
        raise NotImplementedError("vLLM integration is out of scope for this build")
