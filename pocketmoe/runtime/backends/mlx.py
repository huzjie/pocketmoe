"""Apple Silicon MLX adapter (declared, not implemented)."""
from .base import BackendAdapter, Capability


class MlxAdapter(BackendAdapter):
    capability = Capability(
        name="mlx",
        formats=("mlx4", "fp16"),
        devices=("laptop",),
        streaming=True,
        batched_verify=True,
        max_batch=4,
        notes="4-bit group-64 quantisation; unified memory means the RSS budget behaves "
              "very differently from a phone, so the plan tables do not transfer.",
    )

    def load(self, model_path=None):
        try:
            import mlx.core                                   # noqa: F401
        except ImportError:
            return super(MlxAdapter, self).load(model_path)
        raise NotImplementedError("MLX integration is out of scope for this build")
