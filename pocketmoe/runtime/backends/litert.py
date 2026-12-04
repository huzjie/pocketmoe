"""Android / LiteRT adapter (declared, not implemented)."""
from .base import BackendAdapter, Capability


class LiteRtAdapter(BackendAdapter):
    capability = Capability(
        name="litert",
        formats=("int8", "int4"),
        devices=("phone",),
        streaming=True,
        batched_verify=False,
        max_batch=1,
        notes="Android; no batched verification in the published API, so speculative "
              "decoding gains nothing on this backend no matter how good the draft is.",
    )

    def load(self, model_path=None):
        raise NotImplementedError(
            "litert: requires an Android runtime and a converted model; not shipped here")
