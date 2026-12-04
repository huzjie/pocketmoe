"""pocketmoe - on-device MoE agent runtime and memory feasibility planner.

Built from the published shape of MiniCPM5-15B-A2.5B (15B total / 2.5B active,
28 layers, 160 routed + 1 shared expert per MoE layer, 524288 token context),
but every module is model-agnostic: feed it any ArchSpec.

Four things the package actually does:

1. accounting   -- what fits in an RSS budget, down to the expert, in any quant
2. scheduling   -- which experts stay pinned, which get prefetched, what is the
                   exposed IO time when the prefetch is only partially right
3. runtime      -- paged KV, draft/verify speculative decode, agent tool loop,
                   OpenAI-compatible streaming server, all on stdlib
4. training     -- JustRL-II token-level credit assignment, MOPD distillation,
                   both measured against a response-level GRPO baseline

Nothing here needs a GPU, a model file, or a network. The backends are
deterministic mocks whose competence is a single ``skill`` knob, so an
experiment is reproducible from the config alone.
"""

__version__ = "1.0.0"
__all__ = ["__version__"]
