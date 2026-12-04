"""`pocketmoe serve` - the OpenAI-compatible endpoint."""
NAME = "serve"
HELP = "serve an OpenAI-compatible HTTP API (streaming included)"


def add(p):
    p.add_argument("--host", default=None)
    p.add_argument("--port", type=int, default=None)
    p.add_argument("--backend", default="mock", help="mock (default) or a declared backend")
    p.add_argument("--sampler", default="general-think", help="sampling preset name")
    p.add_argument("--max-tokens", dest="max_tokens", type=int, default=64)


def run(args, ctx):
    from ..runtime.server import serve
    from ..runtime.engine import Engine, EngineConfig
    from ..runtime.backend import open_backend
    from ..runtime.sampler import SamplerConfig
    from ..utils.jsonio import dumps

    t = ctx.targets()
    cfg = EngineConfig(spec=t.spec, quant=t.quant, cold_quant=t.cold_quant,
                       device=t.device, ctx=t.ctx, kv_bits=t.kv_bits,
                       hit_rate=float(ctx.cfg.get("routing.hit_rate", 0.85)),
                       sampler=SamplerConfig.preset(args.sampler),
                       seed=int(ctx.cfg.get("seed", 0) or 0))
    engine = Engine(cfg=cfg, backend=open_backend(args.backend))
    host = args.host or ctx.cfg.get("server.host", "127.0.0.1")
    port = args.port or int(ctx.cfg.get("server.port", 8080))

    if ctx.as_json:
        print(dumps({"listen": "http://%s:%d" % (host, port), "engine": engine.describe()}))
    else:
        print("pocketmoe serving %s on http://%s:%d" % (t.spec.name, host, port))
        print("  GET  /health            liveness + model + estimated tok/s")
        print("  GET  /metrics           prometheus text")
        print("  GET  /v1/models         model card as JSON")
        print("  GET  /v1/plan?ctx=8192  memory plan for an arbitrary context")
        print("  POST /v1/chat/completions   OpenAI schema, stream=true for SSE")
        print("  estimated decode %.2f tok/s on %s" % (engine.tok_per_s_estimate(),
                                                       getattr(t.device, "name", "?")))
    serve(engine=engine, host=host, port=port, verbose=ctx.verbose)
    return 0
