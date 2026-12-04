"""`pocketmoe plan` - what fits, what gets pinned, what it would cost to run."""
NAME = "plan"
HELP = "compute the RSS budget plan for a device/quant/context combination"


def add(p):
    p.add_argument("--sweep", action="store_true", help="also print a hit-rate sweep")
    p.add_argument("--target", type=float, default=None,
                   help="solve for the hit rate needed to reach this tok/s")
    p.add_argument("--table", action="store_true", help="KV cost across context lengths")


def run(args, ctx):
    from ..core.memory import plan, kv_table
    from ..core.roofline import decode_step, hit_rate_for_target, sweep_hit_rate
    from ..utils.human import fmt_bytes, fmt_pct
    from ..utils.table import render
    t = ctx.targets()

    p = plan(t.spec, t.quant, t.device, ctx=t.ctx, kv_bits=t.kv_bits)
    head_rate = ctx.cfg.get("routing.hit_rate", 0.85)
    st = decode_step(t.spec, t.quant, t.device, hit_rate=head_rate,
                     ctx=t.ctx, kv_bits=t.kv_bits, cold_quant=t.cold_quant)
    out = {"targets": t.as_dict(), "plan": p.describe(), "decode": st.describe()}

    if args.sweep or args.target is not None:
        pts = sweep_hit_rate(t.spec, t.quant, t.device, ctx=t.ctx, kv_bits=t.kv_bits,
                             cold_quant=t.cold_quant)
        out["sweep"] = [{"hit_rate": float(p[0]), "tok_per_s": float(p[1]), "bound": p[2]}
                        for p in pts]
    if args.target is not None:
        need = hit_rate_for_target(t.spec, t.quant, t.device, args.target,
                                   ctx=t.ctx, kv_bits=t.kv_bits,
                                   cold_quant=t.cold_quant)
        out["required_hit_rate"] = need
    if args.table:
        out["kv_table"] = kv_table(t.spec, ctxs=(4096, 32768, 131072, 524288),
                                   bitss=(16, 8, 4))

    def view(_):
        lines = ["targets   %s / %s / %s, ctx %d, kv %d-bit%s"
                 % (t.spec.name, t.quant, getattr(t.device, "name", "?"), t.ctx, t.kv_bits,
                    "" if not t.cold_quant else " (cold experts %s)" % t.cold_quant),
                 ""]
        rows = [
            ["RSS budget", fmt_bytes(p.rss_budget)],
            ["weights (resident)", fmt_bytes(p.fixed_bytes)],
            ["KV cache", fmt_bytes(p.kv_bytes)],
            ["scratch", fmt_bytes(p.scratch_bytes)],
            ["runtime", fmt_bytes(p.runtime_bytes)],
            ["headroom (6%)", fmt_bytes(p.headroom_bytes)],
            ["expert hot pool", fmt_bytes(p.hot_bytes) + "  <- this is the dial"],
            ["pinned experts", "%d / %d (%.1f%%)" % (p.pinned_experts, p.total_experts,
                                                     100.0 * p.residency)],
            ["fits", "yes" if p.fits else "NO"],
        ]
        lines.append(render(["item", "value"], rows))
        lines.append("")
        lines.append("decode: compute %.2f ms | flash IO %.2f ms | exposed %.2f ms "
                     "-> %.2f tok/s (%s bound at hit rate %.2f)"
                     % (st.compute_s * 1e3, st.io_s * 1e3, st.exposed_io_s * 1e3,
                        st.tok_per_s, st.bound, st.hit_rate))
        if p.warnings:
            lines.append("")
            for w in p.warnings:
                lines.append("! " + w)
        if args.target is not None and out.get("required_hit_rate") is not None:
            lines.append("")
            lines.append("to reach %.1f tok/s you need a %.1f%% expert hit rate"
                         % (args.target, 100.0 * out["required_hit_rate"]))
        if args.sweep:
            lines.append("")
            lines.append(render(["hit_rate", "tok/s", "bound"],
                                [["%.2f" % s["hit_rate"], "%.2f" % s["tok_per_s"], s["bound"]]
                                 for s in out["sweep"]]))
        if args.table:
            lines.append("")
            rows = []
            for ctx_len, d in sorted(out["kv_table"].items(), key=lambda kv: int(kv[0])):
                rows.append([str(ctx_len), fmt_bytes(d["fp16"]), fmt_bytes(d["int8"]),
                             fmt_bytes(d["int4"])])
            lines.append(render(["ctx", "KV fp16", "KV int8", "KV int4"], rows))
        return "\n".join(lines)

    ctx.emit(out, view)
    return 0 if p.fits else 1
