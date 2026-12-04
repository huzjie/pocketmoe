"""`pocketmoe calibrate` - turn a target speed into the conditions that hit it.

The question everyone asks about an on-device MoE is "will it do N tok/s". The
honest answer is a comparison of two numbers that come from different models:

* what the roofline *requires* - an expert hit rate, solved by bisection
* what the scheduler can actually *deliver* at this budget - measured

Reporting only the first makes an unachievable target look easy; reporting only
the second hides how far it is from the published figure.
"""
NAME = "calibrate"
HELP = "solve for the conditions needed to hit a target tok/s, and show the trade-offs"


def add(p):
    p.add_argument("--target", type=float, action="append", default=None,
                   help="target tok/s (repeatable, default 30 and 50)")
    p.add_argument("--formats", action="store_true",
                   help="also sweep weight formats and KV bits")
    p.add_argument("--tokens", type=int, default=16, help="tokens per measurement")


def _measured_hit(t, capacity, tokens=16):
    """Best hit rate the scheduler can reach at this capacity, and how."""
    from ..moe.scheduler import simulate
    from ..moe.prefetch import CentroidPrefetcher
    from ..moe.les import NATIVE
    plain = simulate(t.spec, t.quant, t.device, capacity, policy="pinned",
                     tokens=tokens, ctx=t.ctx, kv_bits=t.kv_bits,
                     cold_quant=t.cold_quant)
    best = simulate(t.spec, t.quant, t.device, capacity, policy="admission",
                    prefetcher=CentroidPrefetcher(t.spec, mode="native"), profile=NATIVE,
                    tokens=tokens, ctx=t.ctx, kv_bits=t.kv_bits,
                    cold_quant=t.cold_quant)
    return plain, best


def run(args, ctx):
    from ..core.roofline import hit_rate_for_target, decode_step
    from ..core.memory import plan, implied_skew
    from ..core.quant import listing as quant_listing
    from ..core.devices import unlimited
    from ..utils.table import render

    t = ctx.targets()
    targets = args.target or [30.0, 50.0]
    out = {"targets": t.as_dict(), "solutions": {}}

    base = plan(t.spec, t.quant, t.device, ctx=t.ctx, kv_bits=t.kv_bits)
    plain, best = _measured_hit(t, base.pinned_experts, args.tokens)
    ceiling = best.hit_rate
    out["measured"] = {"capacity_slots": base.pinned_experts,
                       "residency_pct": round(100 * base.residency, 2),
                       "pinned_hit_rate": round(plain.hit_rate, 4),
                       "prefetch_hit_rate": round(best.hit_rate, 4),
                       "pinned_tok_s": round(plain.tok_per_s, 3),
                       "prefetch_tok_s": round(best.tok_per_s, 3),
                       "implied_skew": implied_skew(base.residency, 160, plain.hit_rate)}
    out["best_measured_tok_s"] = round(best.tok_per_s, 3)

    cold_opts = [t.cold_quant] if t.cold_quant else [None, "int2"]
    for tgt in targets:
        rows = []
        for cold in cold_opts:
            need = hit_rate_for_target(t.spec, t.quant, t.device, tgt, ctx=t.ctx,
                                       kv_bits=t.kv_bits, cold_quant=cold)
            row = {"target_tok_s": tgt, "cold_quant": cold,
                   "required_hit_rate": None if need is None else round(need, 4)}
            if need is not None:
                row["reachable"] = need <= ceiling
                row["gap_pp"] = round(100.0 * max(0.0, need - ceiling), 2)
            rows.append(row)
        out["solutions"]["%.0f" % tgt] = rows

    free = decode_step(t.spec, t.quant, unlimited(t.device), 1.0, ctx=t.ctx,
                       kv_bits=t.kv_bits, cold_quant=t.cold_quant)
    out["unconstrained"] = free.describe()

    if args.formats:
        fmt_rows = []
        for q in quant_listing():
            st = decode_step(t.spec, q["name"], t.device, 1.0, ctx=t.ctx,
                             kv_bits=t.kv_bits)
            p = plan(t.spec, q["name"], t.device, ctx=t.ctx, kv_bits=t.kv_bits)
            fmt_rows.append({"format": q["name"],
                             "eff_bits": round(q["effective_bits"], 2),
                             "fits": p.fits,
                             "pinned_experts": p.pinned_experts,
                             "ceiling_tok_s": round(st.tok_per_s, 2),
                             "bound": st.bound})
        out["formats"] = fmt_rows

    def view(_):
        m = out["measured"]
        lines = ["device %s, %s, ctx %d, kv %d-bit"
                 % (getattr(t.device, "name", "?"), t.quant, t.ctx, t.kv_bits),
                 "",
                 render(["measured", "value"], [
                     ["pinned slots", "%d of %d experts (%.1f%%)"
                      % (m["capacity_slots"], base.total_experts, m["residency_pct"])],
                     ["hit rate, pinning only", "%.3f  -> %.2f tok/s"
                      % (m["pinned_hit_rate"], m["pinned_tok_s"])],
                     ["hit rate, + native prefetch", "%.3f  -> %.2f tok/s"
                      % (m["prefetch_hit_rate"], m["prefetch_tok_s"])],
                     ["implied traffic skew", "%.2f  (1.0 = flatter than any Zipf "
                      "in the grid)" % (m["implied_skew"]
                                        if m["implied_skew"] is not None else 0.0)],
                 ]),
                 ""]
        for tgt, rows in out["solutions"].items():
            lines.append("to reach %s tok/s:" % tgt)
            disp = []
            for r in rows:
                cold = "cold %s" % (r["cold_quant"] or "off")
                if r["required_hit_rate"] is None:
                    disp.append([cold, "-", "not reachable at any hit rate", "-"])
                else:
                    disp.append([cold, "%.1f%%" % (100 * r["required_hit_rate"]),
                                 "yes" if r["reachable"] else "no",
                                 "0" if r["reachable"] else "%.1f pp short" % r["gap_pp"]])
            lines.append(render(["cold experts", "hit rate required", "reachable",
                                 "gap vs best measured"], disp))
            lines.append("")
        lines.append("with the RSS limit removed the model would do %.1f tok/s (%s bound)"
                     % (out["unconstrained"]["tok_per_s"], out["unconstrained"]["bound"]))
        lines.append("the measured ceiling is what this simulator can produce at this "
                     "budget; the required column is what the roofline demands. Where they "
                     "disagree, the gap is the whole engineering problem.")
        if args.formats:
            lines.append("")
            lines.append(render(["format", "eff bits", "fits", "pinned", "ceiling tok/s",
                                 "bound"],
                                [[r["format"], "%.2f" % r["eff_bits"],
                                  "yes" if r["fits"] else "no", str(r["pinned_experts"]),
                                  "%.2f" % r["ceiling_tok_s"], r["bound"]]
                                 for r in out["formats"]]))
        return "\n".join(lines)

    ctx.emit(out, view)
    return 0
