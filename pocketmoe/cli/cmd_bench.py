"""`pocketmoe bench` - four measurements that each test one claim.

roofline   : does the analytic model reproduce the published tok/s
scheduler  : does per-layer capacity + a policy keep up with the roofline
speculative: does draft/verify actually reduce target calls
prefetch   : does the routing-shaped prefetcher beat frequency counting
"""
NAME = "bench"
HELP = "run the roofline, scheduler, speculative and prefetch benchmarks"


def _sweep_rows(points):
    """sweep_hit_rate yields (hit_rate, tok_per_s, bound); make it JSON-legible."""
    return [{"hit_rate": float(p[0]), "tok_per_s": float(p[1]), "bound": p[2]}
            for p in points]


def add(p):
    p.add_argument("--tokens", type=int, default=32, help="tokens per scheduler run")
    p.add_argument("--capacity", type=int, default=None,
                   help="override pinned expert slots")
    p.add_argument("--only", default=None,
                   choices=("roofline", "scheduler", "speculative", "prefetch"),
                   help="run a single benchmark")


def run(args, ctx):
    from ..core.roofline import decode_step, sweep_hit_rate
    from ..core.memory import plan
    from ..moe.scheduler import compare_policies
    from ..spec.mock import MarkovTarget, NGramDraft
    from ..spec.decode import sweep as spec_sweep
    from ..moe.prefetch import compare as prefetch_compare
    from ..utils.table import render
    from ..utils.human import fmt_bytes

    t = ctx.targets()
    want = args.only
    out = {"targets": t.as_dict()}

    if want in (None, "roofline"):
        pts = _sweep_rows(sweep_hit_rate(t.spec, t.quant, t.device, ctx=t.ctx,
                                         kv_bits=t.kv_bits, cold_quant=t.cold_quant))
        st = decode_step(t.spec, t.quant, t.device, 1.0, ctx=t.ctx, kv_bits=t.kv_bits,
                         cold_quant=t.cold_quant)
        out["roofline"] = {"sweep": pts, "ceiling": st.describe()}

    if want in (None, "scheduler"):
        cap = args.capacity
        if cap is None:
            cap = plan(t.spec, t.quant, t.device, ctx=t.ctx, kv_bits=t.kv_bits).pinned_experts
        res = compare_policies(t.spec, t.quant, t.device, cap, tokens=args.tokens,
                               ctx=t.ctx, kv_bits=t.kv_bits, cold_quant=t.cold_quant)
        out["scheduler"] = {"capacity_slots": cap, "policies": res["rows"],
                            "native_vs_les_pct": res["native_vs_les_pct"]}

    if want in (None, "speculative"):
        target = MarkovTarget(vocab=64, order=2, seed=1)
        draft = NGramDraft(target, skill=0.85)
        rows = spec_sweep(target, draft, ks=(1, 3, 5, 7, 11), max_new_tokens=48, seed=1)
        out["speculative"] = {"k_sweep": rows}

    if want in (None, "prefetch"):
        out["prefetch"] = prefetch_compare(t.spec, seed=1, tokens=max(24, args.tokens))

    def view(_):
        lines = ["targets   %s / %s / %s, ctx %d, kv %d-bit"
                 % (t.spec.name, t.quant, getattr(t.device, "name", "?"), t.ctx, t.kv_bits), ""]
        if "roofline" in out:
            c = out["roofline"]["ceiling"]
            lines.append("[roofline] ceiling at 100%% hits: %.2f tok/s (%s bound, %.2f ms/step)"
                         % (c["tok_per_s"], c["bound"], c["total_ms"]))
            lines.append(render(["hit_rate", "tok/s", "bound"],
                                [["%.2f" % r["hit_rate"], "%.2f" % r["tok_per_s"], r["bound"]]
                                 for r in out["roofline"]["sweep"]]))
            lines.append("")
        if "scheduler" in out:
            lines.append("[scheduler] %d pinned slots, %d tokens"
                         % (out["scheduler"]["capacity_slots"], args.tokens))
            rows = [{"scheme": r["name"], "policy": r["policy"],
                     "tok/s": "%.2f" % r["tok_per_s"],
                     "hit rate": "%.3f" % r["hit_rate"],
                     "prefetched": str(r.get("prefetched", 0)),
                     "bound": r["bound"]} for r in out["scheduler"]["policies"]]
            lines.append(render(["scheme", "policy", "tok/s", "hit rate", "prefetched", "bound"],
                                rows))
            lines.append("declared-accuracy ladder is worth %+.1f%% over LES 1.0"
                         % out["scheduler"]["native_vs_les_pct"])
            lines.append("")
        if "speculative" in out:
            lines.append("[speculative] draft/verify vs plain greedy, 48 tokens")
            lines.append(render(["k", "accept", "speedup", "theory", "target calls"],
                                [["%d" % r["k"], "%.3f" % r["acceptance"],
                                  "%.2fx" % r["measured_speedup"], "%.2fx" % r["theory_speedup"],
                                  "%d" % r["target_calls"]]
                                 for r in out["speculative"]["k_sweep"]]))
            lines.append("")
        if "prefetch" in out:
            pf = out["prefetch"]
            lines.append("[prefetch] mean recall over %d tokens, %d MoE layers"
                         % (pf["frequency"]["tokens"], len(pf["frequency"]["per_layer"])))
            rows = [[pf[key]["name"], "%.4f" % pf[key]["mean_recall"]]
                    for key in ("frequency", "les", "native") if key in pf]
            lines.append(render(["prefetcher", "mean recall"], rows))
            lines.append("native beats frequency by %+.1f pp of recall; "
                         "native over LES 1.0 is %+.1f pp"
                         % (pf.get("native_vs_frequency_pp", 0.0),
                            pf.get("native_gain_pp", 0.0)))
        return "\n".join(lines)

    ctx.emit(out, view)
    return 0
