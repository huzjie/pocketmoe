"""`pocketmoe kv` - the context-length question, which is really a paging question."""
NAME = "kv"
HELP = "KV cache cost by context/format, feasibility, and prefix-cache reuse"


def add(p):
    p.add_argument("--table", action="store_true", help="KV bytes across ctx and bits")
    p.add_argument("--feasible", action="store_true", help="longest contexts that fit")
    p.add_argument("--turns", type=int, default=0,
                   help="simulate this many turns through a prefix cache")
    p.add_argument("--per-turn", dest="per_turn", type=int, default=512)
    p.add_argument("--policy", default="sink", choices=("lru", "sink", "heavy"))


def run(args, ctx):
    from ..core.memory import kv_table
    from ..kv.budget import feasible_contexts, best
    from ..kv.quant_kv import table as kvq_table
    from ..kv.prefix_cache import simulate_turns
    from ..utils.human import fmt_bytes
    from ..utils.table import render

    t = ctx.targets()
    out = {"targets": t.as_dict()}

    if args.table or not any((args.feasible, args.turns)):
        out["kv_table"] = kv_table(t.spec)
        out["quant_error"] = kvq_table(head_dim=t.spec.head_dim)
    if args.feasible:
        out["feasible"] = feasible_contexts(t.spec, t.quant, t.device)
        b = best(t.spec, t.quant, t.device)
        out["recommended"] = b if not hasattr(b, "describe") else b.describe()
    if args.turns:
        out["prefix"] = simulate_turns(args.turns, args.per_turn)

    def view(_):
        lines = []
        if "kv_table" in out:
            lines.append("KV cache by context and format (%s, %d KV heads of %d)"
                         % (t.spec.name, t.spec.n_kv_heads, t.spec.head_dim))
            rows = []
            for r in out["kv_table"]:
                rows.append([str(r["ctx"]), fmt_bytes(r["kv16"]),
                             fmt_bytes(r["kv8"]), fmt_bytes(r["kv4"])])
            lines.append(render(["ctx", "fp16", "int8", "int4"], rows))
            lines.append("")
            lines.append("quantisation error at head_dim %d" % t.spec.head_dim)
            lines.append(render(["bits", "temp", "rel. error", "logit drift",
                                 "softmax TV bound"],
                                [[str(r["bits"]), "%.1f" % r["temp"],
                                  "%.4f" % r["relative_error"],
                                  "%.4f" % r["logit_perturbation"],
                                  "%.4f" % r["softmax_tv_bound"]]
                                 for r in out["quant_error"]]))
            lines.append("")
        if "feasible" in out:
            lines.append("contexts that fit a %s budget" % getattr(t.device, "name", "?"))
            rows = []
            for r in out["feasible"]:
                rows.append([str(r["ctx"]), "%d" % r["kv_bits"],
                             fmt_bytes(r["kv_bytes"]),
                             "%.1f%%" % (100 * r["residency"]),
                             "%.3f" % r["tv_bound"],
                             "yes" if r["fits"] else "no"])
            lines.append(render(["ctx", "kv bits", "KV size", "residency", "TV bound",
                                 "fits"], rows))
            rec = out.get("recommended")
            if rec:
                lines.append("recommended: ctx %d at %d bits (%s KV, %.1f%% residency, "
                             "TV bound %.3f)"
                             % (rec["ctx"], rec["kv_bits"], fmt_bytes(rec["kv_bytes"]),
                                100 * rec["residency"], rec["tv_bound"]))
            else:
                lines.append("recommended: nothing fits - the weights alone exceed the budget")
            lines.append("")
        if "prefix" in out:
            p = out["prefix"]
            lines.append("%d turns x %d tokens through a prefix cache"
                         % (args.turns, args.per_turn))
            rows = [[str(t_["turn"]), str(t_["tokens"]), str(t_["blocks"]),
                     str(t_["reused"]), "%.1f%%" % (100 * t_["reuse_ratio"])]
                    for t_ in p["turns"]]
            lines.append(render(["turn", "tokens", "blocks", "reused", "reuse"], rows))
            lines.append("")
            lines.append(render(["metric", "value"], [
                ["blocks total", str(p["total_blocks"])],
                ["blocks reused", str(p["total_reused"])],
                ["reuse ratio", "%.1f%%" % (100 * p["reuse_ratio"])],
            ]))
            lines.append("the shared prefix is cached once, so turn N only prefills "
                         "what it added")
        return "\n".join(lines)

    ctx.emit(out, view)
    return 0
