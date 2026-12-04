"""`pocketmoe report` - one markdown file with every measured number and its conditions."""
NAME = "report"
HELP = "generate a markdown report with budget, decode, bench, eval and calibration"


def add(p):
    p.add_argument("--out", default="reports/pocketmoe.md")
    p.add_argument("--samples", type=int, default=4)
    p.add_argument("--skill", type=float, default=0.8)


def run(args, ctx):
    from ..core.memory import plan
    from ..core.roofline import decode_step, hit_rate_for_target
    from ..eval.harness import run as eval_run
    from ..eval.report import build, budget_section, eval_section
    from ..moe.scheduler import compare_policies
    from ..spec.mock import MarkovTarget, NGramDraft
    from ..spec.decode import sweep as spec_sweep
    from ..utils.table import render

    t = ctx.targets()
    p = plan(t.spec, t.quant, t.device, ctx=t.ctx, kv_bits=t.kv_bits)
    st = decode_step(t.spec, t.quant, t.device, 0.85, ctx=t.ctx, kv_bits=t.kv_bits,
                     cold_quant=t.cold_quant)
    rep = eval_run("mock@%.2f" % args.skill,
                   lambda task: __import__("pocketmoe.eval.tasks", fromlist=["x"])
                   .solve_with_mock(task, args.skill, 0),
                   samples=args.samples)

    target = MarkovTarget(vocab=64, order=2, seed=1)
    draft = NGramDraft(target, skill=0.85)
    spec_rows = spec_sweep(target, draft, ks=(1, 3, 5, 7), max_new_tokens=48, seed=1)
    sched = compare_policies(t.spec, t.quant, t.device, p.pinned_experts, tokens=16,
                             ctx=t.ctx, kv_bits=t.kv_bits,
                             cold_quant=t.cold_quant)["rows"]
    need30 = hit_rate_for_target(t.spec, t.quant, t.device, 30.0, ctx=t.ctx,
                                 kv_bits=t.kv_bits, cold_quant=t.cold_quant)

    spec_md = ["## Speculative decode\n",
               render(["k", "accept", "speedup", "theory", "target calls"],
                      [["%d" % r["k"], "%.3f" % r["acceptance"],
                        "%.2fx" % r["measured_speedup"], "%.2fx" % r["theory_speedup"],
                        "%d" % r["target_calls"]] for r in spec_rows])]
    sched_md = ["## Expert scheduling\n",
                render(["scheme", "policy", "tok/s", "hit rate", "bound"],
                       [[r["name"], r["policy"], "%.2f" % r["tok_per_s"],
                         "%.3f" % r["hit_rate"], r["bound"]] for r in sched])]
    cal_md = ["## Calibration\n",
              "At %s / %s / ctx %d, a %.1f%% expert hit rate yields %.2f tok/s."
              % (getattr(t.device, "name", "?"), t.quant, t.ctx, 100 * 0.85, st.tok_per_s)]
    if need30 is not None:
        cal_md.append("\nTo reach 30 tok/s at the same settings you need %.1f%%."
                      % (100 * need30))
    else:
        cal_md.append("\n30 tok/s is not reachable on this device at these settings.")

    # budget_section already returns a rendered block; joining it with a newline
    # would iterate its characters (the report came out one letter per line once)
    md = build("pocketmoe report",
               [budget_section(p.describe(), st.describe()),
                "\n".join(spec_md), "\n".join(sched_md), "\n".join(cal_md),
                eval_section(rep.describe())],
               {"spec": t.spec.name, "quant": t.quant,
                "cold_quant": t.cold_quant or "off",
                "device": getattr(t.device, "name", "?"),
                "ctx": t.ctx, "kv_bits": t.kv_bits, "samples": args.samples})

    import os
    parent = os.path.dirname(os.path.abspath(args.out))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(md)

    out = {"out": args.out, "bytes": len(md), "plan": p.describe(),
           "decode": st.describe(), "eval": rep.describe()}

    def view(_):
        return "wrote %s (%d bytes)\n\n%s" % (args.out, len(md), md[:1200])

    ctx.emit(out, view)
    return 0
