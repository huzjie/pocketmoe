"""`pocketmoe train` - the three training experiments, each against its own baseline.

compare : response-level GRPO vs token-level JustRL-II, plus a no-length-scale ablation
mopd    : multi-teacher distillation, domain-weighted vs uniform
length  : how the gradient a long credit-assignment chain produces shrinks
"""
NAME = "train"
HELP = "compare GRPO vs token-level JustRL-II, or run MOPD distillation"


def add(p):
    p.add_argument("--mode", default="compare", choices=("compare", "mopd", "length"))
    p.add_argument("--length", type=int, default=10, help="chain length for compare")
    p.add_argument("--actions", type=int, default=2, help="actions per position")
    p.add_argument("--iterations", type=int, default=250)
    p.add_argument("--group", type=int, default=32, help="GRPO group size")
    p.add_argument("--teachers", type=int, default=22)
    p.add_argument("--steps", type=int, default=120)
    p.add_argument("--seed", type=int, default=0)


def run(args, ctx):
    from ..utils.table import render

    if args.mode == "compare":
        return _compare(args, ctx, render)
    if args.mode == "mopd":
        return _mopd(args, ctx, render)
    return _length(args, ctx, render)


def _compare(args, ctx, render):
    from ..train.loop import compare
    c = compare(length=args.length, n_actions=args.actions,
                iterations=args.iterations, group=args.group, seed=args.seed)
    out = {"mode": "compare", "length": c.length, "iterations": c.iterations,
           "grpo": c.grpo, "justrl": c.justrl,
           "justrl_no_length_scale": c.justrl_no_length_scale,
           "delta_success": c.delta_success}

    def view(_):
        rows = []
        for label, d in (("GRPO (one advantage per response)", c.grpo),
                         ("JustRL-II (per-token advantage)", c.justrl),
                         ("  ablation: no sqrt(L) scaling", c.justrl_no_length_scale)):
            rows.append([label, "%.3f" % d["baseline_success"], "%.3f" % d["final_success"],
                         "%.3f" % d["entropy"], "%.4f" % d["mean_grad_norm"]])
        head = ("chain length %d, %d actions, %d iterations, group %d: task success at "
                "the start and at the end\n\n"
                % (c.length, args.actions, c.iterations, args.group))
        body = render(["solver", "start", "end", "entropy", "grad norm"], rows)
        spread = c.justrl.get("extra", {}).get("advantage_spread")
        tail = ["",
                "token-level credit assignment moves the endpoint by %+.3f" % c.delta_success,
                "the sqrt(L) length scaling is worth %+.3f at this chain length"
                % (c.justrl["final_success"] - c.justrl_no_length_scale["final_success"])]
        if spread is not None:
            tail.append("per-token advantage spread %.4f - a response-level baseline has "
                        "exactly one value per rollout" % spread)
        if abs(c.delta_success) < 1e-9:
            tail.append("note: at this length and group size both methods saturate, so the "
                        "endpoint ties. The difference is in what the update is made of "
                        "(see --mode length), not in the final score.")
        return head + body + "\n" + "\n".join(tail)

    ctx.emit(out, view)
    return 0


def _mopd(args, ctx, render):
    from ..train.mopd import make_teachers, per_domain_table
    teachers = make_teachers(n=args.teachers, seed=args.seed)
    table = per_domain_table(teachers, steps=args.steps)
    out = {"mode": "mopd", "teachers": args.teachers, "steps": args.steps,
           "per_domain": table}

    def view(_):
        rows = []
        for r in table:
            weighted = r["kl_student_to_specialist"]
            uniform = r["kl_student_to_specialist_uniform_weights"]
            rows.append([r["domain"], "%.4f" % weighted, "%.4f" % uniform,
                         "%.1fx" % (uniform / max(1e-9, weighted)),
                         "%.3f" % r["student_max_prob"],
                         "%.3f" % r["average_max_prob"]])
        head = ("%d teachers over %d domains, %d distillation steps\n\n"
                % (args.teachers, len(table), args.steps))
        body = render(["domain", "KL to specialist (weighted)",
                       "KL to specialist (uniform)", "uniform/weighted",
                       "student peak", "teacher-mean peak"], rows)
        return (head + body
                + "\n\nthe student peaks where the domain says it should; the teacher "
                  "average peaks nowhere in particular. Getting the domain weights right "
                  "is worth more than the choice of KL direction.")

    ctx.emit(out, view)
    return 0


def _length(args, ctx, render):
    from ..train.loop import length_scaling
    rows = length_scaling(max_length=args.length or 16,
                          iterations=max(20, args.steps // 4), seed=args.seed)
    out = {"mode": "length", "rows": rows}

    def view(_):
        import math
        disp = []
        for r in rows:
            ratio = r["grad_norm_scaled"] / max(1e-12, r["grad_norm_raw"])
            disp.append([str(r["length"]), "%.4f" % r["grad_norm_raw"],
                         "%.4f" % r["grad_norm_scaled"], "%.3f" % ratio,
                         "%.3f" % (1.0 / math.sqrt(r["length"]))])
        return ("the same signal seen by a response-level objective shrinks as the chain "
                "gets longer; the sqrt(L) term puts it back\n\n"
                + render(["chain length", "raw grad norm", "scaled grad norm",
                          "scaled/raw", "1/sqrt(L)"], disp)
                + "\n\nscaled/raw tracking 1/sqrt(L) is the argument: without it, a long "
                  "chain produces an update too small to learn from.")

    ctx.emit(out, view)
    return 0
