"""`pocketmoe think` - decide how much thinking this request deserves."""
NAME = "think"
HELP = "plan a think/answer budget for a prompt, or measure verify-and-refine"


def add(p):
    p.add_argument("--prompt", default=None, help="classify this prompt")
    p.add_argument("--mode", default="hybrid",
                   choices=("always", "never", "hybrid", "adaptive"))
    p.add_argument("--budget", type=int, default=2048, help="total token budget")
    p.add_argument("--curve", action="store_true", help="verify-and-refine accuracy curve")
    p.add_argument("--rounds", type=int, default=4)


SAMPLES = (
    "what is 2+2",
    "rename the variable tmp to scratch in every file under src/",
    "explain the difference between a rope and a spring positional encoding, "
    "then prove where the memory saving comes from",
    "summarise this paragraph in one line",
    "debug why the paging eviction counter overflows after 2^31 blocks",
)


def run(args, ctx):
    from ..think.controller import ThinkController, difficulty
    from ..think.budget import BudgetTracker
    from ..utils.table import render

    ctl = ThinkController(mode=args.mode, think_budget=args.budget)
    prompts = [args.prompt] if args.prompt else list(SAMPLES)
    rows = []
    for text in prompts:
        plan = ctl.plan(text)
        rows.append({"prompt": text[:56],
                     "difficulty": round(difficulty(text), 3),
                     "think": plan.think_tokens,
                     "answer": plan.answer_tokens,
                     "reason": plan.reason})
    out = {"mode": args.mode, "budget": args.budget, "plans": rows}

    tracker = BudgetTracker(args.budget)
    out["tracker"] = tracker.describe() if hasattr(tracker, "describe") else vars(tracker)

    if args.curve:
        from ..think.verify_refine import accuracy_curve
        out["curve"] = accuracy_curve(total_rounds=args.rounds, problems=40)

    def view(_):
        lines = [render(["prompt", "difficulty", "think", "answer", "reason"],
                        [[r["prompt"], "%.2f" % r["difficulty"], str(r["think"]),
                          str(r["answer"]), r["reason"]] for r in rows])]
        if args.curve:
            lines.append("")
            lines.append("verify-and-refine, %d problems" % 40)
            disp = []
            for r in out["curve"]:
                gain = r["marginal_acc_per_1k_tokens"]
                disp.append(["%d" % r["rounds"], "%.3f" % r["accuracy"],
                             "%.0f" % r["tokens_per_problem"],
                             "-" if gain is None else "%.3f" % gain])
            lines.append(render(["rounds", "accuracy", "tokens/problem",
                                 "marginal acc / 1k tok"], disp))
            lines.append("each extra round costs tokens; the marginal column is "
                         "accuracy gained per 1k tokens spent, and it is not monotone")
        return "\n".join(lines)

    ctx.emit(out, view)
    return 0
