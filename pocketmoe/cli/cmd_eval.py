"""`pocketmoe eval` - run the task fixtures and emit an auditable report.

The point is not the accuracy number; it is that every number carries the
conditions it was measured under (samples, seed, solver skill, tok/s assumption).
"""
NAME = "eval"
HELP = "run the task fixtures and print accuracy, pass@k, cost and energy"


def add(p):
    p.add_argument("--samples", type=int, default=1, help="samples per task")
    p.add_argument("--family", action="append", default=None,
                   help="restrict to a family (repeatable)")
    p.add_argument("--limit", type=int, default=None, help="cap the number of tasks")
    p.add_argument("--skill", type=float, default=0.8, help="mock solver competence")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None, help="write the markdown report here")
    p.add_argument("--fixtures", default=None,
                   help="directory of external JSON task sets (see pocketmoe/eval/fixtures)")
    p.add_argument("--list-fixtures", dest="list_fixtures", action="store_true",
                   help="print the fixture files that are available and exit")


def _energy_text(energy):
    """The eval report stores energy as a small dict; a table wants one string."""
    if isinstance(energy, dict):
        joules = energy.get("joules_per_1k")
        seconds = energy.get("seconds_per_1k")
        if joules is not None and seconds is not None:
            return "%.1f J and %.1f s per 1k tokens" % (joules, seconds)
        return ", ".join("%s=%s" % (k, v) for k, v in sorted(energy.items()))
    return str(energy)


def run(args, ctx):
    from ..eval.harness import run as eval_run, family_table
    from ..eval.report import build, eval_section
    from ..eval.tasks import solve_with_mock
    from ..utils.table import render

    if args.list_fixtures:
        from ..eval.loader import names
        directory = args.fixtures
        available = names(directory)
        print("\n".join(available) if available else "(no fixtures found)")
        return 0

    tasks = None
    if args.fixtures:
        from ..eval.loader import load_dir
        tasks = load_dir(args.fixtures, families=args.family)
        if not tasks:
            raise SystemExit("no tasks found in %s" % args.fixtures)
        if args.limit:
            tasks = tasks[: args.limit]

    solver = (lambda task: solve_with_mock(task, args.skill, args.seed))
    rep = eval_run("mock@%.2f" % args.skill, solver, families=args.family,
                   limit=args.limit, samples=args.samples, seed=args.seed, tasks=tasks)
    d = rep.describe()
    out = {"report": d, "targets": ctx.targets().as_dict()}

    def view(_):
        lines = ["solver %s | %d tasks | %d sample(s) | seed %d"
                 % (args.skill, d["tasks"], args.samples, args.seed), ""]
        lines.append(render(["family", "accuracy"], family_table(rep)))
        lines.append("")
        summary = [
            ["accuracy", "%.4f" % d["accuracy"]],
            ["tokens", str(d["tokens"])],
            ["assumed tok/s", "%.1f" % d["tok_per_s"]],
            ["cost (USD)", "$%.6f" % d["cost_usd"]],
            ["energy", _energy_text(d["energy"])],
        ]
        for k, v in sorted(d.get("pass_at", {}).items()):
            summary.append([k, "%.4f" % v])
        lines.append(render(["metric", "value"], summary))
        return "\n".join(lines)

    ctx.emit(out, view)

    if args.out:
        t = ctx.targets()
        from ..core.memory import plan
        from ..core.roofline import decode_step
        p = plan(t.spec, t.quant, t.device, ctx=t.ctx, kv_bits=t.kv_bits)
        st = decode_step(t.spec, t.quant, t.device, 0.85, ctx=t.ctx, kv_bits=t.kv_bits,
                         cold_quant=t.cold_quant)
        from ..eval.report import budget_section
        md = build("pocketmoe evaluation report",
                   [budget_section(p.describe(), st.describe()), eval_section(d)],
                   {"solver": "mock", "skill": args.skill, "samples": args.samples,
                    "tasks": d["tasks"], "device": getattr(t.device, "name", "?")})
        import os
        parent = os.path.dirname(os.path.abspath(args.out))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(md)
        if not ctx.as_json:
            print("\nreport written to %s" % args.out)
    return 0
