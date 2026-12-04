"""`pocketmoe agent` - drive the tool loop, check the sandbox, translate dialects."""
NAME = "agent"
HELP = "run the agent loop on mock tasks, verify the sandbox, translate tool dialects"


def add(p):
    p.add_argument("--tasks", type=int, default=8)
    p.add_argument("--skill", type=float, default=0.8)
    p.add_argument("--max-turns", dest="max_turns", type=int, default=12)
    p.add_argument("--dialects", action="store_true", help="print the compatibility matrix")
    p.add_argument("--escape-test", dest="escape", action="store_true",
                   help="attempt sandbox escapes and report what was blocked")


def _mock_tasks(n):
    """Deterministic task prompts that the mock model can actually solve."""
    tasks = []
    for i in range(n):
        tasks.append({
            "id": "task-%02d" % i,
            "prompt": "read the file notes/%d.txt and report how many lines it has" % i,
            "expected": "lines=%d" % (3 + i % 5),
        })
    return tasks


def run(args, ctx):
    import tempfile
    from ..agent.guard import Sandbox
    from ..agent.tools import ToolRegistry
    from ..agent.mock_model import MockAgentModel
    from ..agent.loop import AgentLoop, run_batch
    from ..agent.harness import compatibility_matrix
    from ..utils.table import render

    root = tempfile.mkdtemp(prefix="pmoe-agent-")
    sb = Sandbox(root, allow_shell=False)
    reg = ToolRegistry(sandbox=sb)
    model = MockAgentModel(skill=args.skill, seed=0)

    # seed the workspace the tasks refer to
    import os
    os.makedirs(os.path.join(root, "notes"), exist_ok=True)
    for i in range(max(1, args.tasks)):
        with open(os.path.join(root, "notes", "%d.txt" % i), "w", encoding="utf-8") as fh:
            fh.write("\n".join("line %d" % k for k in range(3 + i % 5)) + "\n")

    tasks = _mock_tasks(args.tasks)
    loops = [AgentLoop(model, reg, max_turns=args.max_turns) for _ in tasks]
    traces = [loop.run(t) for loop, t in zip(loops, tasks)]

    out = {"root": root, "traces": [t.describe() if hasattr(t, "describe") else t.__dict__
                                    for t in traces]}

    if args.dialects:
        out["compatibility"] = compatibility_matrix()
    if args.escape:
        attempts = ["../../../etc/passwd", "/etc/passwd", ".env", "id_rsa",
                    "notes/../../outside.txt"]
        blocked = []
        for a in attempts:
            try:
                sb.check_read(a)
                blocked.append({"path": a, "blocked": False, "reason": "allowed"})
            except Exception as exc:                          # noqa: BLE001
                blocked.append({"path": a,
                                "blocked": type(exc).__name__ in ("SandboxError",
                                                                  "PermissionError"),
                                "reason": "%s: %s" % (type(exc).__name__, exc)})
        out["escape_test"] = blocked

    def view(_):
        ok = [t for t in traces if t.success]
        tokens = sum(t.tokens for t in traces)
        turns = sum(len(t.turns) for t in traces)
        lines = ["%d/%d tasks solved, %d turns, %d tokens, %d denied tool calls"
                 % (len(ok), len(traces), turns, tokens,
                    sum(t.denied for t in traces)), ""]
        lines.append(render(["task", "ok", "turns", "tokens", "stop"],
                            [[t.task_id, "yes" if t.success else "no",
                              str(len(t.turns)), str(t.tokens), t.stop_reason]
                             for t in traces]))
        if args.dialects:
            lines.append("")
            lines.append(render(["dialect", "parsed calls", "round-trip"],
                                [[r["dialect"], str(r.get("parsed", 0)),
                                  "ok" if r["ok"] else "FAIL"]
                                 for r in out["compatibility"]]))
        if args.escape:
            lines.append("")
            n = sum(1 for r in out["escape_test"] if r["blocked"])
            lines.append("%d/%d escape attempts blocked" % (n, len(out["escape_test"])))
            lines.append(render(["path", "blocked", "reason"],
                                [[r["path"], "yes" if r["blocked"] else "NO",
                                  r.get("reason", "")[:48]] for r in out["escape_test"]]))
        return "\n".join(lines)

    ctx.emit(out, view)
    return 0
