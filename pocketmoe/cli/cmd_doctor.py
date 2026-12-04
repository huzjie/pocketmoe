"""`pocketmoe doctor` - self-check every layer and say PASS or FAIL.

This is the command to run first on a new machine, and the one CI runs. It is
deliberately not a smoke test: each check re-derives a number that the docs quote,
so a regression in the accounting fails here before it reaches a report.
"""
import sys

NAME = "doctor"
HELP = "verify the install: accounting, scheduling, decode, agent, server, configs"


def add(p):
    p.add_argument("--soft", action="store_true", help="always exit 0")
    p.add_argument("--fast", action="store_true", help="skip the slower training check")


def _ok(cond, note):
    return ("PASS" if cond else "FAIL"), note


def _check(name, fn):
    try:
        status, note = fn()
    except Exception as exc:                                  # noqa: BLE001
        return [name, "FAIL", "%s: %s" % (type(exc).__name__, exc)]
    return [name, status, note]


# ---- individual checks -------------------------------------------------
def _python():
    v = sys.version_info
    return _ok(v >= (3, 8), "python %d.%d.%d" % (v[0], v[1], v[2]))


def _spec_total():
    from ..core.spec import MINICPM5_15B_A25B, gap_vs_official
    g = gap_vs_official(MINICPM5_15B_A25B)
    return _ok(abs(g["total_gap"]) < 0.03,
               "total %s (card 15B, %+.2f%%), active %s (%+.2f%%)"
               % (g["human_total"], 100 * g["total_gap"],
                  g["human_active"], 100 * g["active_gap"]))


def _quant_bits():
    from ..core.quant import get
    q = get("q4_k_m")
    return _ok(4.4 < q.effective_bits < 5.2,
               "q4_k_m effective %.2f bits/weight (group %d)" % (q.effective_bits, q.group_size))


def _roofline():
    from ..core.roofline import decode_step
    from ..core.spec import MINICPM5_15B_A25B
    from ..core.devices import get
    st = decode_step(MINICPM5_15B_A25B, "q4_k_m", get("iphone18promax"),
                     hit_rate=1.0, ctx=512, kv_bits=8)
    return _ok(40.0 < st.tok_per_s < 70.0,
               "unconstrained decode %.2f tok/s (%s bound)" % (st.tok_per_s, st.bound))


def _budget():
    from ..core.memory import plan
    from ..core.spec import MINICPM5_15B_A25B
    from ..core.devices import get
    from ..utils.human import fmt_bytes
    p = plan(MINICPM5_15B_A25B, "q4_k_m", get("iphone18promax"), ctx=8192, kv_bits=8)
    return _ok(p.fits and p.pinned_experts > 0,
               "3 GiB/q4/ctx8192 fits=%s, %d pinned experts, hot pool %s"
               % (p.fits, p.pinned_experts, fmt_bytes(p.hot_bytes)))


def _hit_rate_curve():
    from ..core.memory import hit_rate_from_residency, implied_skew
    a = hit_rate_from_residency(0.10, 160, 1.5)
    b = hit_rate_from_residency(0.40, 160, 1.5)
    skew = implied_skew(0.2204, 160, 0.86)
    return _ok(b > a > 0 and 0.3 < skew < 4.0,
               "residency 10%%->%.3f, 40%%->%.3f, implied skew %.2f" % (a, b, skew))


def _scheduler():
    from ..moe.scheduler import simulate
    from ..core.spec import MINICPM5_15B_A25B
    from ..core.devices import get
    r = simulate(MINICPM5_15B_A25B, "q4_k_m", get("iphone18promax"),
                 capacity_slots=400, policy="pinned", tokens=6, ctx=2048)
    return _ok(r.tok_per_s > 0 and r.cache["hits"] + r.cache["misses"] > 0,
               "6 tokens, %d hit / %d miss, %.2f tok/s, %s bound"
               % (r.cache["hits"], r.cache["misses"], r.tok_per_s, r.bound))


def _prefetch():
    from ..moe.prefetch import compare
    from ..core.spec import MINICPM5_15B_A25B
    res = compare(MINICPM5_15B_A25B, seed=1, tokens=32)
    gain = res.get("native_vs_frequency_pp", 0.0)
    return _ok(gain > 5.0,
               "prefetch recall native %.3f vs frequency %.3f (%+.1f pp)"
               % (res["native"]["mean_recall"], res["frequency"]["mean_recall"], gain))


def _decode_equivalence():
    """Two separate claims: exactness under greedy, and real speedup under sampling."""
    from ..spec.mock import MarkovTarget, NGramDraft
    from ..spec.decode import SpeculativeDecoder, plain_greedy
    target = MarkovTarget(vocab=64, order=2, seed=1)
    draft = NGramDraft(target, skill=0.85)
    prompt = [5, 9, 17]
    ref, _ = plain_greedy(target, prompt, 24)
    exact = SpeculativeDecoder(target, draft, k=3, mode="greedy").generate(prompt, 24, seed=0)
    fast = SpeculativeDecoder(target, draft, k=3).generate(prompt, 24, seed=0)
    ok = ref == exact.tokens and fast.acceptance_rate > 0.3
    return _ok(ok, "greedy token-identical over %d tokens; sampling acceptance %.3f "
                   "at %.2fx (%d target calls vs %d)" 
               % (len(ref), fast.acceptance_rate, fast.measured_speedup,
                  fast.target_calls, len(ref)))


def _sandbox():
    from ..agent.guard import Sandbox
    import tempfile
    root = tempfile.mkdtemp(prefix="pmoe-doctor-")
    sb = Sandbox(root)
    blocked = 0
    for bad in ("../etc/passwd", "/etc/passwd", ".env"):
        try:
            sb.check_read(bad)
        except Exception as exc:                              # noqa: BLE001
            # count it only if the refusal is a sandbox decision, not a crash
            if type(exc).__name__ in ("SandboxError", "PermissionError"):
                blocked += 1
    return _ok(blocked == 3, "%d/3 escape attempts refused under %s" % (blocked, root))


def _dialects():
    from ..agent.harness import compatibility_matrix
    m = compatibility_matrix()
    ok = sum(1 for row in m if row.get("ok"))
    return _ok(ok == len(m), "%d/%d tool-call dialects round-trip" % (ok, len(m)))


def _pass_at_k():
    from ..eval.metrics import pass_at_k
    a = pass_at_k(4, 4, 1)
    b = pass_at_k(4, 0, 4)
    return _ok(a == 1.0 and b == 0.0, "pass@1(n=c)=%.1f, pass@4(c=0)=%.1f" % (a, b))


def _train(args):
    if getattr(args, "fast", False):
        return "SKIP", "skipped (--fast)"
    from ..train.loop import compare
    c = compare(length=6, n_actions=2, iterations=40, group=16, eval_tasks=12)
    return _ok(c.justrl["final_success"] >= c.grpo["final_success"],
               "GRPO %.3f -> JustRL-II %.3f (delta %+.3f)"
               % (c.grpo["final_success"], c.justrl["final_success"], c.delta_success))


def _server():
    from ..runtime.server import serve_background
    import json
    import urllib.request
    srv, port = serve_background(port=0)
    try:
        with urllib.request.urlopen("http://127.0.0.1:%d/health" % port, timeout=10) as r:
            body = json.loads(r.read().decode())
        return _ok(body.get("status") == "ok",
                   "GET /health 200, model %s on port %d" % (body.get("model"), port))
    finally:
        srv.shutdown()
        srv.server_close()


def _configs():
    from ..core import config as config_mod
    import glob
    import os
    paths = sorted(glob.glob(os.path.join("configs", "*.yaml")))
    if not paths:
        return "SKIP", "no configs/ directory in the working tree"
    bad = []
    for p in paths:
        try:
            config_mod.load(p)
        except Exception as exc:                              # noqa: BLE001
            bad.append("%s: %s" % (os.path.basename(p), exc))
    return _ok(not bad, "%d/%d configs load" % (len(paths) - len(bad), len(paths)))


def _backends():
    from ..runtime.backends import compatibility, listing
    rows = listing()
    gptq_server = [r for r in compatibility("gptq4", "server") if r["ok"]]
    q4_phone = [r for r in compatibility("q4_k_m", "phone") if r["ok"]]
    return _ok(len(rows) == 4 and len(gptq_server) >= 2 and len(q4_phone) >= 2,
               "%d declared adapters; gptq4/server ok on %d, q4_k_m/phone ok on %d"
               % (len(rows), len(gptq_server), len(q4_phone)))


def _fixtures():
    from ..eval.loader import load_dir
    tasks = load_dir()
    families = sorted({t.family for t in tasks})
    return _ok(len(tasks) >= 10 and len(families) >= 3,
               "%d external tasks over %d families" % (len(tasks), len(families)))


CHECKS = (
    ("python", _python),
    ("spec reconstruction", _spec_total),
    ("quant bits", _quant_bits),
    ("roofline top speed", _roofline),
    ("memory budget", _budget),
    ("hit-rate model", _hit_rate_curve),
    ("expert scheduler", _scheduler),
    ("prefetch policy", _prefetch),
    ("speculative decode", _decode_equivalence),
    ("agent sandbox", _sandbox),
    ("tool-call dialects", _dialects),
    ("eval metrics", _pass_at_k),
    ("training compare", _train),
    ("http server", _server),
    ("config files", _configs),
    ("backend adapters", _backends),
    ("external fixtures", _fixtures),
)


def run(args, ctx):
    from ..utils.table import render
    rows = []
    for name, fn in CHECKS:
        if fn is _train:
            rows.append(_check(name, lambda: _train(args)))
        else:
            rows.append(_check(name, fn))
    failed = [r for r in rows if r[1] == "FAIL"]

    def view(_):
        head = "pocketmoe doctor - %d checks, %d failed" % (len(rows), len(failed))
        return head + "\n\n" + render(["check", "status", "detail"], rows) + "\n"

    ctx.emit([{"check": r[0], "status": r[1], "detail": r[2]} for r in rows], view)
    if ctx.as_json:
        import json
        print(json.dumps({"checks": [{"check": r[0], "status": r[1], "detail": r[2]}
                                     for r in rows],
                          "failed": len(failed)}, indent=2))
    if failed and not args.soft:
        return 1
    return 0
