"""Markdown report generation.

The report is the artefact people actually read, so it is generated from measured
data with the provenance attached (device, quant, ctx, seeds) and a "what would
change this number" line under every table. A number without its conditions is
an anecdote.
"""
from datetime import datetime


def _table(headers, rows):
    out = ["| " + " | ".join(headers) + " |",
           "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        out.append("| " + " | ".join(str(c) for c in row) + " |")
    return "\n".join(out)


def budget_section(plan_desc, step_desc):
    rows = [
        ["RSS budget", plan_desc["rss_budget"]],
        ["fixed weights", plan_desc["fixed"]],
        ["KV cache", plan_desc["kv"]],
        ["scratch + runtime", "%s + %s" % (plan_desc["scratch"], plan_desc["runtime"])],
        ["headroom", plan_desc["headroom"]],
        ["expert hot pool", plan_desc["hot_pool"]],
        ["pinned experts", "%d / %d (%.1f%%)" % (plan_desc["pinned_experts"],
                                                 plan_desc["total_experts"],
                                                 plan_desc["residency_pct"])],
    ]
    body = "## Memory budget\n\n" + _table(["item", "bytes"], rows)
    body += "\n\nDecode step: compute %.2f ms, IO %.2f ms, exposed %.2f ms, **%.2f tok/s** (%s bound).\n" % (
        step_desc["compute_ms"], step_desc["io_ms"], step_desc["exposed_io_ms"],
        step_desc["tok_per_s"], step_desc["bound"])
    body += "\nWhat would change it: fewer bits per weight raises residency, more flash bandwidth lowers exposed IO, shorter ctx frees KV.\n"
    return body


def eval_section(report_desc):
    rows = [[k, v] for k, v in report_desc["per_family"].items()]
    body = "## Evaluation\n\n" + _table(["family", "accuracy"], rows)
    body += "\n\nOverall accuracy %.3f over %d tasks, %.1f tok/s, $%.6f.\n" % (
        report_desc["accuracy"], report_desc["tasks"], report_desc["tok_per_s"],
        report_desc["cost_usd"])
    return body


def build(title, sections, meta=None):
    head = ["# " + title, ""]
    if meta:
        head.append("_generated %s_" % datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC"))
        head.append("")
        head.append(_table(["field", "value"], sorted(meta.items())))
        head.append("")
    return "\n".join(head) + "\n" + "\n\n".join(sections) + "\n"
