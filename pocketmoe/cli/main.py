"""Argument parsing and dispatch. One subparser per task, no magic."""
import argparse
import sys

from .. import __version__
from .context import Context
from . import cmd_doctor
from . import cmd_plan
from . import cmd_bench
from . import cmd_serve
from . import cmd_eval
from . import cmd_calibrate
from . import cmd_train
from . import cmd_agent
from . import cmd_think
from . import cmd_kv
from . import cmd_report

COMMANDS = (
    cmd_doctor,
    cmd_plan,
    cmd_bench,
    cmd_serve,
    cmd_eval,
    cmd_calibrate,
    cmd_train,
    cmd_agent,
    cmd_think,
    cmd_kv,
    cmd_report,
)


def _common(p):
    """Options every subcommand accepts, so they can be typed after the verb."""
    p.add_argument("-c", "--config", default=None, help="path to a YAML config")
    p.add_argument("--preset", default=None, help="named preset from pocketmoe.core.presets")
    p.add_argument("--device", default=None, help="device profile (see `pocketmoe devices`)")
    p.add_argument("--quant", default=None, help="weight format (see `pocketmoe quants`)")
    p.add_argument("--cold-quant", dest="cold_quant", default=None,
                   help="format for experts streamed from flash")
    p.add_argument("--ctx", type=int, default=None, help="context length in tokens")
    p.add_argument("--kv-bits", dest="kv_bits", type=int, default=None,
                   help="KV cache bits per element")
    p.add_argument("-j", "--json", action="store_true", help="machine-readable output")
    p.add_argument("-v", "--verbose", action="store_true", help="extra progress on stderr")


def build_parser():
    parser = argparse.ArgumentParser(
        prog="pocketmoe",
        description="On-device MoE feasibility planner, runtime and training lab. "
                    "No GPU, no weights, no network - every number is reproducible.",
    )
    parser.add_argument("--version", action="version", version="pocketmoe " + __version__)
    sub = parser.add_subparsers(dest="cmd", metavar="<command>")

    for mod in COMMANDS:
        p = sub.add_parser(mod.NAME, help=mod.HELP, description=mod.HELP)
        _common(p)
        mod.add(p)

    # two lookups that are just listings, kept out of the module list
    sub.add_parser("quants", help="list weight formats").set_defaults(cmd="quants")
    sub.add_parser("devices", help="list device profiles").set_defaults(cmd="devices")
    sub.add_parser("specs", help="list model specs").set_defaults(cmd="specs")
    sub.add_parser("presets", help="list config presets").set_defaults(cmd="presets")
    sub.add_parser("backends", help="list backend adapters and their capabilities"
                   ).set_defaults(cmd="backends")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.cmd:
        parser.print_help()
        return 0

    listing = _listing(args.cmd)
    if listing is not None:
        return listing(args)

    for mod in COMMANDS:
        if mod.NAME == args.cmd:
            ctx = Context(args)
            return mod.run(args, ctx) or 0
    parser.print_help()
    return 2


# ---- pure listings -----------------------------------------------------
def _params(n):
    """Parameter counts span four orders of magnitude here; pick a unit that says so."""
    if n >= 1e9:
        return "%.2fB" % (n / 1e9)
    if n >= 1e6:
        return "%.1fM" % (n / 1e6)
    return "%.0fK" % (n / 1e3)


def _listing(name):
    from ..utils.table import render

    def quants(args):
        from ..core.quant import listing
        rows = [[q["name"], "%.3f" % q["effective_bits"], "%.4f" % q["bytes_per_param"],
                 "%+.3f" % q["quality_delta"], ", ".join(q.get("runtimes", [])),
                 q.get("note", "")]
                for q in listing()]
        print(render(["format", "eff.bits", "bytes/param", "quality", "runtimes", "note"],
                     rows))
        return 0

    def devices(args):
        from ..core.devices import listing
        rows = [[d["name"], "%.1f GiB" % d["rss_budget_gib"], d["kind"],
                 "%.1f GB/s" % d["flash_gbps"],
                 "%.0f GFLOP/s" % d["effective_gflops"],
                 "%.0f GB/s" % d["dram_gbps"], "%.0f TOPS" % d["npu_tops"]]
                for d in listing()]
        print(render(["device", "rss", "kind", "flash", "compute", "dram", "npu"], rows))
        return 0

    def specs(args):
        from ..core.spec import SPECS, gap_vs_official
        rows = []
        for name, spec in sorted(SPECS.items()):
            g = gap_vs_official(spec)
            # the gap is only meaningful for the spec the card numbers describe
            gap = ("%+.1f%%" % (100 * g["total_gap"])
                   if name == "minicpm5-15b-a2.5b" else "n/a")
            rows.append([name, _params(spec.reconstructed_total()),
                         _params(spec.active_params_per_token()),
                         "%d" % spec.n_layers,
                         "%d+%d" % (spec.n_experts, spec.n_shared_experts),
                         "%d" % spec.max_ctx, gap])
        print(render(["spec", "total", "active", "layers", "experts", "ctx", "vs 15B"], rows))
        return 0

    def presets_cmd(args):
        from ..core.presets import all_presets
        rows = []
        for name, cfg in sorted(all_presets().items()):
            d = cfg.describe()
            rows.append([name, d["quant"], d["device"], str(d["ctx"]),
                         "%.2f" % d["hit_rate"], cfg.get("cold_quant") or "off"])
        print(render(["preset", "quant", "device", "ctx", "hit_rate", "cold"], rows))
        return 0

    def backends_cmd(args):
        from ..runtime.backends import listing as backend_listing
        rows = [[r["name"], "yes" if r["batched_verify"] else "no",
                 str(r["max_batch"]), ", ".join(r["formats"]), r["notes"][:64]]
                for r in backend_listing()]
        print(render(["backend", "batched verify", "max batch", "formats", "note"], rows))
        print("\nnone of these is imported; the mock is the shipped backend")
        return 0

    return {"quants": quants, "devices": devices, "specs": specs,
            "presets": presets_cmd, "backends": backends_cmd}.get(name)


if __name__ == "__main__":
    sys.exit(main())
