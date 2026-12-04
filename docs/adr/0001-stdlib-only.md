# 0001 — Standard library only

**Status:** accepted

## Context

The package has to be installable and runnable on a machine where the interesting question is
"can this device run the model". Requiring numpy to answer that is absurd: the answer is
arithmetic over a few million numbers, not a matrix multiply.

## Decision

No dependencies at runtime. `pyproject.toml` declares `dependencies = []`. YAML is parsed by a
150-line subset parser (`core.miniyaml`), tables by a 60-line renderer (`utils.table`), and the
HTTP server is `http.server.ThreadingHTTPServer`.

## Consequences

* `pip install pocketmoe` cannot break because of a transitive dependency.
* The YAML parser supports mappings, lists, scalars, comments and `null` — not anchors,
  multi-line strings or flow style. Configs in `configs/` stay inside that subset, and the
  parser raises `ConfigError` with a line number rather than guessing.
* The table renderer decides alignment per column, not per cell, after "3.00 GiB" in a numeric
  column produced a ragged table.
* Anything genuinely numeric-heavy (a real kernel) belongs downstream, in a backend, not here.

## Alternatives

`pyyaml` + `tabulate` (two dependencies for two files of code), and `fastapi` + `uvicorn` for
the server (a large tree for five routes). Rejected on the "a planner should be trivially
installable" criterion.
