# Troubleshooting

## `doctor` fails on "prefetch policy"

The check requires the native centroid predictor to beat frequency counting by >5 pp of recall.
If it fails, the routing mock or the feature builder changed: `moe.experts.ROUTER_NOISE` above
~0.3 makes prediction impossible (that is a property of the noise, not the predictor), and
`moe.features.token_features` must keep the topic id in the feature vector or the persistence
term has nothing to condition on.

## `doctor` fails on "speculative decode"

Two independent claims: greedy output must be token-identical, and sampling acceptance must
exceed 0.3. Identical-but-zero-acceptance means the draft is not trained on the target's stream;
speedup below 1.0 means verification went serial. Check that `SpeculativeDecoder` increments
`target_calls` **outside** the per-position loop.

## Throughput depends on how many tokens you simulate

That was a real bug: `tok_per_s = 1/total` with `total` summed over all tokens. The per-token
figure is `(sum(compute) + sum(exposed)) / tokens`. If you see throughput fall by exactly the
run length, this is why.

## `pocketmoe agent` reports 5/5 escapes blocked but nothing works

The sandbox call is probably raising `TypeError` rather than `SandboxError`. `Sandbox.resolve()`
takes `(path, must_exist=False)`; use `check_read` / `check_write`, which are the policy entry
points. The CLI asserts the exception type for this reason.

## The markdown report is one character per line

`"\n".join(some_string)` iterates the string. `budget_section()` already returns a rendered
block; pass it to `build()` directly instead of joining it.

## Streaming clients hang

SSE has no `Content-Length`. Send `Connection: close` and set `self.close_connection = True`
after the final frame, or a client reading to EOF waits forever.

## `unknown device` / `unknown quant` from a config

`pocketmoe devices` and `pocketmoe quants` list the exact identifiers. Configs are validated on
load and raise `ConfigError` with the offending key rather than falling back to a default.

## Hit rate is much higher/lower than the docs

That is the traffic model talking. `bias_decay` controls it, `calibrate` prints the measured
value, and `Router.observed_skew()` fits a Zipf exponent to whatever traffic you actually have.
Compare that fitted exponent to the 1.3 the docs assume before drawing conclusions from a
different workload.

## Numbers differ between machines

They should not, with the same config and seed: there is no `random`, no `time`, no
`os.urandom` on any modelling path. If they do differ, something is reading a dict iteration
order that is not insertion-ordered, or a float is being formatted with a different precision.
