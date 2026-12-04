# CLI reference

```
pocketmoe [--version] <command> [options]
```

Every command accepts: `-c/--config FILE`, `--preset NAME`, `--device`, `--quant`,
`--cold-quant`, `--ctx`, `--kv-bits`, `-j/--json`, `-v/--verbose`.

## doctor

17 checks, each re-deriving a number the docs quote. Exit code is non-zero on failure, so CI
uses it as the gate. `--fast` skips the (slower) training comparison; `--soft` always exits 0.

```
pocketmoe doctor
pocketmoe doctor --fast --soft
```

## plan

```
pocketmoe plan                       # the 3 GiB table
pocketmoe plan --table               # KV cost across context lengths
pocketmoe plan --sweep               # tok/s vs hit rate
pocketmoe plan --target 30           # solve for the hit rate needed
```

Exits non-zero when the configuration does not fit, so it composes in shell conditionals.

## bench

Four measurements, `--only {roofline,scheduler,speculative,prefetch}` to run one.

```
pocketmoe bench --tokens 32
pocketmoe bench --only prefetch
```

## calibrate

The command that answers "will it do N tok/s". Prints what the roofline *requires* next to what
the simulator can *deliver*, with the gap in percentage points.

```
pocketmoe calibrate
pocketmoe calibrate --target 30 --target 45 --formats
```

## eval

```
pocketmoe eval --samples 4 --out reports/eval.md
pocketmoe eval --family swe --limit 4 --skill 0.5
pocketmoe eval --list-fixtures                      # what is in pocketmoe/eval/fixtures
pocketmoe eval --fixtures path/to/tasks --samples 2 # your own JSON task set
```

`--fixtures` scores an external JSON task set instead of the built-in one, which is how a team
keeps its own tasks without forking the repo.

16 tasks across four families (`swe`, `terminal`, `tool`, `math`), unbiased pass@k, cost and
energy estimates.

## train

```
pocketmoe train                       # GRPO vs JustRL-II at length 10
pocketmoe train --mode mopd --teachers 22
pocketmoe train --mode length         # gradient norm vs chain length
```

## agent / think / kv / serve / report

```
pocketmoe agent --tasks 8 --dialects --escape-test
pocketmoe think --prompt "debug the pager" --curve
pocketmoe kv --feasible --turns 4 --per-turn 256
pocketmoe serve --preset phone_3gb --port 8080
pocketmoe report --out reports/pocketmoe.md
```

## Listings

```
pocketmoe quants     # 10 weight formats with effective bits and quality delta
pocketmoe devices    # 11 device profiles
pocketmoe specs      # available ArchSpecs and the gap vs the published counts
pocketmoe presets    # 8 named configurations
pocketmoe backends   # 4 declared adapters and their capabilities
```

`backends` matters more than it looks: LiteRT has no batched verification, so speculative
decoding gains nothing there regardless of draft quality. That is a capability fact, not a
tuning knob.

## Examples

```bash
pocketmoe plan --config configs/phone-3gb-mixed.yaml --json | jq .plan.pinned_experts
pocketmoe calibrate --device raspberry_pi_5 --quant q3_gud --target 5
pocketmoe bench --only speculative --ctx 4096
```
