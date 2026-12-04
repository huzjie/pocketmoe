# Contributing

## The bar

`python -m pocketmoe doctor` and `python -m unittest discover -s tests` must pass before a PR.
Both run in CI on three operating systems and three Python versions, so a platform-specific
regression will be caught without you installing anything exotic.

## What makes a good change here

The project's value is that its numbers are checkable. A change is welcome when it either

* makes an existing number more defensible (better model, fewer assumptions, an added
  measurement), or
* adds a number that was previously hand-waved, with the command that reproduces it.

A change that moves a headline number without a command to reproduce it will be asked for one.

## Adding a claim

Three things, in one PR:

1. the code, in the smallest package that can own it
2. a `doctor` check or a test that fails when the claim is false
3. a line in the relevant `docs/` page with the config that produced the number

If the claim contradicts something already published in these docs, add an ADR rather than
quietly editing the old text. `docs/adr/0003` is an example: the two tables disagreed, and the
resolution is recorded.

## Style

* Standard library only at runtime. `numpy` in a new dependency means the answer to "does it
  fit on this device" now requires installing something.
* Python 3.8 compatible: no walrus in comprehensions, no `match`, no `X | Y` type unions.
* No `random`, no `time`, no `os.urandom` on a modelling path. If a result is not reproducible
  from `(config, seed)`, it is not a result.
* Dataclasses with `describe()` for anything that crosses a boundary.
* Typed errors from `core.errors`; no bare `except Exception` outside the CLI boundary.

## Reporting a wrong number

Open an issue with the command, the config, the output you got and the output you expected.
Wrong numbers are the most useful bug report this project can receive.
