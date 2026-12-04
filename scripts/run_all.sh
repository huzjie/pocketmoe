#!/usr/bin/env sh
# Everything CI does, in one command. Fails on the first error.
set -eu

PY=${PY:-python}

echo "== doctor"
$PY -m pocketmoe doctor

echo "== configs"
for cfg in configs/*.yaml; do
    $PY -m pocketmoe plan --config "$cfg" --json > /dev/null
    echo "ok  $cfg"
done

echo "== examples"
for ex in examples/0*.py; do
    $PY "$ex" > /dev/null
    echo "ok  $ex"
done

echo "== reports"
$PY -m pocketmoe report --out reports/pocketmoe.md
$PY -m pocketmoe eval --samples 4 --out reports/eval.md

echo "all good"
