# Tool-call dialects

Five ecosystems, five containers. All of them carry the same payload: a tool name and a JSON
object of arguments.

## Shapes

**codex**

```xml
<tool name="fs_read" path="src/app.py"/>
```

**claude-code**

```xml
<function_calls>
  <invoke name="fs_read">
    <parameter name="path">src/app.py</parameter>
  </invoke>
</function_calls>
```

**opencode**

````text
```json
{"name": "fs_read", "arguments": {"path": "src/app.py"}}
```
````

**deepseek**

```text
{"id": "call_0", "name": "fs_read", "arguments": {"path": "src/app.py"}}
```

**generic** — fenced block with an OpenAI-style `{"name": ..., "arguments": ...}` object.

## The parsing rule

1. Find candidate objects by **balanced-brace scanning** (`{` increments, `}` decrements,
   respecting string literals).
2. `json.loads` each candidate.
3. Require both `name` and an arguments mapping; drop candidates that fail.

## Why not a regex

A permissive regex was the first implementation and it failed in the worst possible way: it
matched *part* of a payload for two dialects (parsing a truncated argument object) and matched
nothing for another, so `compatibility_matrix()` reported 2/5 while the code "looked" right.
A regex cannot count braces, and every one of these formats nests braces.

## Test that must keep passing

`pocketmoe agent --dialects` round-trips all five. It is check #11 in `pocketmoe doctor`, so a
regression fails the build rather than showing up as a mysterious zero-tool-call trace.
