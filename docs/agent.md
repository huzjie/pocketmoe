# Agent: tool loop, sandbox, and five dialects

## Loop

```
model -> action -> validate -> execute (sandboxed) -> append observation -> compact if needed
```

`AgentLoop` enforces four budgets: `max_turns`, `max_tool_calls`, `token_budget`, and an
optional `compact_after` threshold that replaces old observations with a summary instead of
growing the transcript without bound. When a budget is exhausted the loop stops with a
`stop_reason` and returns whatever it has — it never raises on budget exhaustion, because a
truncated trace is data and an exception is not.

## Sandbox

`agent.guard.Sandbox` resolves every path with `os.path.realpath` **before** checking it,
which is what makes symlink escapes visible:

```
sb.check_read("../../etc/passwd")   -> SandboxError: path escapes sandbox root
sb.check_read(".env")               -> SandboxError: path is on the deny list
sb.check_read("notes/../../x.txt")  -> SandboxError: path escapes sandbox root
```

Deny list: `.env`, `id_rsa`, `id_ed25519`. Size caps: 2 MiB read, 1 MiB write. Shell is off
by default and, when on, is checked against the same root.

**A regression worth recording.** An earlier version of the CLI test called
`sb.resolve(path, write=False)`. `resolve` has no `write` parameter, so every attempt raised
`TypeError` and the harness reported "5/5 escapes blocked" for the wrong reason — a passing
test that tested nothing. The check now asserts the exception type is `SandboxError`, which is
the difference between "the sandbox refused" and "my code crashed".

## Tool-call parsing

Five dialects are supported, because five ecosystems each invented a slightly different
container:

| dialect | shape |
|---|---|
| `codex` | `<tool name="fs_read" path="a.txt"/>` |
| `claude-code` | `<function_calls><invoke name="fs_read">...` |
| `opencode` | fenced ```json blocks with `{"name": ..., "arguments": ...}` |
| `deepseek` | bare JSON objects with `{"id":..., "name":...}` |
| `generic` | fenced blocks, OpenAI-style payloads |

The parser uses **balanced-brace scanning** and then `json.loads` on each candidate object.
It used to use a permissive regex, which silently swallowed half a reply for two dialects and
parsed zero calls for another. `compatibility_matrix()` now round-trips all five and is one of
the 17 checks in `doctor`.

The rule: a parser that is "permissive" is a parser that fails silently. Balance the delimiters,
then validate.

## Tools

`fs_list`, `fs_read`, `fs_write`, `fs_append`, `fs_grep`, `fs_wc`, `shell`. Each returns a
`ToolResult(call_id, ok, content, error, meta)`; a denied call is `ok=False` with an error
string, not an exception, so the loop can recover by trying a different approach. That recovery
path is what the mock model exercises on every run — the traces show 4-5 denied calls before
success, which is the point.
