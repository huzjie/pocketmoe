"""Harness dialect adapters.

The model card advertises compatibility with Codex, Claude Code, DeepSeek Harness,
Opencode and WorkBuddy. "Compatible" in practice means: the harness sends its own
tool schema, the model emits tool calls in its own framing, and something has to
translate both ways. That something is this module.

Each adapter declares:

* ``dialect``         - name
* ``tool_style``      - how tool specs are presented (json / xml / markdown)
* ``parse``           - text -> [ToolCall]
* ``render_result``   - ToolResult -> text in that framing
* ``system_addendum`` - the one paragraph that has to be appended to the runtime
                        prompt so the model knows which framing to use

The wire formats move; the normalisation layer does not. Round-trip tests
(``tests/test_harness.py``) pin them.
"""
import json

import re

from .protocol import ToolCall, format_tool_result, parse_tool_calls


class HarnessAdapter(object):
    dialect = "generic"
    tool_style = "json"
    system_addendum = "Emit tool calls as JSON objects with name and arguments."

    def parse(self, text):
        return parse_tool_calls(text)

    def render_result(self, result):
        return format_tool_result(result, "json")

    def render_request(self, specs):
        return [s.to_openai() for s in specs]

    def describe(self):
        return {"dialect": self.dialect, "tool_style": self.tool_style,
                "system_addendum": self.system_addendum}


class CodexAdapter(HarnessAdapter):
    dialect = "codex"
    tool_style = "json"
    system_addendum = ("Call tools with {\"name\": ..., \"arguments\": {...}} inside a "
                       "```json fence. One call per message.")


class ClaudeCodeAdapter(HarnessAdapter):
    dialect = "claude-code"
    tool_style = "xml"
    system_addendum = ("Wrap every tool call in <tool_call>{...}</tool_call>. "
                       "Text outside the tag is shown to the user.")

    def render_result(self, result):
        return format_tool_result(result, "tag")


class OpencodeAdapter(HarnessAdapter):
    dialect = "opencode"
    tool_style = "markdown"
    system_addendum = "Describe the tool call in a fenced block tagged with the tool name."

    def parse(self, text):
        calls = parse_tool_calls(text)
        if calls:
            return calls
        # ```fs_read\n{"path": "x"}\n```
        found = re.findall(r"```([a-zA-Z_][\w.]*)\s*(\{.*?\})\s*```", text or "", re.S)
        out = []
        for i, (name, args) in enumerate(found):
            try:
                parsed = json.loads(args)
            except ValueError:
                parsed = {}
            if not isinstance(parsed, dict):
                continue
            out.append(ToolCall("call_%d" % i, name, parsed))
        return out


class DeepSeekHarnessAdapter(HarnessAdapter):
    dialect = "deepseek"
    tool_style = "json"
    system_addendum = ("Return a JSON array of calls in \"tool_calls\". Empty array means "
                       "you are done.")

    def parse(self, text):
        calls = parse_tool_calls(text)
        if calls:
            return calls
        # a bare array of {name, arguments}
        start = text.find("[")
        end = text.rfind("]")
        if start >= 0 and end > start:
            try:
                arr = json.loads(text[start:end + 1])
            except ValueError:
                return []
            out = []
            for i, item in enumerate(arr):
                if isinstance(item, dict) and (item.get("name") or item.get("tool")):
                    out.append(ToolCall("call_%d" % i, item.get("name") or item.get("tool"),
                                        item.get("arguments") or {}))
            return out
        return []


ADAPTERS = {
    "codex": CodexAdapter(),
    "claude-code": ClaudeCodeAdapter(),
    "opencode": OpencodeAdapter(),
    "deepseek": DeepSeekHarnessAdapter(),
    "generic": HarnessAdapter(),
}


def get(dialect):
    if dialect not in ADAPTERS:
        raise KeyError("unknown dialect %r (have %s)" % (dialect, ", ".join(sorted(ADAPTERS))))
    return ADAPTERS[dialect]


def detect(text):
    """Best-effort dialect detection from model output."""
    if "<tool_call>" in (text or ""):
        return "claude-code"
    if "```json" in (text or ""):
        return "codex"
    if "```" in (text or ""):
        return "opencode"
    return "generic"


def convert(call, from_dialect, to_dialect):
    """Re-frame a call for a different harness without touching its semantics."""
    src = get(from_dialect)
    dst = get(to_dialect)
    parsed = src.parse(json.dumps(call.describe())) or [call]
    return {"call": parsed[0].describe(), "rendered_for": dst.dialect,
            "addendum": dst.system_addendum}


def compatibility_matrix():
    """Which dialects round-trip through the generic parser."""
    sample = {"id": "call_0", "name": "fs_read", "arguments": {"path": "README.md"}}
    rows = []
    for name, adapter in sorted(ADAPTERS.items()):
        text = json.dumps(sample)
        if adapter.dialect == "claude-code":
            text = "<tool_call>%s</tool_call>" % text
        elif adapter.dialect == "codex":
            text = "```json\n%s\n```" % text
        elif adapter.dialect == "opencode":
            text = "```fs_read\n%s\n```" % json.dumps(sample["arguments"])
        parsed = adapter.parse(text)
        rows.append({"dialect": name, "parsed": len(parsed),
                     "ok": bool(parsed) and parsed[0].name == sample["name"]})
    return rows
