"""Tool-call protocol.

One internal representation (``ToolCall``), many dialects at the edge. Everything
the loop does - validating arguments, counting tool calls, recording results -
happens on the normalised form, so adding a harness dialect is a parser, not a
fork of the loop.

The parser is deliberately strict about *shape* and forgiving about *framing*:
models wrap JSON in fences, in XML-ish tags, or in nothing at all. What it will
not do is guess arguments that are not there.
"""
import json
import re
import re
from dataclasses import dataclass, field

from ..core.errors import ProtocolError


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict = field(default_factory=dict)

    def describe(self):
        return {"name": self.name, "description": self.description,
                "parameters": self.parameters}

    def to_openai(self):
        return {"type": "function",
                "function": {"name": self.name, "description": self.description,
                             "parameters": self.parameters or {"type": "object",
                                                               "properties": {}}}}


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict = field(default_factory=dict)
    raw: str = ""

    def describe(self):
        return {"id": self.id, "name": self.name, "arguments": self.arguments}


@dataclass
class ToolResult:
    call_id: str
    ok: bool
    content: str = ""
    error: str = ""
    meta: dict = field(default_factory=dict)

    def describe(self):
        return {"call_id": self.call_id, "ok": self.ok,
                "content": self.content[:200], "error": self.error, "meta": self.meta}


_FENCE = re.compile(r"```(?:json|tool|tool_call)?\s*(\{.*?\})\s*```", re.S)
_TAG = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)


def parse_tool_calls(text, default_id="call_0"):
    """Extract tool calls from model output. Returns [] if there are none."""
    if not text:
        return []
    blocks = []
    for pattern in (_TAG, _FENCE):
        found = pattern.findall(text)
        if found:
            blocks = found
            break
    if not blocks:
        # no fence, no tag: scan balanced objects and keep the ones that look
        # like a call. A loose regex either misses `{"id":..,"name":..}` or
        # swallows half the reply; brace matching plus json.loads does neither.
        blocks = [b for b in _balanced_objects(text)
                  if '"name"' in b or '"tool"' in b]
    calls = []
    for i, block in enumerate(blocks):
        try:
            obj = json.loads(block)
        except ValueError:
            continue
        name = obj.get("name") or obj.get("tool")
        args = obj.get("arguments") or obj.get("args") or obj.get("parameters") or {}
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                args = {"input": args}
        if not name:
            continue
        calls.append(ToolCall("%s_%d" % (default_id, i), str(name), args, block))
    return calls


def _balanced_objects(text):
    out = []
    depth = 0
    start = -1
    in_str = False
    esc = False
    for i, ch in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            if depth > 0:
                depth -= 1
                if depth == 0 and start >= 0:
                    out.append(text[start:i + 1])
    return out


def require_arguments(call, required):
    missing = [k for k in required if k not in (call.arguments or {})]
    if missing:
        raise ProtocolError("tool %s missing arguments: %s" % (call.name, ", ".join(missing)),
                            tool=call.name, missing=missing)
    return call.arguments


def format_tool_result(result, dialect="json"):
    if dialect == "json":
        return json.dumps({"ok": result.ok, "content": result.content,
                           "error": result.error}, ensure_ascii=False)
    if dialect == "tag":
        return "<tool_result id=\"%s\" ok=\"%s\">%s</tool_result>" % (
            result.call_id, "true" if result.ok else "false",
            result.content if result.ok else result.error)
    raise ProtocolError("unknown dialect %r" % dialect)


def to_openai_tools(specs):
    return [s.to_openai() for s in specs]


def stream_deltas(text, chunk=8):
    """Split text into SSE-ish deltas the way a runtime would emit them."""
    return [text[i:i + chunk] for i in range(0, len(text), max(1, chunk))]
