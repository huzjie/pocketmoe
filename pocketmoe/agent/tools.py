"""Local tool registry.

Seven tools, all of them boring on purpose: an on-device agent that can read,
list, write, grep, count, patch and (optionally) run a command covers the coding
and document workflows this model is aimed at, without an open-ended shell in the
default configuration.
"""
import json
import os
import re

from ..core.errors import SandboxError
from .guard import Sandbox
from .protocol import ToolResult, ToolSpec


class ToolRegistry(object):
    def __init__(self, sandbox=None):
        self.sandbox = sandbox or Sandbox(".")
        self.tools = {}
        self.calls = 0
        self.denied = 0
        self._register_defaults()

    def register(self, spec, fn):
        self.tools[spec.name] = (spec, fn)
        return self

    def specs(self):
        return [spec for spec, _ in self.tools.values()]

    def describe(self):
        return {"tools": [s.describe() for s in self.specs()],
                "calls": self.calls, "denied": self.denied,
                "sandbox": self.sandbox.describe()}

    def call(self, name, arguments, call_id="call"):
        self.calls += 1
        if name not in self.tools:
            return ToolResult(call_id, False, error="unknown tool %r" % name)
        spec, fn = self.tools[name]
        try:
            content = fn(**arguments)
            return ToolResult(call_id, True, content=str(content))
        except SandboxError as exc:
            self.denied += 1
            return ToolResult(call_id, False, error="%s: %s" % (exc.code, exc.message))
        except TypeError as exc:
            return ToolResult(call_id, False, error="bad arguments: %s" % exc)
        except Exception as exc:                                    # noqa: BLE001
            return ToolResult(call_id, False, error="%s: %s" % (type(exc).__name__, exc))

    # ---- default tools --------------------------------------------------
    def _register_defaults(self):
        sb = self.sandbox

        def fs_list(path=".", depth=2):
            real = sb.resolve(path, must_exist=True)
            if not os.path.isdir(real):
                raise SandboxError("not a directory", path=path)
            rows = []
            base_depth = real.rstrip(os.sep).count(os.sep)
            for root, dirs, files in os.walk(real):
                dirs[:] = [d for d in dirs if not d.startswith(".") and d != "__pycache__"]
                level = root.count(os.sep) - base_depth
                if level >= int(depth):
                    dirs[:] = []
                for f in sorted(files)[:40]:
                    rows.append(os.path.relpath(os.path.join(root, f), sb.root))
                if len(rows) >= 200:
                    break
            return "\n".join(rows) if rows else "(empty)"

        def fs_read(path, max_lines=400):
            real = sb.check_read(path)
            with open(real, "r", encoding="utf-8", errors="replace") as fh:
                lines = fh.read().splitlines()
            clipped = lines[: int(max_lines)]
            suffix = "" if len(lines) <= int(max_lines) else "\n... (%d more lines)" % (len(lines) - int(max_lines))
            return "\n".join(clipped) + suffix

        def fs_write(path, content):
            payload = str(content)
            real = sb.check_write(path, size=len(payload.encode("utf-8")))
            parent = os.path.dirname(real)
            if parent and not os.path.isdir(parent):
                os.makedirs(parent, exist_ok=True)
            with open(real, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(payload)
            return "wrote %d bytes to %s" % (len(payload.encode("utf-8")), sb.relative(real))

        def fs_append(path, content):
            payload = str(content)
            real = sb.check_write(path, size=len(payload.encode("utf-8")))
            with open(real, "a", encoding="utf-8", newline="\n") as fh:
                fh.write(payload)
            return "appended %d bytes" % len(payload.encode("utf-8"))

        def fs_grep(pattern, path=".", max_hits=50):
            real = sb.resolve(path, must_exist=True)
            rx = re.compile(pattern)
            hits = []
            targets = [real] if os.path.isfile(real) else _walk_files(real, sb.root)
            for target in targets:
                try:
                    if os.path.getsize(target) > sb.max_read_bytes:
                        continue
                    with open(target, "r", encoding="utf-8", errors="replace") as fh:
                        for i, line in enumerate(fh, 1):
                            if rx.search(line):
                                hits.append("%s:%d: %s" % (os.path.relpath(target, sb.root), i, line.rstrip()[:200]))
                                if len(hits) >= int(max_hits):
                                    return "\n".join(hits)
                except OSError:
                    continue
            return "\n".join(hits) if hits else "(no matches)"

        def fs_wc(path):
            real = sb.check_read(path)
            with open(real, "r", encoding="utf-8", errors="replace") as fh:
                data = fh.read()
            return json.dumps({"bytes": len(data.encode("utf-8")),
                               "lines": data.count("\n") + (1 if data and not data.endswith("\n") else 0),
                               "chars": len(data)})

        def shell(command, timeout=30):
            sb.check_shell(command)
            import subprocess
            proc = subprocess.run(command, shell=True, cwd=sb.root, capture_output=True,
                                  text=True, timeout=max(1, min(120, int(timeout))))
            return "$ %s\n%s%s" % (command, proc.stdout, proc.stderr)

        self.register(ToolSpec("fs_list", "List files under a directory (relative to sandbox root)",
                               {"type": "object", "properties": {"path": {"type": "string"},
                                                                 "depth": {"type": "integer"}},
                                "required": []}), fs_list)
        self.register(ToolSpec("fs_read", "Read a UTF-8 text file",
                               {"type": "object", "properties": {"path": {"type": "string"},
                                                                 "max_lines": {"type": "integer"}},
                                "required": ["path"]}), fs_read)
        self.register(ToolSpec("fs_write", "Create or overwrite a text file",
                               {"type": "object", "properties": {"path": {"type": "string"},
                                                                 "content": {"type": "string"}},
                                "required": ["path", "content"]}), fs_write)
        self.register(ToolSpec("fs_append", "Append text to a file",
                               {"type": "object", "properties": {"path": {"type": "string"},
                                                                 "content": {"type": "string"}},
                                "required": ["path", "content"]}), fs_append)
        self.register(ToolSpec("fs_grep", "Regex search inside the workspace",
                               {"type": "object", "properties": {"pattern": {"type": "string"},
                                                                 "path": {"type": "string"}},
                                "required": ["pattern"]}), fs_grep)
        self.register(ToolSpec("fs_wc", "Count bytes/lines/chars of a file",
                               {"type": "object", "properties": {"path": {"type": "string"}},
                                "required": ["path"]}), fs_wc)
        self.register(ToolSpec("shell", "Run a shell command (disabled unless allow_shell)",
                               {"type": "object", "properties": {"command": {"type": "string"},
                                                                 "timeout": {"type": "integer"}},
                                "required": ["command"]}), shell)


def _walk_files(root, sandbox_root, limit=200):
    out = []
    for base, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if not d.startswith(".") and d != "__pycache__"]
        for f in files:
            out.append(os.path.join(base, f))
            if len(out) >= limit:
                return out
    return out
