"""Filesystem sandbox for local tools.

Rules, in order:

1. resolve to a real absolute path (``os.path.realpath`` so symlinks cannot
   escape), then require it to be inside the root;
2. refuse paths whose resolved form escapes via ``..`` even if the prefix looks
   right (``/root/work`` vs ``/root/workstation``);
3. cap read and write sizes, and optionally restrict extensions;
4. shell access is off unless explicitly enabled - a local agent that can run
   arbitrary commands is not a feature, it is a liability with a config flag.

Every refusal raises ``SandboxError`` with the offending path, because a silent
fallback is how an agent ends up writing outside its workspace.
"""
import os

from ..core.errors import SandboxError


class Sandbox(object):
    def __init__(self, root, max_read_bytes=2 * 1024 * 1024, max_write_bytes=1024 * 1024,
                 allow_shell=False, allow_ext=None, deny_names=(".env", "id_rsa", "id_ed25519")):
        self.root = os.path.realpath(root)
        self.max_read_bytes = int(max_read_bytes)
        self.max_write_bytes = int(max_write_bytes)
        self.allow_shell = bool(allow_shell)
        self.allow_ext = set(e.lower() for e in allow_ext) if allow_ext else None
        self.deny_names = tuple(deny_names)

    def resolve(self, path, must_exist=False):
        if path is None or str(path).strip() == "":
            raise SandboxError("empty path")
        candidate = str(path).replace("\\", "/")
        if os.name != "nt":
            candidate = candidate.replace("\\", "/")
        full = candidate if os.path.isabs(candidate) else os.path.join(self.root, candidate)
        real = os.path.realpath(full)
        if not (real == self.root or real.startswith(self.root + os.sep)):
            raise SandboxError("path escapes sandbox root", path=str(path), root=self.root)
        name = os.path.basename(real).lower()
        for deny in self.deny_names:
            if name == deny.lower():
                raise SandboxError("path is on the deny list", path=str(path), name=name)
        if must_exist and not os.path.exists(real):
            raise SandboxError("path does not exist", path=str(path))
        return real

    def check_read(self, path):
        real = self.resolve(path, must_exist=True)
        if os.path.isdir(real):
            raise SandboxError("is a directory", path=str(path))
        size = os.path.getsize(real)
        if size > self.max_read_bytes:
            raise SandboxError("file too large to read", path=str(path), size=size,
                               limit=self.max_read_bytes)
        return real

    def check_write(self, path, size=0):
        real = self.resolve(path)
        if self.allow_ext is not None:
            ext = os.path.splitext(real)[1].lower()
            if ext not in self.allow_ext:
                raise SandboxError("extension not allowed", path=str(path), ext=ext)
        if size > self.max_write_bytes:
            raise SandboxError("payload too large to write", path=str(path), size=size,
                               limit=self.max_write_bytes)
        return real

    def check_shell(self, command):
        if not self.allow_shell:
            raise SandboxError("shell access is disabled in this sandbox")
        if not command or not str(command).strip():
            raise SandboxError("empty command")
        lowered = str(command).lower()
        for banned in ("rm -rf /", "mkfs", ":(){", "dd if=/dev/zero", "shutdown", "reboot"):
            if banned in lowered:
                raise SandboxError("command rejected by policy", command=lowered[:80])
        return str(command)

    def relative(self, path):
        return os.path.relpath(self.resolve(path), self.root)

    def describe(self):
        return {"root": self.root, "max_read_bytes": self.max_read_bytes,
                "max_write_bytes": self.max_write_bytes, "allow_shell": self.allow_shell,
                "allow_ext": sorted(self.allow_ext) if self.allow_ext else None}
