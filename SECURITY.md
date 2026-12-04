# Security

## Supported versions

1.0.x receives fixes.

## What this software actually does

`pocketmoe` performs arithmetic on model dimensions and simulates scheduling. It does not
download models, does not load weights, and does not open a network connection except when you
explicitly run `pocketmoe serve`, which binds to `127.0.0.1` by default.

## The sandbox

`agent.guard.Sandbox` is a **path policy**, not an OS-level sandbox. It resolves paths with
`os.path.realpath` before checking them, refuses paths outside the configured root, refuses a
deny list (`.env`, `id_rsa`, `id_ed25519`), caps read and write sizes, and disables shell by
default.

It does **not** defend against a process that already has code execution. If you are running a
model that can emit tool calls on a machine with secrets on it, use a container or a VM. The
path policy stops an agent from wandering; it does not stop an attacker who is already inside.

## The HTTP server

`runtime.server` is a single-threaded-per-connection `ThreadingHTTPServer` with a 1 MiB request
body cap, JSON parsing, and no authentication. It is a development and integration surface. Put
it behind a proxy that terminates TLS and enforces auth before exposing it to anything.

## Reporting

Open a private security advisory on the repository, or email the maintainers listed in
`pyproject.toml`. Please include the config and the command; both are required to reproduce
anything in this codebase.
