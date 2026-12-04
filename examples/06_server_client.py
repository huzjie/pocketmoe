"""Start the server, talk to it with the standard library, shut it down.

Run: python examples/06_server_client.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import urllib.request

from pocketmoe.runtime.server import serve_background

server, port = serve_background(port=0)
base = "http://127.0.0.1:%d" % port


def get(path):
    with urllib.request.urlopen(base + path, timeout=10) as resp:
        return json.loads(resp.read().decode())


print("health  ", get("/health"))
print("models  ", get("/v1/models")["data"][0]["meta"])

plan = get("/v1/plan?ctx=8192")
print("plan    ", {k: plan[k] for k in ("rss_budget", "pinned_experts", "residency_pct")})

body = json.dumps({"messages": [{"role": "user", "content": "hello"}],
                   "max_tokens": 8}).encode()
req = urllib.request.Request(base + "/v1/chat/completions", data=body,
                             headers={"Content-Type": "application/json"})
with urllib.request.urlopen(req, timeout=20) as resp:
    payload = json.loads(resp.read().decode())
print("answer  ", payload["choices"][0]["message"]["content"])
print("usage   ", payload["usage"])

server.shutdown()
server.server_close()
print("server stopped")
