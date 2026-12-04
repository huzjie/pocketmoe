"""Counters the server and engine share. Cheap, JSON-able, no dependencies."""
import threading


class Metrics(object):
    def __init__(self):
        self._lock = threading.Lock()
        self.counters = {"requests": 0, "tokens_out": 0, "tokens_in": 0,
                         "spec_loops": 0, "spec_accepted": 0, "spec_rejected": 0,
                         "errors": 0}

    def incr(self, key, n=1):
        with self._lock:
            self.counters[key] = self.counters.get(key, 0) + n

    def snapshot(self):
        with self._lock:
            return dict(self.counters)

    def prometheus(self):
        snap = self.snapshot()
        lines = ["# pocketmoe metrics"]
        for k in sorted(snap):
            lines.append("pocketmoe_%s %d" % (k, snap[k]))
        return "\n".join(lines) + "\n"
