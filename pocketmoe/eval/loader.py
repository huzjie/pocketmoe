"""Load task fixtures from JSON, so a team can keep its own task set outside the code."""
import glob
import json
import os

from .tasks import EvalTask

FIXTURE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")


def load_file(path):
    with open(path, "r", encoding="utf-8") as fh:
        raw = json.load(fh)
    if isinstance(raw, dict):
        raw = raw.get("tasks", [])
    tasks = []
    for i, row in enumerate(raw):
        missing = [k for k in ("prompt", "expected") if k not in row]
        if missing:
            raise ValueError("%s: task %d is missing %s"
                             % (os.path.basename(path), i, ", ".join(missing)))
        tasks.append(EvalTask(
            tid=row.get("id") or "%s-%02d" % (row.get("family", "task"), i),
            family=row.get("family", "generic"),
            prompt=row["prompt"],
            expected=str(row["expected"]),
            meta={k: v for k, v in row.items()
                  if k not in ("id", "family", "prompt", "expected")},
        ))
    return tasks


def load_dir(path=None, families=None):
    path = path or FIXTURE_DIR
    tasks = []
    for f in sorted(glob.glob(os.path.join(path, "*.json"))):
        part = load_file(f)
        if families and part[0].family not in families:
            continue
        tasks.extend(part)
    return tasks


def names(path=None):
    path = path or FIXTURE_DIR
    return [os.path.splitext(os.path.basename(f))[0]
            for f in sorted(glob.glob(os.path.join(path, "*.json")))]
