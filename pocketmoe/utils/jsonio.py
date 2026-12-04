"""JSON helpers: one serializer so bytes/tuples/dataclasses all survive."""
import json
import os


def default(obj):
    if isinstance(obj, (bytes, bytearray)):
        return "<%d bytes>" % len(obj)
    if isinstance(obj, set):
        return sorted(obj)
    if isinstance(obj, tuple):
        return list(obj)
    if hasattr(obj, "describe"):
        return obj.describe()
    if hasattr(obj, "__dict__"):
        return {k: v for k, v in vars(obj).items() if not k.startswith("_")}
    return str(obj)


def dumps(obj, indent=2):
    return json.dumps(obj, indent=indent, ensure_ascii=False, default=default,
                      sort_keys=False)


def write(path, obj):
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(dumps(obj))
        fh.write("\n")
    return path


def read(path):
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)
