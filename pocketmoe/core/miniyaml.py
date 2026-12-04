"""A 200-line YAML subset parser.

Supported: nested mappings, scalar lists, block scalars via quotes, comments,
inline ``[a, b]`` lists and inline ``{k: v}`` maps, ints/floats/bools/null.

Not supported (and not used by the shipped configs): anchors, multi-document,
folded blocks, unquoted multi-line strings. Shipping our own parser keeps the
"zero dependencies" promise, and ``doctor`` parses every config in the repo so
a broken file cannot ship silently.
"""


def _strip_comment(line):
    out = []
    quote = None
    for i, ch in enumerate(line):
        if quote:
            out.append(ch)
            if ch == quote:
                quote = None
            continue
        if ch in ("'", '"'):
            quote = ch
            out.append(ch)
            continue
        if ch == "#" and (i == 0 or line[i - 1] in " \t"):
            break
        out.append(ch)
    return "".join(out).rstrip()


def _scalar(text):
    t = text.strip()
    if t == "":
        return None
    if (t[0] == t[-1]) and len(t) >= 2 and t[0] in ("'", '"'):
        body = t[1:-1]
        if t[0] == '"':
            body = body.replace("\\n", "\n").replace("\\t", "\t").replace('\\"', '"')
        return body
    low = t.lower()
    if low in ("true", "yes", "on"):
        return True
    if low in ("false", "no", "off"):
        return False
    if low in ("null", "none", "~"):
        return None
    if t.startswith("[") and t.endswith("]"):
        inner = t[1:-1].strip()
        if not inner:
            return []
        return [_scalar(x) for x in _split_commas(inner)]
    if t.startswith("{") and t.endswith("}"):
        inner = t[1:-1].strip()
        out = {}
        if not inner:
            return out
        for part in _split_commas(inner):
            k, _, v = part.partition(":")
            out[_scalar(k)] = _scalar(v)
        return out
    try:
        if t.isdigit() or (t[0] in "+-" and t[1:].isdigit()):
            return int(t)
    except IndexError:
        pass
    try:
        return float(t)
    except ValueError:
        return t


def _split_commas(text):
    parts, buf, depth, quote = [], [], 0, None
    for ch in text:
        if quote:
            buf.append(ch)
            if ch == quote:
                quote = None
            continue
        if ch in ("'", '"'):
            quote = ch
            buf.append(ch)
            continue
        if ch in "[{":
            depth += 1
        elif ch in "]}":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append("".join(buf))
            buf = []
            continue
        buf.append(ch)
    if buf:
        parts.append("".join(buf))
    return parts


def _tokenize(text):
    lines = []
    for raw in text.splitlines():
        if "\t" in raw[:len(raw) - len(raw.lstrip())]:
            raw = raw.replace("\t", "  ")
        stripped = _strip_comment(raw)
        if not stripped.strip():
            continue
        indent = len(stripped) - len(stripped.lstrip(" "))
        lines.append((indent, stripped.strip()))
    return lines


def _parse_block(lines, i, indent):
    if i >= len(lines):
        return None, i
    if lines[i][1].startswith("- "):
        return _parse_list(lines, i, indent)
    return _parse_map(lines, i, indent)


def _parse_list(lines, i, indent):
    out = []
    while i < len(lines) and lines[i][0] == indent and lines[i][1].startswith("- "):
        item = lines[i][1][2:].strip()
        if item == "":
            if i + 1 < len(lines) and lines[i + 1][0] > indent:
                value, i = _parse_block(lines, i + 1, lines[i + 1][0])
                out.append(value)
            else:
                out.append(None)
                i += 1
            continue
        if ":" in item and not item.startswith(("'", '"')) and not item.startswith(("http://", "https://")):
            key, _, rest = item.partition(":")
            entry = {key.strip(): _scalar(rest)}
            i += 1
            while i < len(lines) and lines[i][0] > indent and not lines[i][1].startswith("- "):
                k2, _, r2 = lines[i][1].partition(":")
                child_indent = lines[i][0]
                i += 1
                if r2.strip() == "":
                    if i < len(lines) and lines[i][0] > child_indent:
                        v2, i = _parse_block(lines, i, lines[i][0])
                    else:
                        v2 = None
                else:
                    v2 = _scalar(r2)
                entry[k2.strip()] = v2
            out.append(entry)
        else:
            out.append(_scalar(item))
            i += 1
    return out, i


def _parse_map(lines, i, indent):
    out = {}
    while i < len(lines) and lines[i][0] == indent and not lines[i][1].startswith("- "):
        text = lines[i][1]
        key, sep, rest = text.partition(":")
        if not sep:
            raise ValueError("expected 'key: value' at %r" % text)
        key = key.strip()
        rest = rest.strip()
        i += 1
        if rest == "":
            if i < len(lines) and lines[i][0] > indent:
                value, i = _parse_block(lines, i, lines[i][0])
            elif i < len(lines) and lines[i][0] == indent and lines[i][1].startswith("- "):
                value, i = _parse_list(lines, i, indent)
            else:
                value = None
        else:
            value = _scalar(rest)
        out[key] = value
    return out, i


def loads(text):
    lines = _tokenize(text)
    if not lines:
        return {}
    value, i = _parse_block(lines, 0, lines[0][0])
    if i != len(lines):
        raise ValueError("trailing content at line %d: %r" % (i, lines[i][1]))
    return value


def load_file(path):
    with open(path, "r", encoding="utf-8") as fh:
        return loads(fh.read())


def dumps(obj, indent=0):
    """Minimal emitter, good enough for writing generated configs back out."""
    pad = "  " * indent
    lines = []
    if isinstance(obj, dict):
        for k in obj:
            v = obj[k]
            if isinstance(v, (dict, list)):
                lines.append("%s%s:" % (pad, k))
                lines.append(dumps(v, indent + 1))
            else:
                lines.append("%s%s: %s" % (pad, k, _emit_scalar(v)))
    elif isinstance(obj, list):
        for item in obj:
            if isinstance(item, (dict, list)):
                lines.append("%s-" % pad)
                lines.append(dumps(item, indent + 1))
            else:
                lines.append("%s- %s" % (pad, _emit_scalar(item)))
    else:
        lines.append("%s%s" % (pad, _emit_scalar(obj)))
    return "\n".join(lines)


def _emit_scalar(v):
    if v is None:
        return "null"
    if v is True:
        return "true"
    if v is False:
        return "false"
    if isinstance(v, (int, float)):
        return repr(v)
    s = str(v)
    if s == "" or s.strip() != s or any(c in s for c in ":#[]{}\n"):
        return '"%s"' % s.replace('"', '\\"')
    return s
