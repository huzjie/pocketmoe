"""Minimal fixed-width table renderer.

Chosen over a dependency because the CLI is supposed to run on a phone with
nothing installed. Right-aligns numeric columns by sniffing the cell content.
"""


def _is_number(text):
    t = text.replace(",", "").replace("%", "").replace("$", "")
    for ch in ("B", "K", "M", "G", "i"):
        t = t.replace(ch, "")
    if not t:
        return False
    try:
        float(t)
        return True
    except ValueError:
        return False


def _align(row):
    return ["r" if c and _is_number(c) else "l" for c in row]


def render(headers, rows, sep="  ", aligns=None, rule=False):
    """Return a string table. rows may be lists or dicts (dict -> header order)."""
    headers = [str(h) for h in headers]
    norm = []
    for row in rows:
        if isinstance(row, dict):
            norm.append([("" if row.get(h) is None else str(row.get(h))) for h in headers])
        else:
            cells = [("" if c is None else str(c)) for c in row]
            while len(cells) < len(headers):
                cells.append("")
            norm.append(cells[: len(headers)])

    widths = [len(h) for h in headers]
    for row in norm:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    if aligns is None:
        # decide per column, not per cell: a mostly-numeric column right-aligns,
        # a column of "3.00 GiB" style cells stays left so the units line up.
        aligns = []
        for i in range(len(headers)):
            cells = [r[i] for r in norm if r[i]]
            if not cells:
                aligns.append("l")
                continue
            numeric = sum(1 for c in cells if _is_number(c))
            aligns.append("r" if numeric >= 0.8 * len(cells) else "l")

    def fmt(cells):
        out = []
        for i, cell in enumerate(cells):
            if aligns[i] == "r":
                out.append(cell.rjust(widths[i]))
            else:
                out.append(cell.ljust(widths[i]))
        return sep.join(out).rstrip()

    lines = [fmt(headers)]
    if rule:
        lines.append(sep.join("-" * w for w in widths))
    for row in norm:
        lines.append(fmt(row))
    return "\n".join(lines)


def kv_block(pairs, sep="  "):
    """Render ordered (key, value) pairs as an aligned two-column block."""
    rows = [[str(k), "" if v is None else str(v)] for k, v in pairs]
    return render(["field", "value"], rows, sep=sep, rule=False)
