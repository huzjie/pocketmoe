"""Human-readable number formatting.

Every reported figure in this project passes through here, so the same byte count
is never rendered two ways in two places (which is how docs and CLI drift apart).
Binary units on purpose: RSS limits are quoted by the OS in GiB, not GB.
"""
UNITS = ("B", "KiB", "MiB", "GiB", "TiB", "PiB")


def fmt_bytes(n, digits=2):
    """Format a byte count with binary units. Always exact-ish, never rounded to 0."""
    if n is None:
        return "-"
    n = float(n)
    sign = "-" if n < 0 else ""
    n = abs(n)
    idx = 0
    while n >= 1024.0 and idx < len(UNITS) - 1:
        n /= 1024.0
        idx += 1
    if idx == 0:
        return "%s%d %s" % (sign, int(round(n)), UNITS[0])
    return "%s%s %s" % (sign, ("%." + str(digits) + "f") % n, UNITS[idx])


def parse_bytes(text):
    """Parse '3gib', '512m', '1024' into bytes. Raises ValueError on junk."""
    if isinstance(text, (int, float)):
        return int(text)
    s = str(text).strip().lower().replace(" ", "")
    if not s:
        raise ValueError("empty size")
    mult = 1
    for i, unit in enumerate(UNITS):
        for form in (unit.lower(), unit.lower()[:-1] if unit.lower().endswith("b") else unit.lower()):
            if form and s.endswith(form):
                mult = 1024 ** i
                s = s[: -len(form)]
                break
        else:
            continue
        break
    return int(float(s) * mult)


def fmt_ms(seconds, digits=2):
    """Seconds -> milliseconds string. Accepts seconds, always."""
    if seconds is None:
        return "-"
    return ("%." + str(digits) + "f ms") % (float(seconds) * 1000.0)


def fmt_pct(x, digits=1):
    """Accepts a percentage already (22.04 -> '22.0%'). Callers here store pct."""
    if x is None:
        return "-"
    return ("%." + str(digits) + "f%%") % float(x)


def fmt_num(x, digits=2):
    if x is None:
        return "-"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, int):
        return str(x)
    return ("%." + str(digits) + "f") % float(x)


def fmt_int(x):
    if x is None:
        return "-"
    return "{:,}".format(int(x))


def fmt_duration(seconds):
    """0.42 -> '420 ms', 92 -> '1m32s'."""
    if seconds is None:
        return "-"
    s = float(seconds)
    if s < 1.0:
        return "%.0f ms" % (s * 1000.0)
    if s < 60.0:
        return "%.2f s" % s
    m, rem = divmod(int(round(s)), 60)
    return "%dm%02ds" % (m, rem)
