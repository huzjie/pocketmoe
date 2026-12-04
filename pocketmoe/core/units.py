"""Unit helpers. Bytes are binary (GiB) unless a name says otherwise."""

KB = 1024
MB = 1024 ** 2
GB = 1024 ** 3
TB = 1024 ** 4


def fmt_bytes(n, nd=2):
    """1536 -> '1.50 KiB'. Negative and None are handled without raising."""
    if n is None:
        return "n/a"
    sign = "-" if n < 0 else ""
    n = abs(float(n))
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if n < 1024 or unit == "TiB":
            if unit == "B":
                return "%s%d B" % (sign, int(n))
            return "%s%.*f %s" % (sign, nd, n, unit)
        n /= 1024.0
    return "%s%.*f TiB" % (sign, nd, n)


def fmt_count(n):
    """1234567 -> '1.23M'. Useful for parameter counts."""
    if n is None:
        return "n/a"
    n = float(n)
    for suffix, scale in (("T", 1e12), ("B", 1e9), ("M", 1e6), ("K", 1e3)):
        if abs(n) >= scale:
            return "%.2f%s" % (n / scale, suffix)
    return "%d" % n


def fmt_params(n):
    return fmt_count(n) + " params"


def pct(x, nd=1):
    if x is None:
        return "n/a"
    return "%.*f%%" % (nd, 100.0 * x)


def clamp(x, lo, hi):
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x


def safe_div(a, b, default=0.0):
    if not b:
        return default
    return a / b


def geometric_mean(xs):
    """Geometric mean of positive numbers; used before least squares on 1e9 data."""
    xs = [float(x) for x in xs if x > 0]
    if not xs:
        return 1.0
    acc = 0.0
    for x in xs:
        acc += _log(x)
    return _exp(acc / len(xs))


def _log(x):
    import math
    return math.log(x)


def _exp(x):
    import math
    return math.exp(x)


def round_sig(x, digits=4):
    """Round to significant digits - keeps report tables readable."""
    if x == 0 or x is None:
        return x
    from math import floor, log10
    exp = floor(log10(abs(x)))
    return round(x, -exp + digits - 1)
