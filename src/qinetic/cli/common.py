"""Shared helpers of the command line: log, temperature formatting, tensor components."""
from ..exporters.tables import jsonable as _jsonable   # noqa: F401

XY = "xy"
POL = {"x": (1, 0), "y": (0, 1), "sigma+": (1, 1j), "sigma-": (1, -1j)}


def _log(msg):
    print(msg, flush=True)


_TK = {"factor": None}            # set by cmd_run when [units] temperature = "K": code energy -> kelvin


def tstr(T):
    """Temperature for the log: kelvin when the input was given in kelvin, code units otherwise."""
    return f"{T * _TK['factor']:.4g} K" if _TK["factor"] else f"{T:.4g}"


def tlist(Ts):
    return "[" + ", ".join(tstr(t) for t in Ts) + "]"


def parse_comp(txt):
    """'x;yy' -> (0, 1, 1)."""
    c, ab = txt.replace(" ", "").split(";")
    return ("xy".index(c), "xy".index(ab[0]), "xy".index(ab[1]))


def _comp(c, a, b):
    return f"{XY[c]};{XY[a]}{XY[b]}"
