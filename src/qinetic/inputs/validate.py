"""
Check and prepare an input file against its description (inputs/schema.py), before any calculation.

    cfg, notes = prepare(raw)      # raises ConfigError listing every type problem; notes = warnings to print

prepare() reports unknown tables and keys ("did you mean ...?"), checks the types and choices of the values,
converts quantities written with a unit to code units (or, for the virtual experiments, to the SI unit of the key),
and renames deprecated keys.  Plain numbers are left untouched, so older input files give the same numbers.
"""
import copy
import numbers

from .. import units as U
from .schema import TABLES, EXPERIMENTS, PT_KEYS, DEPRECATED, _EXP_TAU, _EXP_COMMON, suggest


class _Problems(list):
    def add(self, where, msg):
        self.append(f"{where}: {msg}")


def _is_num(v):
    return isinstance(v, numbers.Real) and not isinstance(v, bool)


def _unit_ok(v, key):
    """A string that reads as a quantity of the key's dimension (checked again, fully, on conversion)."""
    if not isinstance(v, str) or not (key.unit or key.si):
        return False
    try:
        U.parse(v)
        return True
    except U.UnitError:
        return False


def _check_value(where, name, v, key, probs):
    k = key.kind
    num = lambda x: _is_num(x) or _unit_ok(x, key)
    ok = {
        "number": lambda: num(v),
        "int": lambda: isinstance(v, int) and not isinstance(v, bool),
        "bool": lambda: isinstance(v, bool),
        "str": lambda: isinstance(v, str),
        "numlist": lambda: num(v) or (isinstance(v, list) and all(num(x) for x in v)),
        "vector": lambda: isinstance(v, list) and all(_is_num(x) for x in v),
        "list": lambda: isinstance(v, list),
        "span": lambda: num(v) or (isinstance(v, list) and all(num(x) for x in v)) or
                        (isinstance(v, dict) and {"start", "stop", "num"} <= set(v)
                         and num(v["start"]) and num(v["stop"]) and isinstance(v["num"], int)),
        "any": lambda: True,
    }[k]()
    if not ok:
        what = {"number": "a number" + (" (or a quantity such as \"10 K\")" if key.unit or key.si else ""),
                "int": "an integer", "bool": "true or false", "str": "a string", "numlist": "a number or a list of numbers",
                "vector": "a list of numbers", "list": "a list", "span": "a number, a list or {start, stop, num}"}[k]
        probs.add(where, f"'{name}' must be {what} (got {v!r})")
    elif key.choices and v not in key.choices:
        probs.add(where, f"'{name}' must be one of {', '.join(map(repr, key.choices))} (got {v!r})")


def _walk(cfg):
    """(where, table name, table dict, schema keys or None for free tables) for every table of the file."""
    for name, val in cfg.items():
        if name not in TABLES:
            continue
        tab = TABLES[name]
        items = val if isinstance(val, list) else [val]
        for n, t in enumerate(items, 1):
            if isinstance(t, dict):
                yield (f"[[{name}]] #{n}" if isinstance(val, list) else f"[{name}]"), name, t, tab


def unknown_keys(cfg):
    """Messages for every table or key of the input file that the code does not read."""
    out = []
    for name in cfg:
        if name not in TABLES:
            out.append(f"unknown table [{name}]{suggest(name, TABLES)}; it is ignored")
    for where, name, t, tab in _walk(cfg):
        if tab.free:
            continue
        if name == "experiment":
            typ = t.get("type")
            if typ not in EXPERIMENTS:
                continue                                   # the runner reports the bad type itself
            known = set(_EXP_COMMON) | set(EXPERIMENTS[typ]) | {"tau"}
            where = f"{where} ({typ})"
            for k, v in t.items():
                if k == "pt" and isinstance(v, dict):
                    out += [f"{where} pt: unknown key '{x}'{suggest(x, PT_KEYS)}; it is ignored" for x in v if x not in PT_KEYS]
        else:
            known = set(tab.keys) | {old for (tb, old) in DEPRECATED if tb == name}
        out += [f"{where}: unknown key '{k}'{suggest(k, known)}; it is ignored" for k in t if k not in known]
    return out


def type_problems(cfg):
    probs = _Problems()
    for where, name, t, tab in _walk(cfg):
        if tab.free:
            continue
        if name == "experiment":
            typ = t.get("type")
            if typ not in EXPERIMENTS:
                continue
            keys = {**_EXP_COMMON, **EXPERIMENTS[typ]}
            for k, v in t.items():
                if k in keys:
                    _check_value(f"{where} ({typ})", k, v, keys[k], probs)
                elif k == "tau" and not isinstance(v, str):
                    probs.add(f"{where} ({typ})", f"'tau' needs a unit, e.g. \"10 ps\" (got {v!r})")
            continue
        for k, v in t.items():
            if k in tab.keys:
                _check_value(where, k, v, tab.keys[k], probs)
    return probs


# ------------------------------------------------------------------ units
def _conv(v, f):
    if isinstance(v, str):
        return f(v)
    if isinstance(v, list):
        return [_conv(x, f) for x in v]
    if isinstance(v, dict) and {"start", "stop"} <= set(v):
        return {**v, "start": _conv(v["start"], f), "stop": _conv(v["stop"], f)}
    return v


def _has_str(v):
    return isinstance(v, str) or (isinstance(v, list) and any(_has_str(x) for x in v)) or \
        (isinstance(v, dict) and any(_has_str(x) for x in v.values()))


def convert_units(cfg, probs):
    """Quantities written with a unit -> code units (in place on a copy made by prepare)."""
    u = cfg.get("units", {})
    E0, g = u.get("energy_meV"), float(u.get("g", 2.0))
    for where, name, t, tab in _walk(cfg):
        if tab.free:
            continue
        if name == "experiment":
            typ = t.get("type")
            if typ not in EXPERIMENTS:
                continue
            keys = EXPERIMENTS[typ]
            if "tau" in t and isinstance(t["tau"], str) and _EXP_TAU.get(typ):     # one name for the relaxation time
                t[_EXP_TAU[typ]] = t.pop("tau")
            for k in list(t):
                key = keys.get(k)
                if key is not None and key.si and _has_str(t[k]):
                    dim, f = key.si
                    try:
                        t[k] = _conv(t[k], lambda s: U.to_si(s, dim) / f)
                    except U.UnitError as e:
                        probs.add(f"{where} ({typ})", f"'{k}': {e}")
            if isinstance(t.get("pt"), dict):
                for k, v in t["pt"].items():
                    key = PT_KEYS.get(k)
                    if key is not None and key.si and _has_str(v):
                        try:
                            t["pt"][k] = _conv(v, lambda s: U.to_si(s, key.si[0]) / key.si[1])
                        except U.UnitError as e:
                            probs.add(f"{where} ({typ}) pt", f"'{k}': {e}")
            continue
        for k in list(t):
            key = tab.keys.get(k)
            if key is None or not key.unit or not _has_str(t[k]):
                continue
            try:
                if name == "calculation" and k == "temperatures":
                    t[k] = _temperatures_in_kelvin(t[k], u, E0)
                else:
                    t[k] = _conv(t[k], lambda s: U.to_code(s, key.unit, E0, g))
            except U.UnitError as e:
                probs.add(where, f"'{k}': {e}")


def _temperatures_in_kelvin(spec, u, E0):
    """Temperatures with units are read in kelvin and [units] temperature becomes "K" (the log then shows kelvin);
    plain numbers keep their meaning (code units unless temperature = "K")."""
    if E0 is None:
        raise U.UnitError("temperatures with units need [units] energy_meV")
    k_per_code = float(E0) * U.MEV / U.KB
    plain_is_K = u.get("temperature", "code") == "K"
    f = lambda x: (U.to_code(x, "temperature", E0) * k_per_code if isinstance(x, str)
                   else (x if plain_is_K else x * k_per_code))
    out = f(spec) if not isinstance(spec, (list, dict)) else (
        [f(x) for x in spec] if isinstance(spec, list) else {**spec, "start": f(spec["start"]), "stop": f(spec["stop"])})
    u["temperature"] = "K"
    return out


def prepare(raw):
    """(cfg, notes): a checked copy of the input with units converted; notes are warnings (unknown keys,
    deprecated names).  Raises ConfigError with every problem found."""
    from .config import ConfigError
    cfg = copy.deepcopy(raw)
    notes = unknown_keys(cfg)
    for (tb, old), new in DEPRECATED.items():
        for where, name, t, tab in _walk(cfg):
            if name == tb and old in t:
                notes.append(f"{where}: '{old}' is now called '{new}' (the old name still works)")
                t.setdefault(new, t.pop(old))
    probs = type_problems(cfg)
    if not probs:
        convert_units(cfg, probs)
    if probs:
        raise ConfigError("\n  " + "\n  ".join(probs))
    return cfg, notes
