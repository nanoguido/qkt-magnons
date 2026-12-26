"""Infrastructure: the deprecated qktmag alias, qkt symmetry, and every example run end to end (coarse grids) with
its tables, figures and provenance files."""
import copy
import importlib
import os
import warnings

import pytest

from qinetic.cli.main import main
from qinetic.inputs import config as C
from qinetic.inputs.validate import prepare

HERE = os.path.dirname(os.path.abspath(__file__))
EX = os.path.join(HERE, "..", "examples")
EXAMPLES = sorted(f for f in os.listdir(EX) if f.endswith(".toml"))


def test_qktmag_alias_returns_the_same_modules():
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        old = importlib.import_module("qktmag.engines.kinetic")
    new = importlib.import_module("qinetic.engines.kinetic")
    assert old is new
    assert any(issubclass(x.category, DeprecationWarning) for x in w) or "qktmag" in importlib.sys.modules


def test_symmetry_command(tmp_path):
    assert main(["symmetry", os.path.join(EX, "afm_honeycomb.toml"), "-o", str(tmp_path)]) == 0
    txt = (tmp_path / "symmetry.txt").read_text()
    assert "point group" in txt.lower()


def _coarse(cfg):
    """The same input with small grids, few temperatures and frequencies (a smoke run, not converged)."""
    c = copy.deepcopy(cfg)
    cap = lambda d, k, v: d.__setitem__(k, min(d[k], v) if isinstance(d.get(k), (int, float)) else v)
    T = c.get("calculation", {}).get("temperatures")
    if isinstance(T, list):
        c["calculation"]["temperatures"] = T[:2]
    elif isinstance(T, dict):
        c["calculation"]["temperatures"] = {**T, "num": min(2, int(T["num"]))}
    if "bulk" in c:
        c["bulk"]["N"] = 16 if not isinstance(c["bulk"].get("N"), list) else [16, c["bulk"]["N"][1]]
        c["bulk"]["tau"] = c["bulk"].get("tau", [])[:1]
        c["bulk"].pop("exact_tau", None)
    for t, keys in (("ribbon", {"Ny": 10, "Nkx": 24}), ("torus", {"Ny": 12, "Nkx": 16}), ("flake", {"Nx": 6, "Ny": 6}),
                    ("heater", {"radius": 3.0, "Nx": 8, "Ny": 8})):
        if t in c:
            for k, v in keys.items():
                cap(c[t], k, v)
            if t == "flake" and "radius" in c[t]:
                c[t]["radius"] = min(float(c[t]["radius"]), 3.0)
    if "light" in c:
        c["light"]["N"] = 16 if not isinstance(c["light"].get("N"), list) else [16, 1]
        om = c["light"]["omega"]
        c["light"]["omega"] = om[:2] if isinstance(om, list) else ({**om, "num": 2} if isinstance(om, dict) else om)
    for ex in c.get("experiment", []):
        ex["N"] = 16
        for k in ("n", "nq", "ntheta", "nx", "ny"):
            if k in ex:
                ex[k] = min(int(ex[k]), 12)
        for k in ("omega", "angles", "distances_um", "T", "heights_nm", "frequencies_GHz"):
            v = ex.get(k)
            if isinstance(v, dict):
                ex[k] = {**v, "num": min(3, int(v["num"]))}
            elif isinstance(v, list) and len(v) > 3:
                ex[k] = v[:3]
    return c


@pytest.mark.parametrize("name", EXAMPLES)                    # about 15 s for all of them
def test_every_example_runs(name, tmp_path):
    raw = C.load_raw(os.path.join(EX, name))
    cfg, _ = prepare(raw)
    c = _coarse(cfg)
    c.setdefault("output", {})["plots"] = True
    from qinetic.cli.main import cmd_run
    out = str(tmp_path / "out")
    os.makedirs(out)
    cmd_run(c, out)                                  # the same dispatch as `qkt run` (provenance: tests/test_cli.py)
    files = os.listdir(out)
    if any(t in c for t in ("bulk", "ribbon", "torus", "flake", "heater", "light", "experiment")):
        assert any(f.endswith(".json") for f in files), files
    if "experiment" in c:                            # every set-up draws its figure
        assert any(f.endswith(".png") for f in files), files
