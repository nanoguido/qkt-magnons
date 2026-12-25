"""Quick checks of the virtual edge-accumulation experiment (about 2 s):
pytest benchmarks/zhang2021_edge_accumulation/quick_test.py"""
import importlib.util
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))


def _module(name):
    sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
    spec = importlib.util.spec_from_file_location(f"zhang2021_{name}", os.path.join(HERE, name + ".py"))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def checks():
    run, cmp_ = _module("run"), _module("compare")
    return cmp_.checks_from(run.main(N=40, quick=True))


def test_zhang_cheng_formulas_and_estimate(checks):
    """Eq. (5) (w and d scans, four (eta_m, eta_e)), its ballistic and diffusive limits, Eq. (8), the maximum of
    V(d) near lambda_e, and the edge-density estimate of the text; MnPS3 values are reported only."""
    for name, value, crit, ok in checks:
        assert ok, f"{name}: {value} ({crit})"


def test_mnps3_sign_change(checks):
    """The engine's spin Nernst coefficient of the MnPS3 model changes sign once between 3 and 75 K (coarse grid)."""
    rows = [c for c in checks if "sign change" in c[0]]
    assert rows and all(len(c[1]) == 1 and 10.0 < c[1][0] < 40.0 for c in rows)
