"""Quick checks of the virtual 2-omega experiment (small k grid, coarse scans, about 15 s):
pytest benchmarks/hirata2025_lockin_2omega/quick_test.py"""
import importlib.util
import os

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))


def _module(name):
    import sys
    sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
    spec = importlib.util.spec_from_file_location(f"hirata2025_{name}", os.path.join(HERE, name + ".py"))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def checks():
    run, cmp_ = _module("run"), _module("compare")
    return {c[0]: c for c in cmp_.checks_from(run.main(N=24, quick=True))}


def test_protocol_laws(checks):
    """Phase law, quadratic law, W/l^2 law, C3 trefoil, linear Hall bar and quasi-static regime (all checks of
    compare.py pass already on the quick run: they test the protocol, not the k-grid convergence)."""
    for name, value, crit, ok in checks.values():
        assert ok, f"{name}: {value} ({crit})"
