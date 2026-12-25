"""Quick checks of the Kondo-Akagi benchmark (small grids, a few seconds):  pytest benchmarks/kondo2022_nonlinear_spin_nernst/quick_test.py"""
import importlib.util
import os

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))


def _module(name):
    spec = importlib.util.spec_from_file_location(f"kondo2022_{name}", os.path.join(HERE, name + ".py"))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def run():
    return _module("run")


@pytest.fixture(scope="module")
def ref():
    return _module("reference")


def test_curvature_closed_form(ref):
    """The closed form of Omega_up equals the definition below Eq. (10) (numerical eigenvector, finite differences)."""
    for k in [(0.3, 0.7), (1.1, -0.4), (-2.0, 1.3)]:
        for J1 in (0.5, 1.5):
            a, b = ref.omega_up(*k, J1, 1.0, 0.01), ref.omega_up_definition(*k, J1, 1.0, 0.01)
            assert abs(a - b) < 1e-8 * max(1.0, abs(a))


def test_reference_reproduces_figures(ref):
    """Eq. (10) as implemented reproduces Fig. 3 (minimum about -0.18 near J1 S = 0.1, +0.03 at 1.5, zero at J1 = J2)
    and Fig. 5(b) (I2 about 0.165 at 20 K and 0.056 at 100 K); the literal and integrated-by-parts forms agree."""
    assert ref.C_fig3(0.1, 0.1, N=200) == pytest.approx(-0.180, abs=0.01)
    assert ref.C_fig3(0.1, 1.5, N=200) == pytest.approx(0.03, abs=0.005)
    assert abs(ref.C_fig3(0.1, 1.0, N=200)) < 1e-10
    lit, par = ref.C_fig3(0.1, 0.5, N=200), ref.C_fig3(0.1, 0.5, N=200, form="parts")
    assert lit == pytest.approx(par, rel=1e-7)
    kB, S = 0.08617333262, 2.5
    I2 = lambda TK: ref.C_fig3(kB * TK, 2.0 * S, 1.54 * S, 0.0086, N=200) / TK
    assert I2(20) == pytest.approx(0.165, abs=0.005) and I2(100) == pytest.approx(0.056, abs=0.003)


def test_bands_and_curvature(run):
    for J1 in (0.5, 1.5):
        band, curv, cmax = run.band_check(J1, N=30)
        assert band < 1e-12 and curv < 1e-10 * cmax


def test_tau1_transport_equals_eq10(run, ref):
    """alpha^(1)_{y;xx} + d_T G = Eq. (10) at the same k grid (machine precision); the raw package coefficient is the
    local current and differs; the Drude and intrinsic spin terms vanish (PT and spin symmetry)."""
    N = 60
    for J1, T in [(0.5, 0.1), (1.5, 0.3)]:
        r = run.tau1_spin(J1, T, N)
        ours = run.to_C(r["a1"][1, 0, 0] + r["corr"], r["A"], T)
        theirs = ref.C_fig3(T, J1, 1.0, 0.01, N=N, form="parts")
        assert ours == pytest.approx(theirs, rel=1e-9)
        assert run.to_C(r["d_berry"], r["A"], T) == pytest.approx(theirs, rel=1e-9)
        assert r["a1"][1, 0, 0] == pytest.approx(-r["d_self"], rel=1e-6)        # raw = local = -d_T G_self
        assert r["a2max"] < 1e-12 and r["a0max"] < 1e-12


def test_symmetry_zeros_and_structure(run):
    """C3 (J1 = J2) and isolated dimers (J1 = 0) give zero; BCD vector structure; odd under Neel reversal;
    the vector rotates with the strong bond."""
    N, T = 40, 0.3
    a = run.tau1_spin(0.5, T, N)["a1"]
    # J1 = J2: the k grid itself breaks C3, so the residual is the grid error (~1e-6 of the strained value at N = 40)
    assert np.abs(run.tau1_spin(1.0, T, N)["a1"]).max() < 1e-5 * np.abs(a).max()
    assert np.abs(run.tau1_spin(0.0, T, N)["a1"]).max() < 1e-12
    assert abs(a[1, 1, 1]) < 1e-12 and abs(a[0, 0, 0]) < 1e-12 and a[0, 0, 1] == pytest.approx(-a[1, 0, 0] / 2, rel=1e-6)
    b = run.tau1_spin(0.5, T, N, spins=(1, -1))["a1"]
    assert np.allclose(b, -a, atol=1e-12)
    lam = {}
    for key in run.BONDS:
        t = run.tau1_spin(0.5, T, N, strong=key)["a1"]
        lam[key] = np.array([-t[1, 0, 0], t[0, 1, 1]])
    ang = {k: np.degrees(np.arctan2(v[1], v[0])) for k, v in lam.items()}
    rot = lambda d: (d + 180) % 360 - 180
    assert abs(rot(ang["oblique+"] - ang["vertical"]) + 120) < 1e-3 or abs(rot(ang["oblique+"] - ang["vertical"]) - 120) < 1e-3
    assert np.linalg.norm(lam["oblique+"]) == pytest.approx(np.linalg.norm(lam["vertical"]), rel=1e-6)
    assert np.linalg.norm(lam["oblique-"]) == pytest.approx(np.linalg.norm(lam["vertical"]), rel=1e-6)
