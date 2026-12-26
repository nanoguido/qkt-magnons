"""Quick versions of the benchmark cases (benchmarks/): exact checks and small grids.  The converged runs are in
benchmarks/<case>/run.py (cluster)."""
import importlib.util
import os

import numpy as np
import pytest

from qinetic import config as C, QKTGrid, responses as R
from qinetic.engines.kinetic import band_curvature

BENCH = os.path.join(os.path.dirname(__file__), "..", "benchmarks")


def _module(case, name):
    path = os.path.join(BENCH, case, name + ".py")
    spec = importlib.util.spec_from_file_location(f"{case}_{name}", path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def zk():
    return _module("zyuzin2016_spin_nernst", "reference")


def _zk_model(D):
    c = C.load(os.path.join(BENCH, "zyuzin2016_spin_nernst", "model.toml"))
    c["interaction"][1]["D"] = D
    return C.model_from_config(c)


def test_zyuzin_bands_and_curvature(zk):
    """Eqs. (13) and (16) of Zyuzin and Kovalev, to machine precision (k_theirs = sqrt3 R(150 deg) k_ours)."""
    g = QKTGrid(_zk_model(0.1), N=30, shift=0.37)
    th = np.radians(150.0)
    M = np.sqrt(3) * np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    kt = g.k.reshape(-1, 2) @ M.T
    Ep, Em = zk.bands(kt[:, 0], kt[:, 1], 0.1)
    L = g.L.reshape(-1, 2)
    assert np.abs(L[:, 0] - Ep).max() < 1e-10 and np.abs(-L[:, 1] - Em).max() < 1e-10
    Om = band_curvature(g).reshape(-1, 2)
    assert np.abs(Om[:, 0] - 3 * zk.omega(kt[:, 0], kt[:, 1])).max() < 1e-10


def test_zyuzin_spin_nernst_counting(zk):
    """alpha^s = Eq. (15)/2: their sum over the two Nambu blocks counts every magnon twice."""
    T, D, N = 0.5, 0.1, 90
    g = QKTGrid(_zk_model(D), N=N, shift=0.5)
    ours = R.linear(g, T, "spin", "gradient")["hall"] / g.cell_area
    assert ours / (zk.alpha_s(T, D, N) / 2) == pytest.approx(1.0, abs=2e-3)


def test_cheng_spectrum():
    """Eq. (6) of Cheng, Okamoto and Xiao (J1-D2-K model, MnPS3 values), to machine precision."""
    run = _module("cheng2016_spin_nernst", "run")
    assert run.spectrum_check() < 1e-10


@pytest.mark.parametrize("case,obs", [("owerre2016_honeycomb_fm", "heat"), ("zyuzin2016_spin_nernst", "spin")])
def test_transport_hall_low_temperature(case, obs):
    """The transport Hall coefficient (local + dM/dT) equals the Matsumoto-Murakami formula far below the gap,
    where the two terms cancel to many digits (dM/dT is analytic; a finite difference in T fails there)."""
    from qinetic.engines.kinetic import linear_MM
    g = QKTGrid(C.model_from_config(C.load(os.path.join(BENCH, case, "model.toml"))), N=60, shift=0.5)
    for T in (1.0, 0.1, 0.03):
        h = R.linear(g, T, obs, "gradient")["hall"]
        k, a = linear_MM(g, T)
        ref = (k if obs == "heat" else a) * g.cell_area
        assert h == pytest.approx(ref, rel=1e-6)


QUICK = sorted(d for d in os.listdir(BENCH) if os.path.isfile(os.path.join(BENCH, d, "quick_test.py")))
_SLOW_QUICK = {"hirata2025_lockin_2omega", "fujiwara2023_magnon_spin_shift_current"}       # > 15 s each
QUICK = [pytest.param(c, marks=pytest.mark.slow) if c in _SLOW_QUICK else c for c in QUICK]


@pytest.mark.parametrize("case", QUICK)
def test_benchmark_quick_checks(case):
    """Each case keeps its own quick_test.py (files with the same name and sibling modules reference.py, run.py):
    run every one in its own interpreter so that the modules of different cases do not mix."""
    import subprocess
    import sys
    env = dict(os.environ, PYTHONPATH=os.path.join(BENCH, "..", "src") + os.pathsep + os.environ.get("PYTHONPATH", ""))
    out = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                          os.path.join(BENCH, case, "quick_test.py")], capture_output=True, text=True, env=env)
    assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-2000:]


def test_tau1_magnetization_kondo_akagi():
    """second_order(..., tau1_magnetization=True): the tau^1 spin coefficient with the curl of the Drude
    magnetization removed equals Eq. (10) of Kondo and Akagi (reference implementation of the benchmark)."""
    run = _module("kondo2022_nonlinear_spin_nernst", "run")
    ref = _module("kondo2022_nonlinear_spin_nernst", "reference")
    J1, T, N = 0.5, 0.1, 60
    m, _ = run.model(J1)
    g = QKTGrid(m, N=N, shift=0.5)
    a1 = R.second_order(g, T, "spin", tau1_magnetization=True)[1]
    raw = R.second_order(g, T, "spin", tau1_magnetization=False)[1]
    corr, _, _ = run.transport_correction(g, T)
    assert a1[1, 0, 0] == pytest.approx(raw[1, 0, 0] + corr, rel=1e-10)
    assert np.allclose(a1 - raw, R.tau1_magnetization_tensor(g, T, "spin"))


@pytest.mark.parametrize("path", [os.path.join(BENCH, "owerre2016_honeycomb_fm", "model.toml"),
                                  os.path.join(BENCH, "..", "examples", "afm_honeycomb.toml")])
def test_field_gradient_drive_onsager(path):
    """Drive 'zeeman' (field gradient): the transport heat Hall coefficient equals T alpha^spin_xy (Onsager), and
    the spin Hall coefficient is the anomalous velocity of a charge q in the force -q grad B: sum rho Omega q^2.
    Gapped models: near a gapless Goldstone point the k derivatives of the density matrix need finer grids."""
    from qinetic.engines.responses import geometry
    from qinetic.engines.statistics import bose
    g = QKTGrid(C.model_from_config(C.load(path)), N=60, shift=0.5)
    for T in (0.3, 1.0):
        sQ = R.linear(g, T, "heat", "zeeman")["hall"]
        a_s = R.linear(g, T, "spin", "gradient")["hall"]
        assert sQ == pytest.approx(T * a_s, rel=3e-4, abs=1e-12)          # k-grid error ~ N^-4
        L, Om, _ = geometry(g)
        q = -np.real(np.diagonal(g.to_qp(np.broadcast_to(g.Q, g.K.shape).astype(complex)), axis1=-2, axis2=-1))
        ref = -np.sum(np.sign(L) * bose(np.abs(L), T) * Om.sum(-1) * q ** 2) * g.meas * g.nambu * g.cell_area
        assert R.linear(g, T, "spin", "zeeman")["hall"] == pytest.approx(ref, rel=1e-4, abs=1e-12)


def test_light_couplings_match_the_benchmark_vertices():
    """optics.set_zeeman_light and set_striction_light reproduce the vertices built by hand in the Ishizuka-Sato and
    Fujiwara et al. benchmarks (same photocurrent), and gamma2 = gamma is the default."""
    from qinetic.engines import optics as O
    ish = _module("ishizuka2019_magnon_shift_current", "run")
    m_ref, c = ish.model()
    m_new = O.set_zeeman_light(C.model_from_config(c), [1.0, 0.5])
    a = O.photocurrent(QKTGrid(m_ref, N=(40, 1), shift=0.5), 1.2, (1, 0), 0.05, 0.05, split=False)
    b = O.photocurrent(QKTGrid(m_new, N=(40, 1), shift=0.5), 1.2, (1, 0), 0.05, 0.05, split=False)
    assert np.all(np.isfinite(a))
    assert np.allclose(a, b, rtol=1e-10, atol=1e-14)
    fuj = _module("fujiwara2023_magnon_spin_shift_current", "run")
    m_ref, c = fuj.model()
    strict = [dict(t) for t in c["interaction"]]
    strict[0]["J"], strict[1]["J"] = 1.0 - 0.1, 1.0 + 0.1
    m_new = C.set_striction_light(C.model_from_config(c), c, strict)
    ga, gb = QKTGrid(m_ref, N=(40, 1), shift=0.5), QKTGrid(m_new, N=(40, 1), shift=0.5)
    a = O.photocurrent(ga, 1.0, (1, 0), 0.05, 0.05, split=False)
    b = O.photocurrent(gb, 1.0, (1, 0), 0.05, 0.05, split=False)
    assert np.allclose(a, b, rtol=1e-10, atol=1e-14)
    assert np.allclose(O.photocurrent(gb, 1.0, (1, 0), 0.05, 0.05, split=False, gamma2=0.05), b)


def test_rectangular_grid_for_a_chain():
    """QKTGrid(N=(N1, N2)): a chain with no couplings along a2 gives the same response on an N x 1 grid as on N x N."""
    from qinetic.engines import optics as O
    c = C.load(os.path.join(BENCH, "..", "examples", "afm_chain_zeeman_light.toml"))
    m = O.set_zeeman_light(C.model_from_config(c), [1.0, 0.5])
    a = O.photocurrent(QKTGrid(m, N=60, shift=0.5), 1.2, (1, 0), 1e-3, 0.04, split=False)
    b = O.photocurrent(QKTGrid(m, N=(60, 1), shift=0.5), 1.2, (1, 0), 1e-3, 0.04, split=False)
    assert np.allclose(a, b, rtol=1e-12, atol=1e-15)
    g1, g2 = QKTGrid(m, N=60, shift=0.5), QKTGrid(m, N=(60, 1), shift=0.5)
    assert R.linear(g1, 0.5, "heat")["drude_xx"] == pytest.approx(R.linear(g2, 0.5, "heat")["drude_xx"], rel=1e-10)
