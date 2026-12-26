"""Quick checks of the Chern-Zhang-Kim benchmark (in-plane polarized K-Gamma-Gamma' honeycomb magnet), seconds;
for tests/test_benchmarks.py."""
import copy
import importlib.util
import os

import numpy as np
import pytest

from qinetic import analysis as AN, config as C, QKTGrid
from qinetic.config import kitaev_axes
from qinetic.engines.kinetic import band_curvature, linear_MM

HERE = os.path.dirname(os.path.abspath(__file__))
SET1 = (-1.0, 0.2, -0.02)
S = 0.5


def _reference():
    spec = importlib.util.spec_from_file_location("chern2021_reference", os.path.join(HERE, "reference.py"))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def _model(x, phi, K=-1.0, G=0.2, Gp=-0.02, sites=None, B=None, relax=False):
    """Polarized along the in-plane field h = x S|K| (cos phi, sin phi, 0) (crystal x = a, y = b)."""
    c = copy.deepcopy(C.load(os.path.join(HERE, "model.toml")))
    it = c["interaction"][0]; it["K"], it["Gamma"], it["Gamma_p"] = K, G, Gp
    n = [float(np.cos(phi)), float(np.sin(phi)), 0.0]
    c["field"]["B"] = [float(v) for v in (x * S * abs(K) * np.array(n) if B is None else B)]
    c["lattice"]["directions"] = [n, n]
    if relax:
        c["lattice"]["directions"] = [[1.0, 0.0, 0.3], [1.0, 0.0, 0.3]]; c["lattice"]["relax"] = True
    if sites is not None:
        c["lattice"] = {"a1": [np.sqrt(3), 0.0], "a2": [np.sqrt(3) / 2, 1.5], "sites": sites,
                        "directions": c["lattice"]["directions"]}
    return C.model_from_config(c)


def _kT(g, TK):
    T = TK / 80.0
    return linear_MM(g, T)[0] / T / (np.pi / 6)


def test_frame_matches_crystallographic_axes():
    """theta_z = 180: crystal x, y, z = their a = [11-2], b = [-110], c = [111] (Fig. 1)."""
    ref = _reference()
    ax = kitaev_axes(180.0)
    M = np.array([ax["x"], ax["y"], ax["z"]]).T
    assert np.abs(np.array([M @ ref.AX_A, M @ ref.AX_B, M @ ref.AX_C]) - np.eye(3)).max() < 1e-12


@pytest.mark.parametrize("x, phi", [(0.2, 0.0), (0.2, np.pi), (0.3, np.radians(17.0))])
def test_bands_and_curvature_vs_eq_S3(x, phi):
    ref = _reference()
    g = QKTGrid(_model(x, phi), N=24, shift=0.37)
    k = g.k.reshape(-1, 2)
    E, Om = ref.berry_kubo(k, *SET1, x, phi, S=S)
    L, O = g.L.reshape(-1, 4), band_curvature(g).reshape(-1, 4)
    assert np.abs(L[:, [1, 0]] - E).max() < 1e-10
    assert np.abs(O[:, [1, 0]] - Om).max() < 1e-6


def test_chern_numbers_field_along_a():
    """Their text: field along +-a, lower band C = -+1, upper +-1."""
    for phi, lower in ((0.0, -1), (np.pi, 1)):
        ch = AN.chern_numbers(QKTGrid(_model(0.2, phi), N=60, shift=0.5))
        assert ch[1] == pytest.approx(lower, abs=1e-3) and ch[0] == pytest.approx(-lower, abs=1e-3)


def test_theorems_and_sign():
    """Theorem 1 (kappa(-a) = -kappa(+a)), Theorem 2 (kappa(b) = 0), kappa(+a) > 0 (Fig. 2a)."""
    TK = 10.0
    kp = _kT(QKTGrid(_model(0.2, 0.0), N=48, shift=0.5), TK)
    km = _kT(QKTGrid(_model(0.2, np.pi), N=48, shift=0.5), TK)
    kb = _kT(QKTGrid(_model(0.3, np.pi / 2), N=48, shift=0.5), TK)
    assert kp > 0.1 and abs(kp + km) < 1e-10 * abs(kp) and abs(kb) < 1e-3 * abs(kp)


def test_in_plane_angle_rules():
    """C3, field reversal and C2(b): kappa(phi + 60) = -kappa(phi), zero along the bonds (phi = 30 deg)."""
    k = {p: _kT(QKTGrid(_model(0.3, np.radians(p)), N=48, shift=0.5), 10.0) for p in (0, 30, 60, 120, 300)}
    assert abs(k[60] + k[0]) < 2e-3 * abs(k[0]) and abs(k[120] - k[0]) < 2e-3 * abs(k[0])
    assert abs(k[300] + k[0]) < 2e-3 * abs(k[0]) and abs(k[30]) < 2e-3 * abs(k[0])


def test_unit_cell_independence():
    """Physical phases: kappa does not depend on the cell; the cell phases of Eq. (S3) do."""
    ref = _reference()
    v = [_kT(QKTGrid(_model(0.2, 0.0, sites=s), N=36, shift=0.5), 10.0)
         for s in ([[0.0, 0.0], [0.0, -1.0]], [[0.0, 0.0], [np.sqrt(3) / 2, 0.5]])]
    assert abs(v[0] - v[1]) < 1e-12
    T = 10.0 / 80.0
    rc, rx = (ref.kappa2d(T, *SET1, 0.2, 0.0, N=48, gauge=gg)[0] for gg in ("cell", "cell_x"))
    assert abs(rc / rx - 1) > 0.1


def test_package_vs_reference_kappa():
    ref = _reference()
    TK = 12.0
    ours = _kT(QKTGrid(_model(0.2, 0.0), N=60, shift=0.5), TK)
    theirs = ref.kappa2d(TK / 80.0, *SET1, 0.2, 0.0, N=60)[0] / (TK / 80.0) / (np.pi / 6)
    assert ours == pytest.approx(theirs, rel=1e-2)


def test_literal_eq_S3_reproduces_fig2a():
    """Eq. (S3) as printed (cell phases, Zeeman entry h) against the digitized Fig. 2(a)."""
    ref = _reference()
    T = ref.FIG2A_T / 80.0
    lit = ref.kappa2d_literal(T, *SET1, 0.2, 0.0, N=60) / T / (np.pi / 6)
    assert np.abs(lit - ref.FIG2A).max() < 0.01


def test_relaxed_canting_table_I():
    """PRB 103, 174402, Table I: field tilted 60 deg from c towards a, g = 1, h/S|K| = 0.1."""
    ref = _reference()
    x = ref.TABLE_I[0, 0]
    B = x * S * np.array([np.sin(np.pi / 3), 0.0, np.cos(np.pi / 3)])
    m = _model(x, 0.0, B=B, relax=True)
    assert np.abs(np.asarray(m["directions"])[0] - ref.TABLE_I[0, 1:]).max() < 2e-6
