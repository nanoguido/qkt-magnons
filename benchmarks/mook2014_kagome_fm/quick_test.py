"""Quick checks of the Mook, Henk and Mertig (2014) benchmark (seconds), to be merged into tests/test_benchmarks.py."""
import importlib.util
import os

import numpy as np
import pytest

from qinetic import analysis as AN, config as C, QKTGrid
from qinetic.engines.kinetic import band_curvature, linear_MM

HERE = os.path.dirname(os.path.abspath(__file__))
ROT = np.radians(60.0)
MAP = 2 * np.array([[np.cos(ROT), -np.sin(ROT)], [np.sin(ROT), np.cos(ROT)]])   # k_paper = MAP k_pkg


def _reference():
    spec = importlib.util.spec_from_file_location("mook2014_reference", os.path.join(HERE, "reference.py"))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def _model(JN=4.0, D=1.0, JNN=0.0):
    """J1 = -J_N, J2 = -J_NN, D_pkg = -D, s = 1, no field (meV)."""
    c = C.load(os.path.join(HERE, "model.toml"))
    c["interaction"][0]["J"] = -JN
    c["interaction"][1]["J"] = -JNN
    c["interaction"][2]["D"] = -D
    return C.model_from_config(c)


def test_mook_hamiltonian_eqs_18_22():
    """Bands = Eqs. (18)-(22) + 4 (J_N + J_NN) s; Omega_pkg = -4 Omega_Eq.(11) (position gauge)."""
    ref = _reference()
    p = dict(s=1.0, JN=4.0, D=1.0, JNN=1.2)
    g = QKTGrid(_model(4.0, 1.0, 1.2), N=24, shift=0.37)
    kp = g.k.reshape(-1, 2) @ MAP.T
    E, Om = ref.bands_and_curvature(kp[:, 0], kp[:, 1], gauge="position", **p)
    assert np.abs(g.L.reshape(-1, 3) - E).max() < 1e-10
    assert np.abs(band_curvature(g).reshape(-1, 3) + 4 * Om).max() < 1e-10


def test_mook_phase_boundaries_and_chern():
    """Eq. (27): the K-point gap closes at J_NN/J_N = (1 -+ D/(sqrt3 J_N))/2; Fig. 3: C = (1, 0, -1)."""
    ref = _reference()
    for r in ref.boundary_K(0.25):
        m = _model(4.0, 1.0, 4.0 * r)
        E = np.linalg.eigvalsh(m["H"](np.linalg.solve(MAP, ref.K_POINT)[None, :]))[0]
        assert np.diff(E).min() < 1e-10
    assert np.allclose(AN.chern_numbers(QKTGrid(_model(), N=60, shift=0.37)), [1, 0, -1], atol=1e-6)


def test_mook_kappa_lim_fig7():
    """Eq. (34) at J_NN/J_N = 0.1, D/J_N = 1/4, J_N = 4 meV, s = 1: |kappa_lim| = 4.33e-11 W/K (Fig. 7);
    the package kappa (W/K) equals Eq. (12)."""
    ref = _reference()
    p = dict(s=1.0, JN=4.0, D=1.0, JNN=0.4)
    assert abs(ref.kappa_lim(N=60, **p)) == pytest.approx(4.33e-11, rel=2e-3)
    g = QKTGrid(_model(4.0, 1.0, 0.4), N=60, shift=0.5)
    T = 113.0
    ours = linear_MM(g, T * ref.K_TO_MEV)[0] * ref.KB * ref.MEV / ref.HBAR
    assert ours == pytest.approx(ref.kappa(T, N=60, **p), rel=1e-8)
