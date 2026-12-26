"""Quick checks of the Fujiwara-Kitamura-Morimoto benchmark (seconds):
pytest benchmarks/fujiwara2023_magnon_spin_shift_current/quick_test.py"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import reference as REF  # noqa: E402
import run  # noqa: E402
from qinetic import QKTGrid  # noqa: E402

OM = np.array([0.4, 1.0, 1.6, 1.9])


def _J(N=120, gamma=0.05, pol=(1.0, 0.0), **kw):
    m, _ = run.model(**kw)
    g = QKTGrid(m, N=N, shift=0.5)
    return np.array([run.photo(g, w, gamma, pol) for w in OM])


def test_package_equals_eq19_on_the_same_k_points():
    """optics.photocurrent with the exchange-striction vertex = Eq. (19) of the paper (second-order damping equal
    to the first-order one), sign and normalization included; no injection part for linear light."""
    for gm in (0.05, 0.02):
        J = _J(N=120, gamma=gm)
        ref = REF.eq19(OM, gm, delta2=gm, Nk=120)
        assert np.max(np.abs(J[:, 0] / ref - 1)) < 1e-9
        assert np.max(np.abs(J[:, 1])) < 1e-10 * np.max(np.abs(J[:, 0]))
        assert np.max(np.abs(J[:, 4])) < 1e-12


def test_reference_clean_limit():
    """Eq. (19) -> Eq. (33) as delta -> 0 (linear extrapolation), and Eq. (23) with a narrow Lorentzian -> Eq. (33)."""
    w = np.array([0.4, 1.0, 1.6])
    a, b = REF.eq19(w, 0.002, delta2=0.002, Nk=100000), REF.eq19(w, 0.001, delta2=0.001, Nk=100000)
    assert np.max(np.abs((2 * b - a) / REF.eq33(w) - 1)) < 1e-2
    assert np.max(np.abs(REF.eq23_lorentz(w, 1e-3, Nk=100000) / REF.eq33(w) - 1)) < 3e-3


def test_selection_rules():
    b = _J(N=60)[:, 0]; s = np.max(np.abs(b))
    assert np.max(np.abs(_J(N=60, dJ=-0.2, dP=-0.1)[:, 0] + b)) < 1e-10 * s       # inversion: odd
    assert np.max(np.abs(_J(N=60, dJ=0.0, dP=0.0)[:, 0])) < 1e-10 * s              # centrosymmetric chain and vertex
    assert np.max(np.abs(_J(N=60, dP=0.2)[:, 0])) < 1e-10 * s                      # Pi ~ J: vertex commutes with H
    assert np.max(np.abs(_J(N=60, pol=(0.0, 1.0)))) == 0                           # no Pi_y bonds


def test_off_resonant_term_is_linear_in_damping():
    """dJ = 0 with dPi != 0: Eq. (33) vanishes (no shift current in the clean limit) but the vertex alone breaks
    inversion, and Eq. (19) keeps an off-resonant term proportional to the damping; the package has the same term."""
    w = OM[:3]
    a = _J(N=200, gamma=0.04, dJ=0.0)[:3, 0]
    b = _J(N=200, gamma=0.02, dJ=0.0)[:3, 0]
    assert np.max(np.abs(b / REF.eq19(w, 0.02, delta2=0.02, par=dict(dJ=0.0), Nk=200) - 1)) < 1e-9
    assert np.all(np.abs(a / b - 2) < 0.2)
    assert np.all(REF.eq33(w, dict(dJ=0.0)) == 0)
