"""Quick checks of the Ishizuka-Sato benchmark (seconds):  pytest benchmarks/ishizuka2019_magnon_shift_current/quick_test.py"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import reference as REF  # noqa: E402
import run  # noqa: E402
from qinetic import QKTGrid  # noqa: E402

OM = np.array([0.6, 1.5, 3.0, 3.6])


def _J(N=120, gamma=0.1, **kw):
    m, _ = run.model(**kw)
    g = QKTGrid(m, N=N, shift=0.5)
    return np.array([run.photo(g, w, gamma) for w in OM])


def test_reading_of_the_paper():
    """Eq. 25 with its misprints fixed is Eq. 10 with Eq. 24 as printed; the corrected current element is the
    Bogoliubov transform of -dH/dk; both closed forms reach the magnitudes of Eqs. 28-29 at the edges."""
    w1, w2 = REF.omega_c()
    w = np.linspace(w1 + 1e-3, w2 - 1e-3, 200)
    a, b = REF.eq25_misprints_fixed(w), REF.sigma_clean(w, printed=True)
    assert np.max(np.abs(a - b)) < 1e-10 * np.max(np.abs(b))
    assert np.max(np.abs(REF.sigma_corrected(w) - REF.sigma_clean(w, printed=False))) < 1e-10
    e = REF.current_check(np.linspace(-3, 3, 31))
    assert e["diag"] < 1e-8 and e["offdiag_corrected"] < 1e-8 and e["offdiag_printed"] > 0.1
    dw = 1e-6
    assert abs(abs(REF.sigma_corrected(w1 + dw)[0] / REF.eq28(w1 + dw)) - 1) < 1e-4
    assert abs(abs(REF.sigma_corrected(w2 - dw)[0] / REF.eq29(w2 - dw)) - 1) < 1e-4


def test_package_equals_4pi_eq10_on_the_same_k_points():
    J = _J(N=120, gamma=0.1)
    ref = REF.dc_current(REF.sigma_eq10(OM, 0.1, printed=False, Nk=120))
    assert np.max(np.abs(J[:, 0] / ref - 1)) < 1e-10
    assert np.max(np.abs(J[:, 1])) < 1e-9 * np.max(np.abs(J[:, 0]))       # no injection
    assert np.all(J[:, 3] == 0)                                             # no vertex part
    assert np.all(J[:, 0] > 0)                                              # no sign change (corrected theory)


def test_selection_rules():
    b = _J(N=60)[:, 0]; s = np.max(np.abs(b))
    assert np.max(np.abs(_J(N=60, delta=-0.25)[:, 0] + b)) < 1e-10 * s
    assert np.max(np.abs(_J(N=60, gA=0.75, gB=0.75)[:, 0])) < 1e-10 * s
    assert np.max(np.abs(_J(N=60, gA=0.5, gB=1.0)[:, 0] - b)) < 1e-10 * s
    assert np.max(np.abs(_J(N=60, Ds=0.05)[:, 0] - b)) < 1e-10 * s
