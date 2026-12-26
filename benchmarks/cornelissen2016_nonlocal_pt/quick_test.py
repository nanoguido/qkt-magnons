"""Quick checks of the Cornelissen et al. (2016) nonlocal benchmark (seconds): statements of the text, closed
1D limits, decay length of the lateral model, Onsager reciprocity, engine against the 2D quadratic band."""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import reference as REF  # noqa: E402
from qinetic import config as C, QKTGrid, responses as R  # noqa: E402
from qinetic.experiments import nonlocal_pt as NL  # noqa: E402

YIG = NL.MagnonChannel(sigma_m=REF.SIGMA_M, lambda_m=REF.LAMBDA_M, T=REF.T0)


def _pt(geom, **kw):
    g = REF.GEOMETRY[geom]
    return NL.PtContact(width=g["width"], thickness=g["thickness"], g_s=REF.G_S, **kw)


def test_text_statements():
    B = _pt("B")
    assert B.accumulation(B.current_density(REF.CURRENT)) == pytest.approx(REF.MU_S_B, rel=0.01)
    assert REF.g_s_eq17() / REF.G_MIX == pytest.approx(REF.GS_OVER_GMIX, abs=0.005)
    assert REF.smr(REF.G_MIX) == pytest.approx(REF.SMR, rel=0.03)
    assert REF.eta_s_circuit(0.0, 140e-9, 13.5e-9) == pytest.approx(REF.ETA_S_SATURATION, rel=0.15)
    assert NL.cpbdw_spin_conductance(REF.G_MIX, REF.S_CELL, REF.A_YIG, REF.J_S, REF.T0) == pytest.approx(
        REF.g_s_eq17(), rel=1e-12)


def test_closed_1d_forms():
    """Eqs. 15 and 17 of the paper are the limits of the 1D network with the Pt spin conductance sigma_e / l_s."""
    p = NL.PtContact(thickness=100e-9, spin_factor=1.0, g_s=1e25)
    assert NL.nonlocal_1d(p, p, YIG, 5e-6)["eta"] == pytest.approx(REF.eta_transparent(5e-6, 100e-9), rel=1e-3)
    p = NL.PtContact(thickness=100e-9, spin_factor=1.0, g_s=1e6)
    ch = NL.with_(YIG, lambda_m=1e-9)
    assert NL.nonlocal_1d(p, p, ch, 3e-9)["eta"] == pytest.approx(
        REF.eta_opaque(3e-9, 100e-9, gs=1e6, lm=1e-9), rel=1e-6)


def test_lateral_decay_length_and_onsager():
    p = _pt("B")
    from scipy.optimize import curve_fit
    d = np.array([3e-6, 10e-6, 20e-6, 30e-6, 40e-6])
    Rn = np.array([NL.lateral_nonlocal(p, p, YIG, x, 210e-9).R for x in d])
    f = lambda x, Cc, lam: -NL.nat_phys_2015_form(x, Cc, lam)          # fit function of Nat. Phys. 2015
    (Cc, lam), _ = curve_fit(f, d, Rn, p0=(Rn[0] * 5e-6, 1e-5))
    assert lam == pytest.approx(REF.LAMBDA_M, rel=0.03)
    A, B = _pt("A"), _pt("B")
    assert NL.lateral_nonlocal(A, B, YIG, 4e-6, 200e-9).R == pytest.approx(
        NL.lateral_nonlocal(B, A, YIG, 4e-6, 200e-9).R, rel=1e-9)


def test_engine_stand_in_quadratic_band():
    """The model.toml layer at T << J S: engine number conductivity = (T/2pi)(-ln(1 - exp(-Delta/T))) per tau."""
    m = C.model_from_config(C.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "model.toml")))
    g = QKTGrid(m, N=120, shift=0.5)
    T, D = 0.15, 0.0862
    sig = R.linear(g, T, "spin", "zeeman")["drude_xx"] / g.cell_area
    assert sig == pytest.approx(T / (2 * np.pi) * (-math.log(1 - math.exp(-D / T))), rel=0.02)
