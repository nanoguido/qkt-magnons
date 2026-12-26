"""Quick checks of the LSSE benchmark (seconds): Eq. 30 and its limits, sign reversal with M, AFM symmetry."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import reference as REF  # noqa: E402
from qinetic.experiments import nonlocal_pt as NL, spin_seebeck as SS  # noqa: E402

MEV = 1.602176634e-22
PT = NL.PtContact(thickness=REF.T_PT, sigma_e=REF.SIGMA_PT, theta=REF.THETA, lambda_s=REF.LAMBDA_S, g_s=REF.G_S)
YIG = NL.MagnonChannel(sigma_m=REF.SIGMA_M, lambda_m=REF.LAMBDA_M, L=REF.L_table(), T=REF.T0)


def test_eq30_and_limits():
    k = np.tanh(REF.T_PT / (2 * REF.LAMBDA_S))
    for x in (0.01, 0.3, 1.0, 3.0, 10.0):
        d = x * REF.LAMBDA_M
        assert SS.lsse_1d(d, YIG, PT)["sigma_sse"] == pytest.approx(k * REF.sigma_sse(d), rel=1e-6)
        assert SS.sigma_sse_closed_form(d, YIG, PT) == pytest.approx(REF.sigma_sse(d), rel=1e-12)
    sat = SS.lsse_1d(50 * REF.LAMBDA_M, YIG, PT)["sigma_sse"]
    assert REF.SATURATION_RANGE[0] < sat < REF.SATURATION_RANGE[1]
    assert sat == pytest.approx(k * REF.sigma_sse_transparent(), rel=0.02)
    po = NL.with_(PT, g_s=1e8)
    assert SS.lsse_1d(50 * REF.LAMBDA_M, YIG, po)["sigma_sse"] == pytest.approx(
        k * REF.sigma_sse_opaque(gs=1e8), rel=0.01)


def test_L_table_matches_module():
    assert NL.parabolic_coefficients(REF.J_S, REF.T0, REF.TAU)["L"] == pytest.approx(REF.L_table(), rel=1e-8)   # hbar rounded in reference.py


def _sq_fm(s):
    return {"model": {"name": "FM", "S": 1.0},
            "lattice": {"a1": [1.0, 0.0], "a2": [0.0, 1.0], "sites": [[0.0, 0.0]], "spins": [s]},
            "interaction": [{"type": "heisenberg", "J": -1.0, "shell": 1}], "field": {"Bz": 0.05 * s}}


def test_fm_sign_reversal_engine():
    T = 0.3 * MEV / 1.380649e-23
    r = [SS.lsse_from_engine(SS.build_grid(_sq_fm(s), N=40), [T], 1e-13, 1e-6, PT, energy_unit=MEV,
                             length_unit=5e-10, layer_spacing=5e-10, lambda_m=1e-6)["sigma_sse"][0] for s in (1, -1)]
    assert r[0] == pytest.approx(-r[1], rel=1e-10) and r[0] != 0


def test_afm_odd_in_field():
    """Easy-axis honeycomb AFM (nearest-neighbour exchange only, fast): L(-B) = -L(B), L(0) = 0."""
    cfg = {"model": {"name": "AFM", "S": 1.0, "quantum_anisotropy": False},
           "lattice": {"type": "honeycomb", "spins": [1, -1]},
           "interaction": [{"type": "heisenberg", "J": 1.0, "shell": 1}],
           "anisotropy": [{"K": -0.05, "axis": [0, 0, 1]}], "field": {"Bz": 0.0}}
    out = SS.field_sweep(cfg, [-0.2, 0.0, 0.2], 0.5 * MEV / 1.380649e-23, 1e-13, 1e-6, PT, energy_unit=MEV,
                         length_unit=5e-10, layer_spacing=5e-10, N=24, lambda_m=1e-6)
    L = out["L"]
    assert L[0] == pytest.approx(-L[2], rel=1e-8) and abs(L[1]) < 1e-12 * abs(L[2])
