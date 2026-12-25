"""Quick checks of the Ghader (2021) bilayer benchmark (seconds):  PYTHONPATH=src pytest benchmarks/ghader2021_bilayers/quick_test.py"""
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run as RUN  # noqa: E402
import reference as REF  # noqa: E402


def test_spectra_machine_precision():
    """Package bands = paper's 8 x 8 matrices (Supplementary Notes 1, 2), FM and LAFM, with K, D, U, J_perp."""
    err = RUN.spectrum_errors(npts=40)
    assert err.max() < 1e-10


def test_dmi_sign_is_fixed_by_the_spectra():
    RUN.D_SIGN = +1.0
    try:
        err = RUN.spectrum_errors(npts=20)[:, 0]
    finally:
        RUN.D_SIGN = -1.0
    assert err[4] > 0.05 and err[6] > 0.05          # FM D + U and LAFM D + U


def test_printed_fm_blocks_lack_goldstone_mode():
    G0 = np.zeros((1, 2))
    assert REF.bands(REF.fm_ab(G0, Jp=0.3, A=0.0))[0, 0] < 1e-10
    assert REF.bands(REF.fm_ab(G0, Jp=0.3, A=0.0, printed=True))[0, 0] > 1e-3


def test_berry_curvature_pointwise():
    err = RUN.curvature_errors(N=8)
    assert err.max() < 1e-7


@pytest.mark.parametrize("case", [
    ("FM", 2.0, 0.0, 0.0, 0.3, [0, -2, 0, 2]),        # K model, Fig. 2a
    ("FM", 0.58, 0.0, 0.25, 0.2, [0, 0, 0, 0]),       # trivial phase VI, Fig. 2c
    ("FM", 2.5, 0.0, 0.11, 0.2, [0, -2, 1, 1]),       # Fig. 2b II
    ("LAFM", 2.8, 0.0, 0.03, -0.3, [-1, 1, 1, -1]),   # Fig. 4a I
    ("LAFM", 1.0, 0.05, 0.35, -0.2, [-1, 2, 0, -1]),  # Fig. 4b II
])
def test_chern_numbers(case):
    o, K, D, U, Jp, exp = case
    Cp, _ = RUN.package_fhs(RUN.model_for(o, K, D, U, Jp), 48)
    _, _, Cr = REF.fukui(RUN.ref_matrix(o, K, D, U, Jp), 48, shift=0.5)
    assert np.allclose(Cp, exp, atol=0.05) and np.allclose(Cr[::-1], exp, atol=0.05)


def test_path_boundaries_fig2e():
    uc, _, _ = RUN.path_closings(n=1501)
    assert len(uc) == 5 and np.abs(uc - RUN.FIG2E_U).max() < 0.03


def test_lafm_u_model_nodal_loop():
    """eps2 = eps3 along a closed loop around K (Fig. 3a): zero gap in every direction, gapped at +-K."""
    u = RUN.unp_loop(nphi=6)
    assert u["gap"].max() < 1e-6 and u["r"].max() < 0.7 and min(u["gap_K"], u["gap_mK"]) > 0.1
