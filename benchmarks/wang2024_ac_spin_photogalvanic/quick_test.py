"""Quick checks of the Wang-Zhu-Su benchmark (seconds):  pytest benchmarks/wang2024_ac_spin_photogalvanic/quick_test.py"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import reference as REF  # noqa: E402
import run  # noqa: E402
from qinetic import QKTGrid  # noqa: E402
from qinetic.experiments import photocurrent_detection as PD  # noqa: E402


def test_bands_and_critical_point():
    """J = 1, D = 0.3 reproduce the band energies of Fig. 3(a); eta = 2 closes the K gap at delta_c = 0.05,
    in one valley only."""
    b = run.bands(0.0)
    assert np.max(np.abs(b["G"] - REF.FIG3A[0.0]["G"])) < 0.1 and np.max(np.abs(b["K"] - REF.FIG3A[0.0]["K"])) < 0.1
    assert run.gap_K(0.05) < 1e-9 and run.gap_K(0.04) > 0.1 and run.gap_K(0.06) > 0.1
    b5 = run.bands(0.05)
    assert abs(b5["K"][0] - 2.9) < 0.1 and b5["Km"][1] - b5["Km"][0] > 1


def test_selection_rules_and_shape():
    w, T, _ = REF.omega_T_gamma()
    J = np.array([run.photo(QKTGrid(run.model(dl), N=60, shift=0.5), w, T, 0.05) for dl in (0.0, 0.025, 0.05)])
    assert abs(J[0, 0]) < 1e-12 * abs(J[2, 0])                                    # inversion at delta = 0
    assert np.sign(J[1, 0]) == np.sign(J[2, 0]) and abs(J[2, 0]) > abs(J[1, 0])  # grows with the breathing
    g = QKTGrid(run.model(0.03, Bz=0.2), N=30, shift=0.0)                         # C3-symmetric grid (gapped)
    r = PD.polarization_response(g, w, T, 0.05, PD.Coupling("ac"))["total"]
    assert max(np.abs(r["L0"]).max(), np.abs(r["C"]).max()) < 1e-10 * np.abs(r["L2c"]).max()


def test_magnitude_far_below_the_papers_estimate():
    """With the Aharonov-Casher amplitude lambda E a (lambda = g mu_B / hbar c^2) the spin photoconductivity of
    Lu2V2O7 at the transition is ~1e-33 C^2/J, not 1e-2 e/V = 1.6e-21 C^2/J."""
    w, T, _ = REF.omega_T_gamma()
    Jc = run.photo(QKTGrid(run.model(0.05), N=60, shift=0.5), w, T, 0.05)[0]
    mg = run.magnitude(Jc)
    assert mg["sigma"] / REF.magnitude_claim()["sigma"] < 1e-8
    assert 1e-14 < mg["amplitude"] < 1e-11                                         # A a for E0 = 1e3 V/m
