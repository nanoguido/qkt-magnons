"""Quick checks of the Vaidya et al. detector benchmark (well under a second):
pytest benchmarks/vaidya2020_subthz_spin_pumping_pt/quick_test.py"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import reference as REF  # noqa: E402
import run  # noqa: E402


def test_detector_reproduces_eq4():
    L = REF.implied_lead_distance()
    for g in (1e16, 2.86e18, 1e21):
        assert np.isclose(run.detector(L, g).pumping_voltage(REF.precession_factor()), REF.eq4(L, g), rtol=1e-12)


def test_reading_of_the_paper():
    m = REF.P["measurement"]
    L = REF.implied_lead_distance()
    assert 5e-5 < L < 2e-4                                                     # ~0.1 mm
    assert np.isclose(REF.g_r_from_voltage(m["V_ISHE"], L), m["g_r_extracted"], rtol=1e-10)
    assert abs(REF.per_cell_area(m["g_r_extracted"]) - 0.66) < 0.05            # "~0.66 e^2/h per unit cell area"
    a = REF.P["antiferromagnet"]
    assert abs(a["H_A_T"] / a["H_E_T"] - a["H_A_over_H_E_quoted"]) < 1e-3


def test_comparison_numbers():
    out = run.compute()
    assert 3e4 < out["j_s0_charge"] < 5e4                                      # spin current entering Pt, A/m^2
    assert out["ac_same_microwave_charge"] / out["j_s0_charge"] < 1e-10
