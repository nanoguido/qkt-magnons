"""Table IV of Saez, Qaiumzadeh & Troncoso (2026): bulk, per unit cell, k_BT = J1, D2 = 0.3 J1, K = -0.1 J1, N = 150."""
import numpy as np
import pytest
from qinetic.engine import QKTGrid
from qinetic import responses as R
from conftest import afm_model

T = 1.0
# system: (kappa_xy, alpha_xy, kappa2_xyy, kappa0_xyy, kappa1_yxx, Delta0, alpha2_xyy, alpha1_yxx, alpha0_xyy)
TABLE = {
# values as printed (strings): the test asks for agreement to the last printed digit.
# tau^1 entries: transport coefficients (Drude-magnetization curl removed, as in Kondo and Akagi 2022)
    "AFM":      dict(Bz=0.0, u=0.0, v="0 -0.0208 0.203 -0.0403 0 0 0 0 0"),
    "AFM+Bz":   dict(Bz=0.2, u=0.0, v="0.0042 -0.0211 0.202 -0.0403 0 0 0.0021 0 -0.00099"),
    "AFM+u":    dict(Bz=0.0, u=0.1, v="0 -0.0195 0.255 -0.0418 0 -0.0011 0 0.0134 0"),
    "AFM+Bz+u": dict(Bz=0.2, u=0.1, v="0.0042 -0.0197 0.253 -0.0418 -0.0017 -0.0011 0.0017 0.0134 -0.00090"),
}


@pytest.mark.parametrize("name", list(TABLE))
def test_table3(afm_cfg, name):
    s = TABLE[name]
    g = QKTGrid(afm_model(afm_cfg, s["Bz"], s["u"]), N=150)
    k2, a2 = R.second_order(g, T, "heat"), R.second_order(g, T, "spin")
    got = (R.linear(g, T, "heat")["hall"], R.linear(g, T, "spin")["hall"],
           k2[2][0, 1, 1], k2[0][0, 1, 1], k2[1][1, 0, 0], k2[0][0, 1, 1] - k2[0][1, 0, 1],
           a2[2][0, 1, 1], a2[1][1, 0, 0], a2[0][0, 1, 1])
    for txt, x in zip(s["v"].split(), got):
        want = float(txt)
        if want == 0.0:
            # forbidden by symmetry: zero up to the k-grid error, which falls as N^-4 (1.5e-8 at N = 150)
            assert abs(x) < 5e-8
        else:
            last = 10.0 ** -len(txt.split(".")[1])         # place of the last printed digit
            assert abs(x - want) <= 0.5 * last + 1e-12
