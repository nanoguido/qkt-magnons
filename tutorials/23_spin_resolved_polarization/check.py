"""Tutorial 23: spin-resolved polarization of the AFM Rice-Mele chain, Saez, Castro, Allende and Nunez, PRL 131,
226801 (2023).  Checks the statements of the paper:
  * V = 0 (case 1): no charge dipole, P_up + P_down = 0, but a spin dipole P_up - P_down != 0, odd in D;
  * V != 0 (case 2): a charge dipole P_e = P_up + P_down != 0, odd in V;
  * one electron per cell: only the majority-spin band is filled, quantized magnetization 1/2 and P_e = P_up.
Every P_s is also computed here independently, as the Berry phase of a 2x2 Rice-Mele chain in the periodic gauge plus
the intracell positions weighted by the orbital occupations (Vanderbilt, Berry Phases in Electronic Structure Theory,
Sec. 4.2), without Qinetic."""
import copy
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from checks import Report, results_folder, load, inputs  # noqa: E402

out = results_folder("tutorial_23")
cfg = inputs(out)
top = load(out, "topology.json")["polarization_by_charge"]["sz"]
eps = [o["eps"] for o in cfg["onsite"]]
D, V = (eps[0] - eps[1]) / 2, (eps[0] + eps[1]) / 2
v, w = -cfg["hopping"][0]["bonds"][0][4], -cfg["hopping"][0]["bonds"][2][4]
xA, xB = cfg["lattice"]["sites"][0][0], cfg["lattice"]["sites"][2][0]


def rice_mele_P(dV, n=400):
    """Lower band of H(k) = [[dV, -v - w e^{-ik}], [c.c., -dV]] (A at xA, B at xB): P mod 1 in (-1/2, 1/2]."""
    ks = 2 * np.pi * np.arange(n) / n
    U = [np.linalg.eigh(np.array([[dV, -v - w * np.exp(-1j * k)], [-v - w * np.exp(1j * k), -dV]]))[1][:, 0]
         for k in ks]
    gam = -np.angle(np.prod([np.vdot(U[j], U[(j + 1) % n]) for j in range(n)]))     # periodic gauge
    occ = np.mean([np.abs(u) ** 2 for u in U], axis=0)                               # orbital occupations
    P = np.mod(gam / (2 * np.pi) + occ[0] * xA + occ[1] * xB, 1.0)
    return P if P <= 0.5 else P - 1.0


def wrap(x):
    x = np.mod(x, 1.0)
    return x - 1.0 if x > 0.5 else x


from qinetic.cli.main import topology                          # noqa: E402
from qinetic.inputs import config as C                         # noqa: E402


def qkt(D_, V_, mu=None):
    c = copy.deepcopy(cfg)
    for o, e in zip(c["onsite"], (D_ + V_, -D_ + V_, -D_ - V_, D_ - V_)):
        o["eps"] = e
    if mu is not None:
        c["model"]["mu"] = mu
    t = topology(C.model_from_config(c), N=(80, 1))["polarization_by_charge"]["sz"]
    return t["sectors"]["0.5"][0], t["sectors"]["-0.5"][0], t["filled"]


r = Report("Tutorial 23: AFM Rice-Mele multiferroic (Saez et al., PRL 131, 226801)")
Pu, Pd = top["sectors"]["0.5"][0], top["sectors"]["-0.5"][0]
# qkt bands uses 60 k-points: the Wilson loop converges as (dk)^2, about 1e-5 here (2.5e-6 with 120)
TOL = 5e-5
r.close("P_up   (D + V on A)", Pu, rice_mele_P(D + V), atol=TOL, source="Rice-Mele, here")
r.close("P_down (V - D on A)", Pd, rice_mele_P(V - D), atol=TOL, source="Rice-Mele, here")
Pu0, Pd0, _ = qkt(D, 0.0)
r.close("case 1 (V = 0): charge dipole P_up + P_down", wrap(Pu0 + Pd0), 0.0, atol=1e-8, source="Eq. (4), PT symmetry")
r.true("case 1 (V = 0): spin dipole P_up - P_down", abs(Pu0 - Pd0) > 1e-2, f"{Pu0 - Pd0:+.4f}", source="nonzero")
Pum, Pdm, _ = qkt(-D, 0.0)
r.close("spin dipole odd in D", (Pu0 - Pd0) + (Pum - Pdm), 0.0, atol=1e-8, source="time reversal")
Pe = wrap(Pu + Pd)
r.true("case 2 (V = 0.2): charge dipole P_e", abs(Pe) > 1e-2, f"P_e = {Pe:+.4f}", source="Fig. 2(d, e): nonzero")
Pu_, Pd_, _ = qkt(D, -V)
r.close("P_e odd in V", Pe + wrap(Pu_ + Pd_), 0.0, atol=TOL, source="Fig. 2(e)")
# one electron per cell: the majority band is isolated when D V > v w (top of band 1 below the bottom of band 2)
D1, V1 = 1.5, 0.8
top1, bot2 = -np.sqrt((D1 + V1) ** 2 + (v - w) ** 2), -np.sqrt((V1 - D1) ** 2 + (v + w) ** 2)
Pu1, Pd1, filled = qkt(D1, V1, mu=(top1 + bot2) / 2)
r.equal("one electron per cell (D = 1.5, V = 0.8): filled bands (up, down)", (filled["0.5"], filled["-0.5"]), (1, 0),
        source="D V > v w: majority band isolated")
r.close("one electron per cell: magnetization (hbar per cell)", 0.5 * filled["0.5"] - 0.5 * filled["-0.5"], 0.5,
        source="quantized")
r.close("one electron per cell: P_e = P_up", wrap(Pu1 + Pd1), rice_mele_P(D1 + V1), atol=TOL,
        source="Rice-Mele, here")
r.finish()
