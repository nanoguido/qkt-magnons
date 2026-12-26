"""Tutorial 04: kagome ferromagnet against Mook, Henk and Mertig (2014): Chern numbers of the (1, -2, 1) phase,
kappa_xy(T) against Eq. (12), and its sign change with temperature (Fig. 11)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from checks import Report, reference, results_folder, load  # noqa: E402

out = results_folder("tutorial_04")
mk = reference("mook2014_kagome_fm")
rows = load(out, "bulk.json")
top = load(out, "topology.json")
area = 2 * np.sqrt(3)                                        # kagome cell, nearest-neighbour distance 1
to_WK = mk.KB * mk.MEV / mk.HBAR                             # code units (meV, k_B = hbar = 1) -> W/K
P = dict(s=1.0, JN=4.0, D=1.0, JNN=2.0, h=0.05)              # Fig. 11 (h: the small field of input.toml, meV)

T = np.array([row["T"] for row in rows]) / mk.K_TO_MEV       # bulk.json holds k_B T in meV
kap = np.array([row["linear_heat_gradient"]["hall"] for row in rows]) / area * to_WK

r = Report("Tutorial 04: kagome ferromagnet, Mook, Henk and Mertig (2014)")
r.equal("Chern numbers (increasing energy)", top["chern"], [1, -2, 1], source="Fig. 6(d), J_NN/J_N = 1/2")
for t, k in zip(T, kap):
    r.close(f"kappa_xy at {t:.0f} K [W/K]", k, mk.kappa(t, N=150, **P), rtol=1e-6, source="Eq. (12)")
Ts = mk.zero_crossings(T, kap)
r.equal("number of sign changes between 40 and 300 K", len(Ts), 1, source="Fig. 11")
r.close("sign change T_s [K]", Ts[0], mk.FIG11_TS, rtol=0.05, source="Fig. 11: 113 K (closed formula: 108.6 K)")
r.true("kappa_xy below T_s opposite to kappa_xy above", kap[0] * kap[-1] < 0,
       source="Fig. 11: low-T maximum, opposite limit")
r.finish()
