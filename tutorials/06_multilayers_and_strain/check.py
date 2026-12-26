"""Tutorial 06: AB bilayer of honeycomb ferromagnets against Ghader (2021): bands against the 8 x 8 matrix of
Supplementary Note 1, the Chern numbers stated for the D model, kappa_xy(T) against Eq. (6), and the zero
second-order response of the inversion-symmetric bilayer (U = 0)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from checks import Report, reference, results_folder, load  # noqa: E402

out = results_folder("tutorial_06")
gh = reference("ghader2021_bilayers")
P = dict(J=1.0, D=0.1, Jp=0.3, A=0.25, U=0.0)              # the D model, ferromagnetic layers (paper's signs)
H = lambda p: gh.fm_ab(p, **P)
rows = load(out, "bulk.json")
top = load(out, "topology.json")
d = np.loadtxt(os.path.join(out, "bands.csv"), delimiter=",")

r = Report("Tutorial 06: AB bilayer, Ghader (2021)")
r.close("largest band difference on the path", np.abs(np.sort(d[:, 3:], 1) - gh.bands(H(d[:, 1:3]))).max(), 0.0,
        atol=1e-10, source="Suppl. Note 1")
r.equal("Chern numbers [C4, C3, C2, C1]", top["chern"], [0, -2, 0, 2], source="text: D model")
E, B = gh.kubo_curvature(H, gh.grid(240))                   # Berry curvature of the paper's matrix
for row in rows:
    T = row["T"]
    ours = row["linear_heat_gradient"]["hall"] / gh.CELL_AREA        # per cell -> per area
    r.close(f"kappa_xy at T = {T:g}", ours, gh.hall_nernst(E, B, T)[0], rtol=1e-6, source="Eq. (6)")
sec = max(abs(v) for row in rows for n in row["second_heat_gradient"].values() for v in n.values())
big = max(abs(row["linear_heat_gradient"]["hall"]) for row in rows)
r.true("second-order heat current = 0", sec < 1e-12 * big, f"max {sec:.1e}",
       source="U = 0: the AB bilayer keeps inversion")
r.finish()
