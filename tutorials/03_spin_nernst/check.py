"""Tutorial 03: spin Nernst coefficient alpha^s_xy(T) of the honeycomb antiferromagnet against Zyuzin and Kovalev
(2016), Eq. (15), with every magnon counted once (Eq. 15 / 2, see README)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from checks import Report, reference, results_folder, load, inputs  # noqa: E402

out = results_folder("tutorial_03")
zk = reference("zyuzin2016_spin_nernst")
rows = load(out, "bulk.json")
area = 3 * np.sqrt(3) / 2                       # cell area (nearest-neighbour distance 1)
D = [i for i in inputs(out)["interaction"] if i["type"] == "dmi"][0]["D"]

r = Report("Tutorial 03: magnon spin Nernst effect, Zyuzin and Kovalev (2016)")
for row in rows:
    T = row["T"]
    ours = row["linear_spin_gradient"]["hall"] / area          # per cell -> per unit area (dimensionless)
    paper = zk.alpha_s(T, D, N=600) / 2                         # Eq. (15) on a fine grid, each magnon once
    r.close(f"alpha^s_xy at T = {T:g}", ours, paper, rtol=1e-3, source="Eq. (15) / 2")
r.true("no longitudinal spin Seebeck current (alpha^s_xx = 0)",
       all(abs(row["linear_spin_gradient"]["drude_xx"]) < 1e-10 for row in rows),
       source="Eq. (13): the two species have E(k) and E(-k), opposite spin")
r.finish()
