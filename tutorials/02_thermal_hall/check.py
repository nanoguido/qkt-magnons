"""Tutorial 02: kappa_xy(T) of the honeycomb ferromagnet against Owerre (2016), Eq. (12)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from checks import Report, reference, results_folder, load, inputs  # noqa: E402

out = results_folder("tutorial_02")
ow = reference("owerre2016_honeycomb_fm")
rows = load(out, "bulk.json")
area = 3 * np.sqrt(3) / 2                       # cell area (nearest-neighbour distance 1)
N = inputs(out)["bulk"]["N"]

r = Report("Tutorial 02: thermal Hall conductivity, Owerre (2016)")
for row in rows:
    T = row["T"]
    ours = row["linear_heat_gradient"]["hall"] / area          # per cell -> per unit area, as Eq. (12)
    r.close(f"kappa_xy at T = {T:g}", ours, ow.kappa(T, N=N, shift=0.0, **ow.FIG2), rtol=1e-4, source="Eq. (12)")
C_low = -1                                       # Chern number of the lower band (tutorial 01)
r.true("sign: kappa_xy x C_lower < 0", all(row["linear_heat_gradient"]["hall"] * C_low < 0 for row in rows),
       source="paper: kappa < 0 with C_- = +1")
r.finish()
