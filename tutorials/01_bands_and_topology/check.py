"""Tutorial 01: bands along Gamma-M-K-Gamma and Chern numbers against Owerre (2016), Eqs. (4) and (9)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from checks import Report, reference, results_folder, load  # noqa: E402

out = results_folder("tutorial_01")
ow = reference("owerre2016_honeycomb_fm")
d = np.loadtxt(os.path.join(out, "bands.csv"), delimiter=",")
k, E = d[:, 1:3], d[:, 3:]
em, ep = ow.bands(k[:, 0], k[:, 1], **ow.FIG2)
top = load(out, "topology.json")

r = Report("Tutorial 01: Owerre (2016) honeycomb ferromagnet")
r.close("largest band difference on the path", np.abs(np.sort(E, 1) - np.c_[em, ep]).max(), 0.0, atol=1e-10,
        source="Eq. (4)")
r.close("gap at Gamma", E[0].min(), 0.1, source="= h")
iK = np.argmin(np.abs(np.linalg.norm(k, axis=1) - 4 * np.pi / (3 * np.sqrt(3))))
r.close("gap at K", E[iK].max() - E[iK].min(), 6 * np.sqrt(3) * 0.1 * 0.5, rtol=1e-3, source="6 sqrt3 D S")
r.equal("|Chern numbers| (lower, upper band)", [abs(c) for c in top["chern"]], [1, 1], source="Eq. (9)")
r.equal("opposite Chern numbers", top["chern"][0] == -top["chern"][1], True, source="sum over bands = 0")
r.finish()
