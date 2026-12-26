"""Tutorial 08: magnon-polaron bands and Chern numbers against Go, Kim and Lee (2019), Eqs. (1)-(4) and Fig. 1(b)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from checks import Report, results_folder, load, inputs  # noqa: E402

out = results_folder("tutorial_08")
cfg = inputs(out)
S, J, H = cfg["model"]["S"], -cfg["interaction"][0]["J"], cfg["field"]["Bz"]
w0 = np.sqrt(cfg["force"][0]["out_of_plane"] / cfg["phonons"]["masses"][0])
w_m = lambda kx, ky: 2 * J * S * (2 - np.cos(kx) - np.cos(ky)) + H          # Eq. (1)
w_p = lambda kx, ky: w0 * np.sqrt(4 - 2 * np.cos(kx) - 2 * np.cos(ky))      # Eq. (2)

d = np.loadtxt(os.path.join(out, "bands.csv"), delimiter=",")
k, E = d[:, 1:3], np.sort(d[:, 3:], 1)
top = load(out, "topology.json")

r = Report("Tutorial 08: magnon polarons, Go, Kim and Lee (2019)")
for name, (kx, ky) in (("Gamma", (0, 0)), ("X", (np.pi, 0)), ("M", (np.pi, np.pi))):
    i = np.argmin(np.linalg.norm(k - [kx, ky], axis=1))
    ref = np.sort([w_m(kx, ky), w_p(kx, ky)])
    r.close(f"bands at {name} (coupling vanishes there)", np.abs(E[i] - ref).max(), 0.0, atol=1e-6,
            source=f"Eqs. (1)-(2): {ref[0]:.4g}, {ref[1]:.4g}")
# the crossings open: the smallest separation of the two branches on the path
r.true("anticrossings open (bands isolated)", top["isolated"] and np.min(E[:, 1] - E[:, 0]) > 0.1,
       f"min gap {np.min(E[:, 1] - E[:, 0]):.3g}", source="Fig. 2")
# Chern number from the paper's two-band d-vector model (Eqs. 14-19): d_z = w_m - w_p changes sign at X and M
sg = lambda kx, ky: np.sign(w_m(kx, ky) - w_p(kx, ky))
C_paper = int(abs(0.5 * (-sg(0, 0) + 2 * sg(np.pi, 0) - sg(np.pi, np.pi))))
r.equal("|C| of the polaron bands", sorted(abs(c) for c in top["chern"]), [C_paper, C_paper],
        source="Fig. 1(b), phase at (H_eff, J)")
r.equal("opposite Chern numbers", top["chern"][0] == -top["chern"][1], True, source="sum over bands = 0")
r.finish()
