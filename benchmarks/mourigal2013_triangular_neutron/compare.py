"""Checks and figure for the triangular-lattice AFM neutron benchmark (reads results/data.npz written by run.py)."""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import common  # noqa: E402
import reference as REF  # noqa: E402

d = common.load(__file__)
sr = np.abs(d["sum_rule"][:, 0] - d["sum_rule"][:, 1]).max()
checks = [
    ("energies vs Eq. (11) at q, q+Q, q-Q", d["err_eps"], "< 1e-12", d["err_eps"] < 1e-12),
    ("out-of-plane weight vs (S/2) sqrt((1-g)/(1+2g)), relative", d["err_out"], "< 1e-10", d["err_out"] < 1e-10),
    ("in-plane weight vs Eqs. (4), (5), (14), relative", d["err_in"], "< 1e-10", d["err_in"] < 1e-10),
    ("Delta S extrapolated vs quadrature", abs(d["dS_extrap"] - d["dS_quad"]), "< 1e-4",
     abs(d["dS_extrap"] - d["dS_quad"]) < 1e-4),
    ("Delta S vs published 0.261", d["dS_extrap"], "|. - 0.261| < 1e-3", abs(d["dS_extrap"] - REF.PAPER["delta_S"]) < 1e-3),
    ("sum rule S(1+2<n>), T = 0, 0.3", sr, "< 1e-12", sr < 1e-12),
    ("first-moment identity", d["err_m1"], "< 1e-11", d["err_m1"] < 1e-11),
    ("detailed balance, relative to the largest weight at q", d["err_db"], "< 1e-10", d["err_db"] < 1e-10),
]
common.report(__file__, checks)

fig, ax = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
for a, key, title in zip(ax, ("path_out", "path_in", "path_I"),
                         (r"$S^{zz}$ (out of plane)", r"$S^{xx}+S^{yy}$ (in plane)", "neutron, $Q$ in plane")):
    a.pcolormesh(d["path_x"], d["omega"], d[key].T, shading="auto", cmap="viridis", vmax=np.percentile(d[key], 99))
    a.set_xticks(d["path_ticks"]); a.set_xticklabels([r"$\Gamma$", "K", "M", r"$\Gamma$"]); a.set_title(title)
ax[0].set_ylabel(r"$\hbar\omega / J$")
fig.tight_layout(); fig.savefig(os.path.join(common.results(__file__), "triangular_neutron.png"), dpi=150)
