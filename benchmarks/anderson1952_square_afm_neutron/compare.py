"""Checks and figure for the square-lattice AFM neutron benchmark (reads results/data.npz written by run.py)."""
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
checks = [
    ("energies vs 4JS sqrt(1-g^2)", d["err_eps"], "< 1e-12", d["err_eps"] < 1e-12),
    ("S^xx vs (S/2) sqrt((1-g)/(1+g)), relative", d["err_wxx"], "< 1e-11", d["err_wxx"] < 1e-11),
    ("S^yy vs (S/2) sqrt((1-g)/(1+g)), relative", d["err_wyy"], "< 1e-11", d["err_wyy"] < 1e-11),
    ("one-magnon S^zz", d["max_wzz"], "= 0", d["max_wzz"] < 1e-14),
    ("first moment vs 2JS^2(1-g)", d["err_m1"], "< 1e-12", d["err_m1"] < 1e-12),
    ("Delta S extrapolated vs quadrature", abs(d["dS_extrap"] - d["dS_quad"]), "< 1e-5",
     abs(d["dS_extrap"] - d["dS_quad"]) < 1e-5),
    ("Delta S vs Anderson 0.197", d["dS_extrap"], "|. - 0.197| < 1e-3", abs(d["dS_extrap"] - REF.PAPER["delta_S"]) < 1e-3),
    ("sum rule S(1+2<n>), T = 0, 0.5, 1", np.abs(d["sum_rule"][:, 0] - d["sum_rule"][:, 1]).max(), "< 1e-12",
     np.abs(d["sum_rule"][:, 0] - d["sum_rule"][:, 1]).max() < 1e-12),
]
common.report(__file__, checks)

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].pcolormesh(d["path_x"], d["omega"], d["path_I"].T, shading="auto", cmap="viridis",
                 vmax=np.percentile(d["path_I"], 99))
ax[0].set_xticks(d["path_ticks"]); ax[0].set_xticklabels([r"$\Gamma$", "X", "M", r"$\Gamma$"])
ax[0].set_ylabel(r"$\hbar\omega / J$"); ax[0].set_title("LSWT intensity (Cu$^{2+}$ form factor)")
ax[1].pcolormesh(d["cut_q"], d["cut_q"], d["cut_I"].T, shading="auto", cmap="viridis")
ax[1].set_aspect("equal"); ax[1].set_xlabel("$q_x a$"); ax[1].set_ylabel("$q_y a$")
ax[1].set_title(r"constant-energy cut, $\hbar\omega = 1.5J$")
fig.tight_layout(); fig.savefig(os.path.join(common.results(__file__), "square_afm_neutron.png"), dpi=150)
