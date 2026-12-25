"""Figure and checks for the Cheng-Okamoto-Xiao benchmark."""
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
TK, D2 = d["TK"], d["D2"]
checks = [("spectrum vs Eq. (6) (meV)", d["band_err"], "< 1e-10", d["band_err"] < 1e-10)]
fig, ax = plt.subplots(1, 3, figsize=(10, 3.1), sharey=True)
for a, name in zip(ax, ("A", "B", "C")):
    A = d[f"alpha_{name}"]
    s = np.sign(A[np.unravel_index(np.argmax(np.abs(A)), A.shape)])     # orientation of xi_ij: plot the extremum < 0
    A = -s * A                                                           # extremum negative, as in their text
    lim = np.abs(A).max()
    im = a.pcolormesh(TK, D2, A, cmap="RdBu_r", vmin=-lim, vmax=lim, shading="auto")
    a.contour(TK, D2, A, levels=[0], colors="k", linewidths=0.8)
    i, j = np.unravel_index(np.argmin(A), A.shape)
    a.plot(TK[j], D2[i], "x", color="k"); a.plot(REF.T_EXTREMUM_K, REF.D2_EXTREMUM_MEV, "o", mfc="none", color="g")
    a.set_xscale("log"); a.set_xlabel("T (K)"); a.set_title(f"variant {name}", fontsize=9)
    rev = np.mean([np.any(np.diff(np.sign(row)) != 0) for row in A])
    checks.append((f"{name}: extremum T (K)", TK[j], "~ 23 K (text)", 15 < TK[j] < 35))
    checks.append((f"{name}: extremum D2 (meV)", D2[i], "~ 0.21 meV (text)", 0.14 < D2[i] < 0.28))
    checks.append((f"{name}: fraction of D2 rows with a sign reversal in T", rev, "1 (text: 'persists throughout')", rev > 0.99))
ax[0].set_ylabel(r"$D_2$ (meV)")
fig.colorbar(im, ax=ax, shrink=0.8, label=r"$\alpha^s_{xy}$ (sign: extremum < 0)")
folder = common.results(__file__)
fig.savefig(os.path.join(folder, "cheng2016_map.pdf")); fig.savefig(os.path.join(folder, "cheng2016_map.png"), dpi=150)
conv = np.max(np.abs(d["row021_N450"] - d["row021_N300"])) / np.abs(d["row021_N450"]).max()
checks.append(("grid convergence N 300 -> 450 (relative)", conv, "< 1e-3", conv < 1e-3))
common.report(__file__, checks)
