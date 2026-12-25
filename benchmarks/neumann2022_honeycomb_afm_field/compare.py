"""Figure (their Fig. 2b layout: kappa_xy vs B at four temperatures, topological phases as background) and checks."""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
import common  # noqa: E402
import reference as REF  # noqa: E402

d = common.load(__file__)
checks = []
for A in (0.0, 0.1):
    for k in ("B1m", "B2m"):
        v, ref = d[f"{k}_A{A}"], REF.TABLE[A][k]
        checks.append((f"{k}, A = {A} meV (Table I: {ref})", v, "|diff| < 2e-3 meV", abs(v - ref) < 2e-3))
Bt = d["B_t"]
for name in ("B2t", "B3t"):
    ref = REF.TABLE[0.0][name]
    near = Bt[np.argmin(np.abs(Bt - ref))] if len(Bt) else np.nan
    checks.append((f"topological transition {name} (Table I: {ref})", near, "|diff| < 0.05 meV", abs(near - ref) < 0.05))
C1 = np.round(d["C1_A0.0"])
checks.append(("Chern numbers of the lower band, A = 0 (set)", sorted(set(C1[np.isfinite(C1)].tolist())),
               "subset of {-1, 0, +1} (text)", set(C1[np.isfinite(C1)].tolist()) <= {-1.0, 0.0, 1.0}))

B = d["B"]; K = d["kappa_A0.0"]
fig, ax = plt.subplots(2, 2, figsize=(7.2, 5.2), sharex=True)
col = {0.0: "white", -1.0: "#c6d9f0", 1.0: "#f4c7c3"}
for a, (j, T) in zip(ax.flat, enumerate((1.0, 4.2, 15.0, 30.0))):
    for i in range(len(B) - 1):
        if np.isfinite(C1[i]):
            a.axvspan(B[i], B[i + 1], color=col.get(C1[i], "0.9"), lw=0)
    a.plot(B, K[:, j], "k", lw=1.2)
    for b in (d["B1m_A0.0"], d["B2m_A0.0"]):
        a.axvline(b, color="r", ls="--", lw=0.8)
    a.set_xscale("symlog", linthresh=0.5); a.set_yscale("symlog", linthresh=1e-8)
    a.set_title(f"T = {T} K", fontsize=9)
for a in ax[1]:
    a.set_xlabel(r"$g\mu_B B$ (meV)")
for a in ax[:, 0]:
    a.set_ylabel(r"$\kappa_{xy}$ (W/(K m))")
fig.tight_layout()
folder = common.results(__file__)
fig.savefig(os.path.join(folder, "neumann2022.pdf")); fig.savefig(os.path.join(folder, "neumann2022.png"), dpi=150)
common.report(__file__, checks)
