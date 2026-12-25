"""Figure and checks for the Zyuzin-Kovalev benchmark (reads results/data.npz written by run.py)."""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import common  # noqa: E402

d = common.load(__file__)
T = d["T"]; DS = d["D"]
fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.2))
cols = {0.05: "#7fb3e0", 0.1: "#1f5fa8", 0.2: "#0b2e59"}
checks = []
for D in DS:
    o, r = d[f"ours_D{D}"], d[f"ref_D{D}"]
    ax[0].plot(T, -o, color=cols[float(D)], lw=1.8, label=f"qkt-magnons, $D={D}J$")
    ax[0].plot(T, -r / 2, "o", color=cols[float(D)], ms=3.5, mfc="none", label=f"Eq. (15)/2, $D={D}J$")
    ax[1].loglog(T, np.abs(o), color=cols[float(D)], lw=1.8)
    ax[1].loglog(T, np.abs(d[f"eq17_D{D}"]) / 2, "--", color=cols[float(D)], lw=0.9)
    sel = T >= 0.03
    dev = np.max(np.abs(o[sel] / (r[sel] / 2) - 1))
    checks.append((f"max |ours / (Eq.15 / 2) - 1|, D = {D}, T >= 0.03", dev, "< 1e-3", dev < 1e-3))
    low = T <= 0.06
    p = np.polyfit(np.log(T[low]), np.log(np.abs(o[low])), 1)[0]
    checks.append((f"low-T exponent, D = {D}", p, "4 +- 0.1 (Eq. 17)", abs(p - 4) < 0.1))
for D in (0.1, 0.2):
    checks.append((f"band error, D = {D}", d[f"band_err_D{D}"], "< 1e-10", d[f"band_err_D{D}"] < 1e-10))
    checks.append((f"Berry curvature error, D = {D}", d[f"curv_err_D{D}"], "< 1e-10", d[f"curv_err_D{D}"] < 1e-10))
ax[0].set_xlabel(r"$k_BT/JS$"); ax[0].set_ylabel(r"$-\alpha^s_{xy}$ ($k_B$)"); ax[0].legend(fontsize=6.5, frameon=False)
ax[1].set_xlabel(r"$k_BT/JS$"); ax[1].set_ylabel(r"$|\alpha^s_{xy}|$"); ax[1].set_title("dashed: Eq. (17)/2", fontsize=8)
fig.tight_layout()
folder = common.results(__file__)
fig.savefig(os.path.join(folder, "zyuzin2016.pdf")); fig.savefig(os.path.join(folder, "zyuzin2016.png"), dpi=150)
common.report(__file__, checks)
