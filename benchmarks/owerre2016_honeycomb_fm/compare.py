"""Figure and checks for the Owerre (2016) benchmark (reads results/data.npz written by run.py)."""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import common  # noqa: E402

d = common.load(__file__)
T, ref = d["T"], d["ref"]
checks = []

# 1. structure (machine precision), Chern numbers, gaps
checks.append(("band error vs Eq. (4)", d["band_err"], "< 1e-10", d["band_err"] < 1e-10))
checks.append(("Berry curvature error vs Eqs. (3)+(7)", d["curv_err"], "< 1e-10", d["curv_err"] < 1e-10))
cp, cr = d["chern_pkg"], d["chern_ref"]
checks.append(("Chern numbers (bottom, top), package", cp, "integers, equal to the reference",
               np.allclose(cp, np.round(cp), atol=1e-6) and np.allclose(cp, cr, atol=1e-6)))
checks.append(("|C_-| (Fig. 2: C_- = +1, C_+ = -1 up to the D orientation)", abs(cp[0]), "= 1",
               abs(abs(cp[0]) - 1) < 1e-6 and abs(cp[0] + cp[1]) < 1e-6))
checks.append(("gap at Gamma", d["gap_gamma"], "= h = 0.1", abs(d["gap_gamma"] - 0.1) < 1e-12))
checks.append(("gap at K", d["gap_K"], f"= 6 sqrt3 DS = {float(d['gap_K_paper']):.6f}",
               abs(d["gap_K"] - d["gap_K_paper"]) < 1e-12))

# 2. kappa(T) against Eq. (12)
dev_mm = np.max(np.abs(d["hall_mm"] / ref - 1))
dev_fd4 = np.max(np.abs(d["hall_fd4"] / ref - 1))
dev_api = np.max(np.abs(d["hall_api"] / ref - 1))
checks.append(("max |linear_MM / Eq.(12) - 1|, 0.02 <= T <= 10", dev_mm, "< 1e-6", dev_mm < 1e-6))
checks.append(("max |(local + dM/dT, step 1e-5 T) / Eq.(12) - 1|", dev_fd4, "< 1e-5", dev_fd4 < 1e-5))
checks.append(("max |responses.linear hall / Eq.(12) - 1|, all T (dM/dT step 0.01 T)", dev_api, "< 1e-3",
               dev_api < 1e-3))
hi = T >= 0.2
dev_api_hi = np.max(np.abs(d["hall_api"][hi] / ref[hi] - 1))
checks.append(("same, T >= 0.2", dev_api_hi, "< 1e-3", dev_api_hi < 1e-3))

# 3. high-T limit, Eq. (13)
rel = abs(d["kinf_pkg"] / d["kinf_eq13"] - 1)
checks.append(("kappa(T -> inf) extrapolated / Eq.(13) - 1", rel, "< 1e-5", rel < 1e-5))

# 4. fixed sign (convention-free form: kappa C_- < 0, the paper's kappa < 0 with C_- = +1)
sc = d["sign_scan"]
mism = int(np.sum(np.sign(sc[:, 4]) != np.sign(sc[:, 5])))
checks.append(("sign mismatches package vs Eq.(12) over the (J', D) and (h, T) scans", mism, "= 0", mism == 0))
prod = np.sign(sc[:, 4]) * np.sign(sc[:, 6])
checks.append(("max sign(kappa) sign(C_-) over the scans", prod.max(), "= -1 (fixed sign, as the paper)",
               prod.max() == -1))
checks.append(("max sign(kappa) sign(C_-), kappa(T) curve", np.max(np.sign(d["hall_mm"]) * np.sign(cp[0])), "= -1",
               np.max(np.sign(d["hall_mm"]) * np.sign(cp[0])) == -1))

# 5. low-T law at h = 0
Tl = d["T_low"]
r = d["low_ref"] / d["low_asym"]
icpt = np.polyfit(Tl, r, 1)[-1]
checks.append(("Eq.(12) / T^4 asymptote, extrapolated to T = 0", icpt, "1 +- 0.01", abs(icpt - 1) < 0.01))
dl = np.max(np.abs(d["low_fd4"] / d["low_ref"] - 1))
checks.append(("max |package (step 1e-5 T) / Eq.(12) - 1|, h = 0, low T", dl, "< 1e-4", dl < 1e-4))
sel = Tl <= 0.01
p = np.polyfit(np.log(Tl[sel]), np.log(np.abs(d["low_fd4"][sel])), 1)[0]
checks.append(("low-T exponent of kappa_xy (transport), h = 0, T <= 0.01", p,
               "4 +- 0.1 (derived; the paper's Eq. 16 says 2 for kappa_E)", abs(p - 4) < 0.1))
pl = np.polyfit(np.log(Tl[sel]), np.log(np.abs(d["low_local"][sel])), 1)[0]
checks.append(("low-T exponent of the local term (before removing the magnetization current), diagnostic", pl,
               "reported only (Eq. 16: 2)", True))

# figure
fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.2))
ax[0].plot(T, d["hall_mm"], color="#c8641e", lw=1.8, label="qkt-magnons (linear_MM)")
ax[0].plot(T, d["hall_api"], ":", color="#7a3a0e", lw=1.2, label="responses.linear")
ax[0].plot(T, ref, "o", color="#c8641e", ms=3.2, mfc="none", label="Eq. (12)")
ax[0].axhline(d["kinf_eq13"], color="0.5", lw=0.8, ls="--", label="Eq. (13)")
ax[0].set_xscale("log"); ax[0].set_xlabel(r"$k_BT/J$"); ax[0].set_ylabel(r"$\kappa_{xy}$ ($k_B^2T/\hbar$ per layer)")
ax[0].legend(fontsize=6.5, frameon=False)
ax[1].loglog(Tl, np.abs(d["low_fd4"]), color="#c8641e", lw=1.8, label=r"$\kappa_{xy}$, $h=0$")
ax[1].loglog(Tl, np.abs(d["low_asym"]), "--", color="#c8641e", lw=0.9, label=r"$T^4$ asymptote")
ax[1].loglog(Tl, np.abs(d["low_local"]), color="0.4", lw=1.2, label="local term")
ax[1].loglog(Tl, np.abs(d["low_eq16"]), ":", color="0.4", lw=1.2, label="Eq. (16)")
ax[1].set_xlabel(r"$k_BT/J$"); ax[1].legend(fontsize=6.5, frameon=False)
fig.tight_layout()
folder = common.results(__file__)
fig.savefig(os.path.join(folder, "owerre2016.pdf")); fig.savefig(os.path.join(folder, "owerre2016.png"), dpi=150)
common.report(__file__, checks)
