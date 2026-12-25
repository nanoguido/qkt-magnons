"""Figure and checks for the Kondo-Akagi benchmark (reads results/data.npz written by run.py)."""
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
J1, TK = d["J1"], d["TK"]
Cr, Ct, Cref, Clit, Cn = d["C_raw"], d["C_trans"], d["C_ref"], d["C_ref_literal"], d["C_trans_Ncheck"]
checks = []

# 1. bands and Berry curvature (frame map k_theirs = sqrt3 k_ours, Omega_ours = -3 Omega_up)
for j in (0.5, 1.5):
    checks.append((f"band error, J1 S = {j}", d[f"band_err_J{j}"], "< 1e-10", d[f"band_err_J{j}"] < 1e-10))
    checks.append((f"Berry curvature error, J1 S = {j}", d[f"curv_err_J{j}"], "< 1e-10", d[f"curv_err_J{j}"] < 1e-10))

# 2. Fig. 3: transport coefficient against Eq. (10)
sel = np.abs(Cref) > 1e-3
dev = np.max(np.abs(Ct[sel] / Cref[sel] - 1))
checks.append(("max |C_trans / C_Eq10 - 1| over J1 (same k grid)", dev, "< 1e-8", dev < 1e-8))
conv = np.max(np.abs(Ct - Cn)) / np.max(np.abs(Ct))
checks.append(("k-grid convergence max |C(N) - C(2N/3)| / max |C|", conv, "< 1e-4", conv < 1e-4))
lit = np.max(np.abs(Cref - Clit)) / np.max(np.abs(Cref))
checks.append(("Eq. (10) literal (extended BCD by differences) vs by parts", lit, "< 1e-6", lit < 1e-6))
i1 = int(np.argmin(np.abs(J1 - 1.0)))
z = abs(Ct[i1]) / np.max(np.abs(Ct))
checks.append(("C3 zero at J1 = J2, |C_trans| / max", z, "< 1e-6", z < 1e-6))
imin = int(np.argmin(Ct))
checks.append(("Fig. 3 minimum value (read by eye: -0.18)", Ct[imin], "-0.18 +- 0.01", abs(Ct[imin] + 0.18) < 0.01))
checks.append(("Fig. 3 minimum position J1 S (read by eye: ~0.1)", J1[imin], "0.05 ... 0.15", 0.05 <= J1[imin] <= 0.15))
iend = int(np.argmin(np.abs(J1 - 1.5)))
checks.append(("Fig. 3 value at J1 S = 1.5 (read by eye: +0.03)", Ct[iend], "0.03 +- 0.005", abs(Ct[iend] - 0.03) < 0.005))
# raw package coefficient (local current): convention-independent features only
lo, hi = J1 < 0.99, J1 > 1.01
flip = bool(np.all(np.sign(Cr[lo]) == np.sign(Cr[lo][0])) and np.all(np.sign(Cr[hi]) == -np.sign(Cr[lo][0])))
checks.append(("raw coefficient changes sign only at J1 = J2", float(flip), "1 (true)", flip))
zr = abs(Cr[i1]) / np.max(np.abs(Cr))
checks.append(("raw coefficient C3 zero at J1 = J2, |C_raw| / max", zr, "< 1e-6", zr < 1e-6))
t = d["tensor"]; sc = np.max(np.abs(t))
st = np.max(np.abs(np.stack([t[:, 1, 1, 1], t[:, 0, 0, 0], t[:, 0, 0, 1] + t[:, 1, 0, 0] / 2]))) / sc
checks.append(("BCD vector structure: y;yy, x;xx, x;xy + y;xx/2 (/ max)", st, "< 1e-6", st < 1e-6))
o = np.max(d["tau2_tau0_max"]) / sc
checks.append(("Drude and intrinsic spin terms (/ max tau^1)", o, "< 1e-10", o < 1e-10))

# 3. strain direction: the BCD vector rotates with the strong bond
lam = {k: np.array([-d[f"tensor_strong_{k}"][1, 0, 0], d[f"tensor_strong_{k}"][0, 1, 1]])
       for k in ("vertical", "oblique+", "oblique-")}
ang = {k: np.degrees(np.arctan2(v[1], v[0])) for k, v in lam.items()}
wrap = lambda a: (a + 180) % 360 - 180
for k in ("oblique+", "oblique-"):
    r = abs(abs(wrap(ang[k] - ang["vertical"])) - 120)
    checks.append((f"Lambda rotates by 120 deg, strong bond {k}", r, "< 1e-3 deg", r < 1e-3))
    n = abs(np.linalg.norm(lam[k]) / np.linalg.norm(lam["vertical"]) - 1)
    checks.append((f"|Lambda| unchanged, strong bond {k}", n, "< 1e-6", n < 1e-6))

# 4. Neel reversal
nr = np.max(np.abs(d["neel_a1"] + d["neel_a1_reversed"])) / np.max(np.abs(d["neel_a1"]))
checks.append(("odd under Neel reversal", nr, "< 1e-10", nr < 1e-10))

# 5. Fig. 5(b)
I2o, I2r = d["I2_ours"], d["I2_ref"]
dv = np.max(np.abs(I2o / I2r - 1))
checks.append(("max |I2_ours / I2_Eq18 - 1| (MnPS3-like, 10-100 K)", dv, "< 1e-8", dv < 1e-8))
for T, v, tol in ((20.0, 0.165, 0.005), (100.0, 0.056, 0.003)):
    i = int(np.argmin(np.abs(TK - T)))
    checks.append((f"Fig. 5(b) I2 at {T:.0f} K (read by eye: {v})", I2o[i], f"{v} +- {tol}", abs(I2o[i] - v) < tol))
mono = bool(np.all(np.diff(I2o) < 0))
checks.append(("Fig. 5(b): I2 decreases with T", float(mono), "1 (true)", mono))

# figure
fig, ax = plt.subplots(1, 2, figsize=(7.6, 3.2))
ax[0].axhline(0, color="0.7", lw=0.6)
ax[0].plot(J1, Ct, color="#1f5fa8", lw=1.8, label="qkt-magnons, transport (raw + $d_T G$)")
ax[0].plot(J1, Cref, "o", color="#1f5fa8", ms=3.5, mfc="none", label="Eq. (10)")
ax[0].plot(J1, Cr, "--", color="#7fb3e0", lw=1.2, label="qkt-magnons, raw (local)")
ax[0].plot(*REF.FIG3_MIN, "x", color="k", ms=6, label="Fig. 3, read by eye")
ax[0].plot(*REF.FIG3_END, "x", color="k", ms=6)
ax[0].set_xlabel(r"$J_1S$  ($J_2S = 1$, $\kappa S = 0.01$, $T_0 = 0.1$)")
ax[0].set_ylabel(r"$J^S_y/(\nabla T)^2$, $\tau/(\hbar V T_0) = 1$")
ax[0].legend(fontsize=6.5, frameon=False)
ax[1].plot(TK, I2o, color="#1f5fa8", lw=1.8, label="qkt-magnons, transport")
ax[1].plot(TK, I2r, "o", color="#1f5fa8", ms=3.5, mfc="none", label="Eq. (18)")
ax[1].plot([20, 100], [0.165, 0.056], "x", color="k", ms=6, label="Fig. 5(b), read by eye")
ax[1].set_xlabel(r"$T_0$ (K)"); ax[1].set_ylabel(r"$I_2$ (meV K$^{-1}$, lattice constant 1)")
ax[1].set_ylim(0, None); ax[1].legend(fontsize=6.5, frameon=False)
fig.tight_layout()
folder = common.results(__file__)
fig.savefig(os.path.join(folder, "kondo2022.pdf")); fig.savefig(os.path.join(folder, "kondo2022.png"), dpi=150)
ratio = Cr[sel] / Cref[sel]
print(f"raw (local) / Eq. (10): from {ratio.min():.3f} to {ratio.max():.3f} (not a constant: see README)")
common.report(__file__, checks)
