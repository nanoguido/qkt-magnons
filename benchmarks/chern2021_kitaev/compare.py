"""Figure and checks for the Chern-Zhang-Kim benchmark (reads results/data.npz written by run.py)."""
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
TK, phi = d["TK"], d["phi_deg"]
checks = []
add = lambda name, v, crit, ok: checks.append((name, v, crit, bool(ok)))

# --- package against the independent reference (acceptance)
add("frame: kitaev_axes(180) maps a, b, c to x, y, z", d["frame_err"], "< 1e-12", d["frame_err"] < 1e-12)
add("bands vs Eq. (S3), max error", d["band_err"].max(), "< 1e-10", d["band_err"].max() < 1e-10)
add("Berry curvature vs Eq. (S3) (physical phases), max error", d["curv_err"].max(), "< 1e-6",
    d["curv_err"].max() < 1e-6)
for s in (1, 2):
    ours, ref = d[f"kT_set{s}_+a"], d[f"ref_bond_set{s}"]
    dev = np.max(np.abs(ours - ref)) / np.max(np.abs(ref))
    add(f"kappa/T(+a) vs reference (physical phases), set {s}", dev, "max |diff| / max |ref| < 5e-3", dev < 5e-3)
    conv = np.max(np.abs(ours - d[f"kT_check_set{s}_+a"])) / np.max(np.abs(ours))
    tol = 1e-3 if s == 1 else 5e-3
    add(f"k-grid convergence of kappa/T(+a) (main vs check grid), set {s}", conv, f"< {tol}", conv < tol)
c_ours, c_ref = d["cell_ours"], d["cell_ref"]
add("kappa/T independent of the unit cell (package, two cells)", abs(c_ours[0] - c_ours[1]), "< 1e-10",
    abs(c_ours[0] - c_ours[1]) < 1e-10)
add("package = reference with physical phases (T = 10 K)", abs(c_ours[0] / c_ref[0] - 1), "< 5e-3",
    abs(c_ours[0] / c_ref[0] - 1) < 5e-3)
add("cell phases of Eq. (S3) depend on the cell: cell / cell_x - 1", c_ref[1] / c_ref[2] - 1,
    "> 0.05 (a choice, not physics)", abs(c_ref[1] / c_ref[2] - 1) > 0.05)
for tab in ("I", "II"):
    table = REF.TABLE_I if tab == "I" else REF.TABLE_II
    dev = np.abs(d[f"table{tab}_ours"] - table[:, 1:]).max()
    add(f"relaxed partially polarized state vs PRB 103, 174402 Table {tab}", dev, "< 2e-6 (6 printed digits)",
        dev < 2e-6)

# --- convention-independent claims of the paper (acceptance)
for s in (1, 2):
    for name, lower in (("+a", -1), ("-a", 1)):
        c, cr = d[f"chern_set{s}_{name}"], d[f"chern_ref_set{s}_{name}"]
        tol = 0.02 if s == 1 else 0.05                       # set 2: nearly touching bands, point sampling
        ok = abs(c[0] - lower) < tol and abs(c[1] + lower) < tol
        add(f"Chern numbers (lower, upper), field {name}, set {s}", c, f"({lower:+d}, {-lower:+d}) +- {tol}", ok)
        ok = abs(cr[0] - lower) < 1e-6 and abs(cr[1] + lower) < 1e-6
        add(f"Chern numbers, reference (plaquette fluxes), field {name}, set {s}", cr, f"({lower:+d}, {-lower:+d})", ok)
    add(f"band touching for the field along b, set {s}: minimum gap", d[f"gap_b_set{s}"],
        "< 1e-8 (Chern numbers undefined; paper: 'zero')", d[f"gap_b_set{s}"] < 1e-8)
    kp, km, kb = d[f"kT_set{s}_+a"], d[f"kT_set{s}_-a"], d[f"kT_set{s}_b"]
    t1 = np.max(np.abs(kp + km)) / np.max(np.abs(kp))
    add(f"Theorem 1: kappa(-a) = -kappa(+a), set {s}", t1, "< 1e-8", t1 < 1e-8)
    t2 = np.max(np.abs(kb)) / np.max(np.abs(kp))
    add(f"Theorem 2: kappa(b) = 0, set {s}", t2, "max |kappa(b)| / max |kappa(a)| < 1e-3", t2 < 1e-3)
    A = d[f"angle_set{s}"]                                    # (phi, T)
    sc = np.max(np.abs(A))
    i180 = np.searchsorted(phi, (phi + 180) % 360); i120 = np.searchsorted(phi, (phi + 120) % 360)
    imir = np.searchsorted(phi, (-phi) % 360)
    rev = np.max(np.abs(A + A[i180])) / sc
    add(f"field reversal kappa(phi + 180) = -kappa(phi), all phi, set {s}", rev, "< 1e-8", rev < 1e-8)
    tol = 2e-3 if s == 1 else 5e-3                           # set 2: k grid not C3 symmetric, sharper peaks
    c3 = np.max(np.abs(A - A[i120])) / sc
    add(f"C3: kappa(phi + 120) = kappa(phi), set {s}", c3, f"< {tol}", c3 < tol)
    mir = np.max(np.abs(A - A[imir])) / sc
    add(f"C2(b) x reversal: kappa(-phi) = kappa(phi), set {s}", mir, f"< {tol}", mir < tol)
    zeros = np.isclose((phi - 30) % 60, 0)
    z = np.max(np.abs(A[zeros])) / sc
    add(f"zeros for fields along the bonds (phi = 30 + 60 n), set {s}", z, f"< {tol}", z < tol)
    conv = np.max(np.abs(A - d[f"angle_check_set{s}"])) / sc
    add(f"k-grid convergence of the angle sweep (main vs check grid), set {s}", conv, "< 5e-3", conv < 5e-3)
    add(f"polarized state stable at every angle (LSWT), set {s}: min energy", d[f"angle_emin_set{s}"].min(),
        "> 0", d[f"angle_emin_set{s}"].min() > 0)
# absolute sign (needs the frame and kappa conventions fixed, README): their Fig. 2(a): kappa(+a) > 0
k1 = d["kT_set1_+a"][TK >= 2]
add("sign: kappa(+a) > 0 for T >= 2 K, set 1 (Fig. 2a)", k1.min(), "> 0", k1.min() > 0)
A1 = d["angle_set1"]
add("sign: kappa(phi = 0) > 0 and kappa(phi = 60) < 0 at 5, 10, 15 K, set 1", A1[0].min(), "> 0",
    A1[0].min() > 0 and A1[np.searchsorted(phi, 60.0)].max() < 0)

# --- magnitudes against their Fig. 2 (documented discrepancies; the rows check the diagnosis in the README)
lit = d["ref_literal_at_fig2_set1"]
dev = np.max(np.abs(lit - REF.FIG2A))
add("Eq. (S3) as printed (cell phases, Zeeman entry h) vs Fig. 2(a), max |diff|", dev,
    "< 0.008 (digitizing error 0.003): explains Fig. 2(a)", dev < 0.008)
plateau = REF.FIG2A_T >= 12
ratio = np.mean(d["ours_at_fig2_set1"][plateau] / REF.FIG2A[plateau])
add("documented discrepancy: physical kappa/T / Fig. 2(a) on the plateau (T >= 12 K)", ratio,
    "0.73 +- 0.03 (README: gauge and Zeeman factor of Eq. S3)", abs(ratio - 0.73) < 0.03)
k2 = d["ours_at_fig2_set2"]
win = (REF.FIG2B_T > 4) & (REF.FIG2B_T < 9)
add("documented discrepancy: set 2, physical kappa/T(+a) < 0 for 4 K < T < 9 K (Fig. 2b: > 0)", k2[win].max(),
    "< 0 (unexplained, README)", k2[win].max() < 0)

# --- figure
fig, ax = plt.subplots(1, 3, figsize=(11.0, 3.3))
for j, s in enumerate((1, 2)):
    a = ax[j]
    a.plot(TK, d[f"kT_set{s}_+a"], color="#1f5fa8", lw=1.8, label="qkt-magnons, +a")
    a.plot(TK, d[f"kT_set{s}_-a"], color="#c03a2b", lw=1.8, label="qkt-magnons, -a")
    a.plot(TK, d[f"kT_set{s}_b"], color="0.4", lw=1.2, label="qkt-magnons, b")
    a.plot(TK, d[f"ref_bond_set{s}"], "o", color="#1f5fa8", ms=3, mfc="none", label="Eq. (S3), physical phases")
    a.plot(TK, d[f"ref_literal_set{s}"], "--", color="#2a9d3a", lw=1.2, label="Eq. (S3) as printed")
    TF, VF = (REF.FIG2A_T, REF.FIG2A) if s == 1 else (REF.FIG2B_T, REF.FIG2B)
    a.plot(TF, VF, "s", color="#2a9d3a", ms=3.5, label="their Fig. 2 (digitized)")
    a.axhline(0, color="k", lw=0.5)
    a.set_xlabel("T (K),  |K| = 80 K"); a.set_ylabel(r"$\kappa^{2D}_{xy}/T$  ($\pi k_B^2/6\hbar$)")
    K, G, Gp = (-1, 0.2, -0.02) if s == 1 else (-1, 0.4, -0.04)
    a.set_title(rf"$(K,\Gamma,\Gamma')=({K},{G},{Gp})$", fontsize=8)
ax[0].legend(fontsize=6, frameon=False)
for s, col in ((1, "#1f5fa8"), (2, "#e07b1a")):
    A = d[f"angle_set{s}"]
    j = 1                                                      # T = 10 K
    ax[2].plot(phi, A[:, j] / np.max(np.abs(A[:, j])), "o-", color=col, ms=2.5, lw=1,
               label=f"set {s}, T = {d['TK_angle'][j]:.0f} K")
for z in range(30, 360, 60):
    ax[2].axvline(z, color="0.8", lw=0.6)
ax[2].set_xlabel(r"field angle from $a$ (deg)"); ax[2].set_ylabel(r"$\kappa_{xy}/\max|\kappa_{xy}|$")
ax[2].set_title("grey: bond directions", fontsize=8); ax[2].legend(fontsize=6, frameon=False)
fig.tight_layout()
folder = common.results(__file__)
fig.savefig(os.path.join(folder, "chern2021.pdf")); fig.savefig(os.path.join(folder, "chern2021.png"), dpi=150)
common.report(__file__, checks)
