"""Figure and checks for the Ghader (2021) bilayer benchmark (reads results/data.npz written by run.py)."""
import collections
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
import common  # noqa: E402
import run as RUN  # noqa: E402

d = common.load(__file__)
checks = []
add = lambda name, value, crit, ok: checks.append((name, value, crit, bool(ok)))

# ---------------------------------------------------------------- 1. Hamiltonians
err = d["spectrum_err"]
add("bands: max |pkg - paper matrix| over 9 parameter sets ([layers] or explicit)", err[:, 0].max(), "< 1e-10",
    err[:, 0].max() < 1e-10)
add("bands: max |explicit-bond model - paper matrix|", err[:, 1].max(), "< 1e-10", err[:, 1].max() < 1e-10)
dmi_cases = [i for i, c in enumerate(RUN.SPECTRUM_CASES) if c[2] != 0 and c[3] != 0]
v = d["spectrum_err_other_D_sign"][dmi_cases].min()
add("bands with D_pkg = +D (wrong sign), cases with D and U", v, "> 0.05 (the DMI sign is fixed by the spectra)",
    v > 0.05)
add("Berry curvature: max relative |pkg - Kubo on paper matrix|", d["curvature_err"].max(), "< 1e-7",
    d["curvature_err"].max() < 1e-7)
add("paper matrices are sigma3-pseudo-Hermitian (FM, LAFM AB)", max(d["pseudo_herm_fm"], d["pseudo_herm_lafm"]),
    "< 1e-14", max(d["pseudo_herm_fm"], d["pseudo_herm_lafm"]) < 1e-14)
add("FM AB, corrected interlayer blocks: Goldstone mode at A = U = K = D = 0", d["goldstone_corrected"], "< 1e-10",
    abs(d["goldstone_corrected"]) < 1e-10)
add("FM AB, interlayer blocks as printed: lowest band at Gamma (no Goldstone mode)", d["goldstone_printed"],
    "> 1e-3 (printed F12/F21 swapped, README)", d["goldstone_printed"] > 1e-3)
for fig in ("Fig. 2a", "Fig. 3a"):
    dev = np.abs(d[f"bands_{fig}_ours"] - d[f"bands_{fig}_fig"]).max()
    add(f"{fig}: bands at Gamma, K, M vs values read from the plot", dev, "< 0.1 (reading)", dev < 0.1)

# ---------------------------------------------------------------- 2. Chern numbers
labels, paper = d["chern_labels"], d["chern_paper"]
gaps = d["chern_gaps"].min(axis=1)
Nk = max(int(k.split("_N")[1]) for k in d if k.startswith("chern_kubo_N"))
for i, lab in enumerate(labels):
    fhs, ref = d["chern_fhs_pkg"][i], d["chern_ref"][i]
    dev = max(np.abs(fhs - paper[i]).max(), np.abs(ref - paper[i]).max())
    add(f"Chern {lab}: package eigenvectors (FHS) and reference = paper {paper[i].tolist()}", dev, "< 0.05",
        dev < 0.05)
kubo = d[f"chern_kubo_N{Nk}"]
sel = gaps > 0.06
dev = np.abs(kubo[sel] - paper[sel]).max()
add(f"Chern (package Kubo sum, N = {Nk}) = paper, the {sel.sum()} points with min gap > 0.06", dev, "< 0.1",
    dev < 0.1)

# path of Figs. 2b / 2e
uc = d["path_u_closings"]
ok = len(uc) == len(RUN.FIG2E_U)
dev = np.abs(uc - RUN.FIG2E_U).max() if ok else np.inf
add("Fig. 2e: u of the 5 phase boundaries along the path vs dotted lines", dev, "5 closings, each within 0.03",
    ok and dev < 0.03)
seq = {"I": [0, -2, 0, 2], "II": [0, -2, 1, 1], "III": [-1, -1, 1, 1], "IV": [-1, 1, -1, 1], "V": [0, 0, -1, 1],
       "VI": [0, 0, 0, 0]}
exp = np.array([seq[p] for p in RUN.FIG2E_PHASES])
dev = np.abs(d["path_chern"] - exp).max() if d["path_chern"].shape == exp.shape else np.inf
add("Fig. 2e: phase sequence VI, V, IV, III, II, I along the path (Chern vectors between closings)", dev, "< 0.05",
    dev < 0.05)

# scans
PAPER_SETS = {"fig2b": [seq[k] for k in seq],
              "fig4a": [[-1, 1, 1, -1], [-1, 2, 0, -1], [-1, -1, 3, -1], [0, -2, 3, -1], [0, -2, 2, 0], [0, 1, -1, 0],
                        [0, 0, 0, 0]],
              "fig4b": [[-1, 1, 1, -1], [-1, 2, 0, -1]]}
for name, S in PAPER_SETS.items():
    ch = d[f"scan_{name}_chern"].reshape(-1, 4); ok_pts = ~np.isnan(ch[:, 0])
    found = collections.Counter(tuple(int(x) for x in v) for v in ch[ok_pts])
    inset = sum(n for v, n in found.items() if list(v) in S) / max(1, sum(found.values()))
    missing = [s for s in S if tuple(s) not in found]
    add(f"scan {name}: fraction of gapped grid points carrying one of the paper's Chern vectors", inset, ">= 0.9",
        inset >= 0.9)
    add(f"scan {name}: number of the paper's phases not found on the grid", len(missing),
        "0" + (" (no trivial phase: Fig. 4b)" if name == "fig4b" else ""), len(missing) == 0)

# ---------------------------------------------------------------- 3. gap closings
add("LAFM U model (Fig. 3a): gap eps3 - eps2 at +-K", min(d["unp_gap_K"], d["unp_gap_mK"]), "> 0.1 (gapped at +-K)",
    min(d["unp_gap_K"], d["unp_gap_mK"]) > 0.1)
g_line = max(d["unp_gap_KG"], d["unp_gap_MK"])
add("Fig. 3a: crossings eps2 = eps3 on K-Gamma and M-K (the arrows)", g_line, "< 1e-6", g_line < 1e-6)
add("Fig. 3a: crossing loop inside the disk |p - K| < 0.7/a", d["unp_r"].max(), "< 0.7", d["unp_r"].max() < 0.7)
add("documented discrepancy: eps2 = eps3 on a closed loop around K (72 directions), not at isolated UNPs",
    d["unp_gap"].max(), "< 1e-6 (README: opposite S^z sectors cross)", d["unp_gap"].max() < 1e-6)
w = d["unp_sector_up_weight_eps2_eps3"]
add("eps2 and eps3 inside the loop belong to opposite S^z sectors (weight on the layer-1 sector)", np.abs(w - [0, 1]).max(),
    "< 1e-6", np.abs(w - [0, 1]).max() < 1e-6)
add("with K = 0.3J (S^z broken) the loop is gapped: min gap along the 72 rays", d["unpK03_gap"].min(), "> 1e-5",
    d["unpK03_gap"].min() > 1e-5)
U, gm = d["fig3b_U"], d["fig3b_gap"]
Uc = U[np.argmax(gm < 1e-3)]
add("Fig. 3b: end of the gapped region at |Jp| = 0.4J", Uc, f"|U_c - {RUN.FIG3B_UC}| < 0.03 (reading)",
    abs(Uc - RUN.FIG3B_UC) < 0.03)
for name in RUN.FIG3C_LINES:
    ours, fig = d[f"fig3c_line_{name}"]
    add(f"Fig. 3c line {name}: D", ours, f"|D - {fig}| < 0.005 (reading)", abs(ours - fig) < 0.005)
offs = np.array([d[f"fig4a_line_{n}"][1] - d[f"fig4a_line_{n}"][0] for n in RUN.FIG4A_LINES])
add("documented discrepancy: Fig. 4a +K manifolds (pink, green) lie higher in K than computed", offs.mean(),
    "0.05 < mean offset < 0.15 (README)", 0.05 < offs.mean() < 0.15)

# ---------------------------------------------------------------- 4. conductivities
T = d["T"]
Np = max(int(k.split("_N")[1].split("_")[0]) for k in d if k.startswith("kxy_pkg_N"))
Nr = max(int(k.split("_N")[1].split("_")[0]) for k in d if k.startswith("kxy_ref_sigma3_N"))
for tag in RUN.KAPPA_POINTS:
    p = d[f"kxy_pkg_N{Np}_{tag}"]; r = d[f"kxy_ref_sigma3_N{Nr}_{tag}"]
    dev = np.max(np.abs(p - r)) / np.max(np.abs(r))
    add(f"kappa_xy(T) {tag}: max |package (N = {Np}) - Eq. (6) on reference curvature (N = {Nr})| / max |kappa|", dev,
        "< 5e-3", dev < 5e-3)
k2c, k2d, kI = (d[f"kxy_pkg_N{Np}_{t}"][-1] for t in ("Fig2c", "Fig2d", "phaseI_u=pi/2"))
add("trivial phase VI (Fig. 2c parameters, all C = 0): kappa_xy at the highest T", k2c, "< -1e-3 (finite, negative "
    "as in Fig. 2e)", k2c < -1e-3)
add("phase I (U = 0, K = 2.8J, end of the path): kappa_xy at the highest T", kI, "< 0 (Fig. 2e)", kI < 0)
add("documented discrepancy: Fig. 2d parameters (K = 0.2J), kappa_xy / kappa_xy(Fig. 2c)", k2d / k2c,
    "> 0.05: finite, not zero as stated (README)", k2d / k2c > 0.05)
b2c, b2d = d["curv4_pmK_Fig2c"], d["curv4_pmK_Fig2d"]
add("Fig. 2c: curvature of eps4 at +K and -K of opposite sign, unequal (|ratio| - 1)", abs(b2c[0] / b2c[1]) - 1,
    "opposite signs, | |ratio| - 1 | > 0.3", b2c[0] * b2c[1] < 0 and abs(abs(b2c[0] / b2c[1]) - 1) > 0.3)
add("Fig. 2d: curvature of eps4 at +K and -K of opposite sign, nearly equal (|ratio| - 1)", abs(b2d[0] / b2d[1]) - 1,
    "opposite signs, | |ratio| - 1 | < 0.1", b2d[0] * b2d[1] < 0 and abs(abs(b2d[0] / b2d[1]) - 1) < 0.1)

# ---------------------------------------------------------------- figure
fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.3))
cmap = plt.get_cmap("tab20")
for a, name, title in zip(ax[:2], ("fig2b", "fig4a"), ("FM K+U, $J_\\perp=0.2J$ (Fig. 2b)",
                                                       "LAFM K+U, $J_\\perp=-0.3J$ (Fig. 4a)")):
    ch = d[f"scan_{name}_chern"]; Us, Ks = d[f"scan_{name}_U"], d[f"scan_{name}_K"]
    S = PAPER_SETS[name]
    idx = np.full(ch.shape[:2], np.nan)
    for i in range(ch.shape[0]):
        for j in range(ch.shape[1]):
            if not np.isnan(ch[i, j, 0]):
                v = ch[i, j].astype(int).tolist()
                idx[i, j] = S.index(v) if v in S else len(S)
    a.pcolormesh(Us, Ks, idx.T, cmap=cmap, vmin=0, vmax=20, shading="nearest")
    for (u, k), (lab, _) in getattr(RUN, name.upper())["points"].items():
        a.text(u, k, lab.split(" ")[0], ha="center", va="center", fontsize=8)
    a.set_xlabel("$U/JS$"); a.set_ylabel("$K/J$"); a.set_title(title, fontsize=8)
for tag, c in zip(RUN.KAPPA_POINTS, ("#e08a2c", "#f2b872", "#9c5a12")):
    ax[2].plot(T, d[f"kxy_pkg_N{Np}_{tag}"], color=c, lw=1.6, label=f"qkt-magnons {tag}")
    ax[2].plot(T, d[f"kxy_ref_sigma3_N{Nr}_{tag}"], "o", color=c, ms=3.5, mfc="none")
ax[2].set_xscale("log"); ax[2].set_xlabel("$k_BT/JS$"); ax[2].set_ylabel("$\\kappa_{xy}$ per area ($k_B^2/\\hbar$)")
ax[2].set_title("circles: Eq. (6) on the paper's matrix", fontsize=8); ax[2].legend(fontsize=6, frameon=False)
fig.tight_layout()
folder = common.results(__file__)
fig.savefig(os.path.join(folder, "ghader2021.pdf")); fig.savefig(os.path.join(folder, "ghader2021.png"), dpi=150)
common.report(__file__, checks)
