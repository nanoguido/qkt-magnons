"""Figure and checks for the Ishizuka-Sato benchmark (reads results/data.npz written by run.py)."""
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
import reference as REF  # noqa: E402

d = common.load(__file__)
w = d["omega"]; w1, w2 = d["omega_c"]; gms = [float(x) for x in d["gammas"]]
pkg = {gm: d[f"pkg_N1600_g{gm}"] for gm in gms}                     # columns: total_x, inj_x, coh_x, vertex_x, total_y
ref = d["ref_corrected"]
band = np.abs(d[f"ref_eq10_corrected_g{gms[-1]}"]) > 1e-3 * np.abs(d[f"ref_eq10_corrected_g{gms[-1]}"]).max()
inner = (w > w1 + 0.2) & (w < w2 - 0.2)
inband = (w > w1) & (w < w2)
checks = []

# 1. same damping: package = 4 pi x Eq. (10) (corrected current element), gamma = 1/(2 tau)
for gm in gms:
    r = d[f"ref_eq10_corrected_g{gm}"]
    dev = np.max(np.abs(pkg[gm][band, 0] / r[band] - 1))
    checks.append((f"max |J_pkg / (4 pi Eq.10 corrected) - 1|, gamma = {gm}, N = 1600", dev, "< 2e-3", dev < 2e-3))
    r = d[f"ref_eq10_corrected_samegrid_g{gm}"]
    dev = np.max(np.abs(pkg[gm][band, 0] / r[band] - 1))
    checks.append((f"same k points: max |J_pkg / (4 pi Eq.10 corrected) - 1|, gamma = {gm}", dev, "< 1e-9", dev < 1e-9))
# 2. clean limit: linear extrapolation gamma -> 0 against the closed form (tau -> infinity)
J0 = 2 * pkg[0.01][:, 0] - pkg[0.02][:, 0]
dev = np.max(np.abs(J0[inner] / ref[inner] - 1))
checks.append(("max |J_pkg(gamma->0) / (4 pi sigma_corrected) - 1|, w_c1+0.2 < w < w_c2-0.2", dev, "< 5e-3", dev < 5e-3))
# 3. shift-current character: insensitive to damping, no injection, no vertex part
dev = np.max(np.abs(pkg[0.04][inner, 0] / pkg[0.01][inner, 0] - 1))
checks.append(("max |J(gamma=0.04) / J(gamma=0.01) - 1| (band interior)", dev, "< 0.06 (shift: tau^0)", dev < 0.06))
scale = np.max(np.abs(pkg[0.01][:, 0]))
inj = max(np.max(np.abs(pkg[gm][:, 1])) for gm in gms) / scale
checks.append(("max |J_injection| / max |J|", inj, "< 1e-9", inj < 1e-9))
vert = max(np.max(np.abs(pkg[gm][:, 3])) for gm in gms) / scale
checks.append(("max |J_vertex| / max |J|", vert, "== 0 (on-site vertex)", vert == 0))
jy = max(np.max(np.abs(pkg[gm][:, 4])) for gm in gms) / scale
checks.append(("max |J_y| / max |J_x|", jy, "< 1e-10 (uncoupled chains)", jy < 1e-10))
above = w >= w2 + 0.3
out = np.max(np.abs(pkg[0.01][above, 0])) / np.abs(pkg[0.01][np.argmin(np.abs(w - 0.6)), 0])
checks.append(("max |J(w >= w_c2 + 0.3)| / |J(0.6)|, gamma = 0.01", out, "< 1e-3 (no two-magnon states)", out < 1e-3))
# 4. grid convergence
c = d["pkg_N1200_g0.01"][:, 0]
dev = np.max(np.abs(c[band] / pkg[0.01][band, 0] - 1))
checks.append(("max |J(N=1200) / J(N=1600) - 1|, gamma = 0.01", dev, "< 3e-3 (grid error of N=1200: 1.6e-3)", dev < 3e-3))
# 5. selection rules (N = 400, gamma = 0.05)
b = d["sym_base"][:, 0]; sb = np.max(np.abs(b))
for name, op, crit in (("minus_delta", lambda x: x + b, "odd in delta"), ("swap_g", lambda x: x - b, "even in gA - gB"),
                       ("gA_eq_gB", lambda x: x, "zero for gA = gB"), ("delta0", lambda x: x, "zero for delta = 0"),
                       ("Ds", lambda x: x - b, "independent of h- (Ds = 0.05)")):
    v = np.max(np.abs(op(d[f"sym_{name}"][:, 0]))) / sb
    checks.append((f"selection rule: {crit}", v, "< 1e-8", v < 1e-8))
# 6. sign structure (convention free): corrected theory and package have no sign change in the band;
#    Eq. (24) as printed (and the paper's Eq. 25 / Fig. 2a) has one
nchg = lambda x: int(np.sum(np.diff(np.sign(x)) != 0))
n_pkg, n_ref, n_pr = nchg(pkg[0.01][inner, 0]), nchg(ref[inner]), nchg(d["ref_printed24"][inband])
checks.append(("sign changes in the band: package / corrected Eq.10 (paper with Eq.24 as printed: %d)" % n_pr,
               n_pkg + n_ref, "0 and 0", n_pkg == 0 and n_ref == 0))
same = bool(np.all(np.sign(pkg[0.01][inner, 0]) == np.sign(ref[inner])))
checks.append(("sign of J_pkg equals sign of 4 pi sigma_corrected (S^z current = -dH/dk)", float(same), "1", same))
# 7. the reading of the paper (reference only)
wt = np.linspace(w1 + 1e-3, w2 - 1e-3, 400)
v = np.max(np.abs(REF.eq25_misprints_fixed(wt) - REF.sigma_clean(wt, printed=True))) / np.max(np.abs(REF.sigma_clean(wt, printed=True)))
checks.append(("Eq. 25 (misprints fixed) = Eq. 10 with Eq. 24 as printed", v, "< 1e-10", v < 1e-10))
e = REF.current_check(np.linspace(-3.1, 3.1, 63))
checks.append(("corrected J_ab = -T^dag dH/dk T (Eqs. 15, 18, 19)", e["offdiag_corrected"], "< 1e-8", e["offdiag_corrected"] < 1e-8))
dw = 1e-5
a1 = abs(REF.sigma_corrected(w1 + dw)[0] / REF.eq28(w1 + dw) - (-1)); a2 = abs(REF.sigma_corrected(w2 - dw)[0] / REF.eq29(w2 - dw) - 1)
checks.append(("edge limits of sigma_corrected vs Eqs. 28 (x -1), 29 (x +1)", max(a1, a2), "< 1e-3", max(a1, a2) < 1e-3))

# ------------------------------------------------------------------ figure
fig, ax = plt.subplots(1, 2, figsize=(7.6, 3.2))
blue = {0.04: "#9cc3e6", 0.02: "#4a8fcf", 0.01: "#0b3d7a"}
for gm in gms:
    ax[0].plot(w, pkg[gm][:, 0], color=blue[gm], lw=1.6, label=fr"qkt-magnons, $\gamma={gm}$")
ax[0].plot(w[inband], ref[inband], "k--", lw=1.0, label=r"$4\pi\,\sigma$, Eq. (10), $J_{\alpha\beta}$ corrected")
ax[0].plot(w[inband], d["ref_printed24"][inband], ":", color="0.45", lw=1.2, label=r"$4\pi\,\sigma$, Eq. (24) as printed")
ax[0].axhline(0, color="0.8", lw=0.6)
for x in (w1, w2):
    ax[0].axvline(x, color="0.85", lw=0.6)
ax[0].set_yscale("symlog", linthresh=1e-2)
ax[0].set_xlabel(r"$\omega/J$"); ax[0].set_ylabel(r"$J^z_x$ per cell ($|h_\omega|=1$)")
ax[0].legend(fontsize=6, frameon=False)
for gm in gms:
    r = d[f"ref_eq10_corrected_g{gm}"]
    ax[1].plot(w[band], pkg[gm][band, 0] / r[band] - 1, color=blue[gm], lw=1.4, label=fr"$\gamma={gm}$")
ax[1].set_xlabel(r"$\omega/J$"); ax[1].set_ylabel(r"$J_{\rm pkg}/(4\pi\,\sigma_{\rm Eq.10}) - 1$")
ax[1].legend(fontsize=7, frameon=False)
fig.tight_layout()
folder = common.results(__file__)
fig.savefig(os.path.join(folder, "ishizuka2019.pdf")); fig.savefig(os.path.join(folder, "ishizuka2019.png"), dpi=150)
common.report(__file__, checks)
