"""Figure and acceptance checks for the LSSE benchmark (CPBDW Sec. III D, Fig. 11; FM and AFM with the engine)."""
import json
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
meta = json.load(open(os.path.join(common.results(__file__), "meta.json")))
quick = bool(meta.get("inputs", meta).get("quick", False))
checks = []

# Fig. 11
x, ours, eq30 = d["x"], d["sse_ours"], d["sse_eq30"]
tanh_corr = np.tanh(REF.T_PT / (2 * REF.LAMBDA_S))               # finite-thickness Pt factor kept by lsse_1d
dev = np.max(np.abs(ours / (eq30 * tanh_corr) - 1))
checks.append(("exact 1D vs Eq. 30 (x tanh(t/2l_s) of the finite Pt film), max rel. dev.", dev,
               "< 1e-3 (remaining: tanh(t/l_s) in G_N)", dev < 1e-3))
sat = ours[-1]
checks.append(("saturation sigma_SSE (uV/K)", sat * 1e6, "0.1 - 1 uV/K (text)",
               REF.SATURATION_RANGE[0] < sat < REF.SATURATION_RANGE[1]))
checks.append(("Eq. 32 transparent saturation (uV/K)", d["sat_transparent"] * 1e6,
               "equals saturation within 2 % (g_s l_m >> sigma_m for Table II)", abs(sat / d["sat_transparent"] - 1) < 0.02))
x_half = np.interp(0.5 * sat, ours, x)
checks.append(("d / l_m at half saturation", x_half, "order 1: saturation on the scale l_m (Fig. 11)", 0.3 < x_half < 3))
gs, sw = d["gs_sweep"], d["sat_sweep"]
op = REF.sigma_sse_opaque(gs=gs[0]) * tanh_corr
checks.append(("opaque limit (g_s = 1e8): saturation / Eq. 31", sw[0] / op, "1 within 1 %", abs(sw[0] / op - 1) < 0.01))
lo = x < 0.02
p2 = np.polyfit(np.log(x[lo]), np.log(ours[lo]), 1)[0]
checks.append(("thin film power law (d << l_m)", p2, "2 (sigma_SSE ~ d^2)", abs(p2 - 2) < 0.05))

# FM vs temperature (engine)
fp, fm = d["fm+_sigma_sse"], d["fm-_sigma_sse"]
checks.append(("FM: sigma_SSE(-M) / sigma_SSE(+M)", np.max(np.abs(fm / fp + 1)), "-1 (odd in M), dev < 1e-10",
               np.max(np.abs(fm / fp + 1)) < 1e-10))
checks.append(("FM: sigma_SSE grows with T (30 -> 300 K)", fp[-1] / fp[0], "> 1", fp[-1] / fp[0] > 1))

# AFM vs field (engine)
B = d["afm_B"]
for T in d["afm_T"]:
    L, ok_s, gap = d[f"afm_L_T{T:g}"], d[f"afm_spin_conserved_T{T:g}"].astype(bool), d[f"afm_gap_T{T:g}"]
    coll = ok_s
    checks.append((f"AFM {T:g} K: L(B = 0) / max|L|", abs(L[0]) / np.nanmax(np.abs(L[coll])), "0 (symmetry)",
                   abs(L[0]) < 1e-10 * np.nanmax(np.abs(L[coll]))))
    mono = np.all(np.diff(np.abs(L[coll])) > 0)
    checks.append((f"AFM {T:g} K: |L| increases towards the spin-flop", float(mono),
                   "1 (lower mode softens: gap = gap0 - B)", mono))
    lin = np.max(np.abs(gap[coll] - (gap[0] - B[coll])))
    checks.append((f"AFM {T:g} K: gap0 - B in the collinear phase (meV)", lin, "< 1e-6", lin < 1e-6))
    checks.append((f"AFM {T:g} K: fields flagged as canted (spin not conserved)", B[~ok_s],
                   "the fields above the spin-flop (reported)", (~ok_s).any() and np.all(B[~ok_s] > B[ok_s].max())))
common.report(__file__, checks)
print("(quick local run)" if quick else "(full run)")

fig, ax = plt.subplots(1, 3, figsize=(11, 3.2))
ax[0].plot(x, ours * 1e6, color="C1", label="exact 1D (this package)")
ax[0].plot(x, eq30 * 1e6, "k:", label="Eq. 30")
ax[0].set_xscale("log"); ax[0].set_xlabel(r"$d / \ell_m$"); ax[0].set_ylabel(r"$\sigma_{SSE}$ ($\mu$V/K)")
ax[0].set_title("CPBDW Fig. 11", fontsize=9); ax[0].legend(fontsize=7)
TK = d["fm+_T"]
ax[1].plot(TK, fp * 1e9, "o-", color="C1", ms=3, label="+M")
ax[1].plot(TK, fm * 1e9, "s--", color="C1", ms=3, label="-M")
ax[1].set_xlabel("T (K)"); ax[1].set_ylabel(r"$\sigma_{SSE}$ (nV/K)"); ax[1].legend(fontsize=7)
ax[1].set_title("FM stand-in, 1 um film (engine)", fontsize=9)
for i, T in enumerate(d["afm_T"]):
    s = d[f"afm_sigma_sse_T{T:g}"]
    ax[2].plot(B / 0.1158, s * 1e9, "o-", ms=3, color=plt.cm.Blues(0.5 + 0.2 * i), label=f"{T:g} K")
ax[2].set_xlabel("B (T, g = 2)"); ax[2].set_ylabel(r"$\sigma_{SSE}$ (nV/K)"); ax[2].legend(fontsize=7)
ax[2].set_title("AFM (MnPS3 exchange): collinear phase", fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(common.results(__file__), "cornelissen2016_lsse.pdf"))
fig.savefig(os.path.join(common.results(__file__), "cornelissen2016_lsse.png"), dpi=150)
