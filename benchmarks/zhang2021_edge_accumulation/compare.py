"""Figure and checks of the virtual edge-accumulation experiment (reads results/data.npz written by run.py)."""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import common  # noqa: E402


def sign_change(T, a):
    """Temperatures where a(T) changes sign (linear interpolation)."""
    i = np.where(np.sign(a[:-1]) != np.sign(a[1:]))[0]
    return [float(T[k] - a[k] * (T[k + 1] - T[k]) / (a[k + 1] - a[k])) for k in i]


def checks_from(d):
    out = []
    for i, (em, ee) in enumerate(d["eta"]):
        dv = max(np.max(np.abs(d[f"Vw_here_{i}"] / d[f"Vw_ref_{i}"] - 1)),
                 np.max(np.abs(d[f"Vd_here_{i}"] / d[f"Vd_ref_{i}"] - 1)))
        out.append((f"ISHE voltage vs Eq. (5), eta_m = {em:g}, eta_e = {ee:g} (w and d scans)", dv, "< 1e-9", dv < 1e-9))
        b = abs(d[f"Vw_here_{i}"][0] / d[f"Vball_{i}"][0] - 1)
        crit = 3 * em * d["WL"][0]
        out.append((f"ballistic limit at w = {d['WL'][0]:g} lambda_m, eta_m = {em:g}", b, f"< 3 eta_m w/lambda = {crit:.2g}",
                    b < crit))
        e6 = abs(float(d[f"Vdiff_here_{i}"] / d[f"Vdiff_ref_{i}"]) - 1)
        out.append((f"diffusive limit Eq. (6), eta_m = {em:g}", e6, "< 1e-6", e6 < 1e-6))
    out.append(("position of the maximum of V(d), eta_m = eta_e = 16, w = 5 lambda_m (d/lambda_e)",
                float(d["d_max_16"]), "reported (Fig. 2: maximum at d ~ lambda_e)", 0.5 < d["d_max_16"] < 3))
    pr = np.max(np.abs(d["prof_here"] - d["prof_ref"]))
    out.append(("open-edge profile vs Eq. (8), w = 5 lambda_m", pr, "< 1e-12", pr < 1e-12))
    eh = d["edge_here"]
    out.append(("edge spin density per layer, d_xT = 0.1 and 1 K/um (hbar/m^2)", eh,
                "overlaps 1e13 ... 1e14 (text)", (eh.max() >= 1e13) and (eh.min() <= 1e14)))
    out.append(("same, against the formula of reference.py", np.max(np.abs(eh / d["edge_ref"] - 1)), "< 1e-12",
                np.max(np.abs(eh / d["edge_ref"] - 1)) < 1e-12))
    T = d["TK_used"]
    for D2 in d["D2"]:
        ts = sign_change(T, d[f"mnps3_{D2}_alpha"])
        out.append((f"MnPS3, D2 = {D2:g} meV: sign change of alpha^s_xy and V_ISHE (K)", ts if ts else [np.nan],
                    "reported; Shiomi et al.: sign change of the Pt signal between ~15 and ~30 K", True))
        vmax = float(np.max(np.abs(d[f"mnps3_{D2}_V"])))
        out.append((f"MnPS3, D2 = {D2:g} meV: max |V_ISHE| (V), 1 K/mm, side Pt 55 nm x 4 mm", vmax,
                    "reported (Shiomi et al.: at most several tens of nV, top contacts)", True))
    return out


if __name__ == "__main__":
    d = common.load(__file__)
    common.report(__file__, checks_from(d))
    fig, ax = plt.subplots(1, 4, figsize=(14, 3.2))
    ax[0].semilogx(d["WL"], d["Vw_ref_0"], "-", color="0.3", label="Eq. (5)")
    ax[0].semilogx(d["WL"], d["Vw_here_0"], "o", ms=3, color="tab:blue", label="here")
    ax[0].set_xlabel(r"$w/\lambda_m$"); ax[0].set_ylabel("V (Fig. 2 units)"); ax[0].legend(fontsize=7)
    ax[1].semilogx(d["DL"], d["Vd_ref_0"], "-", color="0.3"); ax[1].semilogx(d["DL"], d["Vd_here_0"], "o", ms=3, color="tab:blue")
    ax[1].set_xlabel(r"$d/\lambda_e$")
    ax[2].plot(d["y"], d["prof_ref"], "-", color="0.3"); ax[2].plot(d["y"], d["prof_here"], "o", ms=3, color="tab:blue")
    ax[2].set_xlabel(r"$y/\lambda_m$"); ax[2].set_ylabel(r"$\rho_s$ (Fig. 3 units)")
    for D2, c in zip(d["D2"], ("tab:blue", "navy")):
        ax[3].plot(d["TK_used"], d[f"mnps3_{D2}_V"] * 1e12, "o-", color=c, label=f"D2 = {D2:g} meV")
    ax[3].axhline(0, color="0.6", lw=0.6); ax[3].set_xlabel("T (K)"); ax[3].set_ylabel(r"$V_{ISHE}$ (pV)")
    ax[3].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(common.results(__file__), "edge_accumulation.pdf"))
