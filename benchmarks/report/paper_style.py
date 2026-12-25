"""
Our converged results drawn on the axes of the papers' figures (same quantity, units, linear/log scales and
ranges), from benchmarks/<case>/results/data.npz.  Output: report/ours_<paper>_fig<N>.pdf/.png.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

B = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ours")
os.makedirs(OUT, exist_ok=True)
load = lambda c: np.load(os.path.join(B, c, "results", "data.npz"))


def save(fig, name):
    fig.tight_layout(); fig.savefig(os.path.join(OUT, name + ".pdf")); fig.savefig(os.path.join(OUT, name + ".png"), dpi=150)
    plt.close(fig)


def zyuzin_fig2():
    """Their Fig. 2 (left): alpha^s_xy 2 pi / k_B vs k_BT/SJ, linear, 0-1.7, single layer."""
    d = load("zyuzin2016_spin_nernst"); T = d["T"]; sel = T <= 1.75
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    for D, c in ((0.1, "red"), (0.2, "blue")):
        a = -2 * np.pi * d[f"ours_D{D}"][sel]                      # sign: their curves are positive
        ax.plot(T[sel], a, color=c, lw=2, label=f"ours, D={D}J")
        ax.plot(T[sel], 2 * a, color=c, lw=1, ls="--", label=f"2 x ours (their counting)")
    ax.set_xlim(0, 1.75); ax.set_ylim(0, 0.17); ax.set_yticks([0.05, 0.10, 0.15])
    ax.set_xlabel(r"$k_BT/SJ$"); ax.set_ylabel(r"$\alpha^s_{xy}\,2\pi/k_B$"); ax.legend(fontsize=6, frameon=False)
    save(fig, "zyuzin2016_fig2")


def owerre_fig3():
    """Their Fig. 3: (a) kappa_xy vs T, linear 0-10; (b) log-log of -kappa_xy, T = 0.1-10."""
    d = load("owerre2016_honeycomb_fm"); T = d["T"]; k = -d["hall_mm"]            # their sign: kappa < 0
    kinf = -d["kinf_eq13"]
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
    ax[0].plot(T, k, "b", lw=1.5, label=r"ours $\kappa^{xy}$"); ax[0].axhline(kinf, color="b", ls="--", label=r"Eq. (13) $\kappa^{xy}_\infty$")
    ax[0].set_xlim(0, 10); ax[0].set_ylim(-0.4, 0); ax[0].set_xlabel("$T$"); ax[0].set_ylabel(r"$\kappa^{xy}$"); ax[0].legend(fontsize=7)
    ax[1].loglog(T, -k, "b", lw=1.5, label=r"ours $-\kappa^{xy}$"); ax[1].axhline(-kinf, color="b", ls="--", label=r"Eq. (13)")
    ax[1].set_xlim(0.1, 10); ax[1].set_ylim(1e-4, 1); ax[1].set_xlabel(r"$T$"); ax[1].set_ylabel(r"$-\kappa^{xy}$"); ax[1].legend(fontsize=7, loc="lower right")
    save(fig, "owerre2016_fig3")


def mook_fig7():
    """Their Fig. 7: kappa^xy (1e-11 W/K) vs T, linear 0-600 K, J_NN/J_N = 0.1, 387/800, 0.75; kappa_lim dashed.
    Their plotted sign corresponds to D -> -D relative to the printed equations: our curves are drawn with that flip."""
    d = load("mook2014_kagome_fm"); T = d["T"]
    fig, ax = plt.subplots(1, 3, figsize=(6.4, 2.6), sharey=True)
    for a, key, lab in zip(ax, ("0.10000", "0.48375", "0.75000"), ("0.1", "387/800", "0.75")):
        k = -d[f"api_{key}"] / 1e-11; kl = -float(d[f"klim_pkg_{key}"]) / 1e-11
        a.plot(T, k, color="red", lw=1.8); a.axhline(kl, color="k", ls="--", lw=1.2)
        a.text(330, kl + (0.5 if kl < 0 else -0.8), f"{kl:.2f}", fontsize=9)
        a.set_xlim(0, 600); a.set_ylim(-5, 5); a.set_xticks([0, 300, 600]); a.set_xlabel("T (K)")
        a.set_title(r"$J_{NN}/J_N$ = " + lab, fontsize=9); a.grid(ls=":", lw=0.5)
    ax[0].set_ylabel(r"$\kappa^{xy}$ ($10^{-11}$ W/K)")
    save(fig, "mook2014_fig7")


def cheng_fig3():
    """Their Fig. 3 (left): alpha^s_xy (1e-5 k_B) over T (0-100 K, linear) and D2 (0-0.36 meV), with their contour levels."""
    p = os.path.join(B, "cheng2016_spin_nernst", "results", "data.npz")
    if not os.path.exists(p):
        return
    d = np.load(p); TK, D2 = d["TK"], d["D2"]
    for var in ("A", "B", "C"):
        A = d[f"alpha_{var}"]
        s = -np.sign(A[np.argmin(np.abs(D2 - 0.21)), np.argmin(np.abs(TK - 23))])        # their extremum is negative
        A = s * A / 1e-5
        sel = D2 <= 0.36
        fig, ax = plt.subplots(figsize=(3.6, 3.2))
        im = ax.pcolormesh(TK, D2[sel], A[sel], cmap="RdYlBu_r", shading="gouraud", vmin=-2, vmax=19.2)
        levels = [-1.8, -1.2, -0.6, 2.4, 4.8, 7.2, 9.6, 12, 14.4, 16.8, 19.2]
        cs = ax.contour(TK, D2[sel], A[sel], levels=levels, colors="k", linewidths=0.6)
        ax.clabel(cs, fontsize=6, fmt="%g"); ax.contour(TK, D2[sel], A[sel], levels=[0], colors="c", linestyles="--")
        ax.set_xlim(0, 100); ax.set_ylim(0, 0.36); ax.set_xlabel("T (K)"); ax.set_ylabel(r"$D_2$ (meV)")
        ax.set_title(rf"variant {var}: $\alpha^s_{{xy}}$ ($10^{{-5}}k_B$)", fontsize=8)
        save(fig, f"cheng2016_fig3_{var}")


if __name__ == "__main__":
    zyuzin_fig2(); owerre_fig3(); mook_fig7(); cheng_fig3()
    print(sorted(os.listdir(OUT)))
