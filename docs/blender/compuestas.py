"""Composite figures of the virtual experiments: (a) the labelled 'paper' schematic, (b) its characteristic curve
computed with the package (curvas/<name>.json from curvas.py).
    python compuestas.py [names...]        -> compuesta_<name>.png / .pdf"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.colors import LinearSegmentedColormap

plt.rcParams.update({"mathtext.fontset": "stix", "font.family": "STIXGeneral", "font.size": 15, "axes.linewidth": 0.8,
                     "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True})
HERE = os.path.dirname(os.path.abspath(__file__))
SPIN, SPIN2, HEAT, LIGHT, INK, GREY = "#2a78d6", "#173f7a", "#eb6834", "#1baf7a", "#2b2a28", "#9a9893"
ESQ = {"lockin": "setup_lockin_paper_labels.png", "nonlocal": "setup_nonlocal_paper_labels.png"}
TIT = {"lockin": "Hall bar, lock-in at 2ω", "edge": "spin Nernst edge accumulation", "nonlocal": "nonlocal transport",
       "lsse": "longitudinal spin Seebeck", "nv": "NV relaxometry", "neutron": "inelastic neutron scattering",
       "photo": "detection of light-driven currents"}


def curva(name, fig, gs):
    d = json.load(open(os.path.join(HERE, "curvas", f"{name}.json")))
    if name == "lockin":
        ax = fig.add_subplot(gs, projection="polar")
        th = np.radians(d["angle_deg"]); v = np.array(d["dT_perp_2w_K"]) * 1e9
        ax.plot(th, np.abs(v), color=GREY, lw=0.8)
        ax.scatter(th, np.abs(v), c=np.where(v >= 0, HEAT, SPIN), s=14, zorder=3)
        ax.set_title(r"$|\Delta T_\perp(2\omega)|$ (nK) vs bar angle" + "\n" + r"orange $>0$, blue $<0$", fontsize=14)
        ax.tick_params(labelsize=12); return ax
    ax = fig.add_subplot(gs)
    if name == "edge":
        cols = ["#8fb8ea", SPIN, HEAT]
        for TK, p, c in zip(d["T_K"], d["Sz"], cols):
            ax.plot(d["y_um"], np.array(p) / 1e15, color=c, lw=1.6, label=f"{TK:g} K")
        ax.axhline(0, color=GREY, lw=0.5); ax.set_xlabel(r"$y$ ($\mu$m)"); ax.set_ylabel(r"$S^z$ ($10^{15}\,\hbar$/m$^3$)")
        ax.legend(frameon=False, fontsize=13); ax.set_title("sign reversal with temperature", fontsize=14)
    elif name == "nonlocal":
        x, R = np.array(d["d_um"]), np.array(d["R1"])
        ax.semilogy(x, R, "o", color=SPIN, ms=6)
        far = x > 2 * d["lambda_um"]; A = np.exp(np.mean(np.log(R[far]) + x[far] / d["lambda_um"]))
        ax.semilogy(x, A * np.exp(-x / d["lambda_um"]), "--", color=GREY, lw=1, label=r"$e^{-d/\lambda_m}$")
        ax.set_xlabel(r"$d$ ($\mu$m)"); ax.set_ylabel(r"$|R_{\rm NL}|$/length ($\Omega$/m)"); ax.legend(frameon=False)
    elif name == "lsse":
        t, s = np.array(d["t_um"]), np.array(d["sigma_sse"]) * 1e9
        ax.semilogx(t, s, "o-", color=SPIN, ms=6, lw=1.2); ax.axvline(d["lambda_um"], color=GREY, lw=0.8, ls="--")
        ax.text(d["lambda_um"] * 1.08, s.min() + 0.1 * (s.max() - s.min()), r"$t=\lambda_m$", color=GREY)
        ax.set_xlabel(r"film thickness $t$ ($\mu$m)"); ax.set_ylabel(r"$\sigma_{\rm SSE}$ (nV/K)")
        ax.set_title("saturation over the magnon diffusion length", fontsize=14)
    elif name == "nv":
        for f, G, c in zip(d["f_GHz"], d["Gamma"], (SPIN, HEAT)):
            ax.loglog(d["h_nm"], G, "o-", color=c, ms=6, lw=1.2, label=f"{f:.2f} GHz")
        ax.set_xlabel(r"NV height $h$ (nm)"); ax.set_ylabel(r"$\Gamma = 1/T_1$ (s$^{-1}$)"); ax.legend(frameon=False)
        ax.set_title(r"filter $e^{-2kh}$: higher $f$ needs larger $k$", fontsize=14)
    elif name == "neutron":
        cm = LinearSegmentedColormap.from_list("neu", ["#ffffff", "#a78bd6", "#5b3f99", "#1d1038"])
        I = np.array(d["I"]); ax.pcolormesh(d["x"], d["omega_meV"], I.T, shading="auto", cmap=cm, vmax=np.percentile(I, 99.5))
        ax.set_xticks(d["ticks"]); ax.set_xticklabels([r"$\Gamma$", "K", "M", r"$\Gamma$"])
        ax.set_ylabel(r"$\hbar\omega$ (meV)"); ax.set_title(r"$S(\mathbf{Q},\omega)$, MnPS$_3$", fontsize=14)
    elif name == "photo":
        ax.plot(d["theta_deg"], d["Jx"], color=LIGHT, lw=1.8); ax.axhline(0, color=GREY, lw=0.5)
        ax.set_xlabel(r"linear polarization angle $\theta_E$ (deg)"); ax.set_ylabel(r"$J_x$ (normalized)")
        ax.set_xlim(0, 180); ax.set_title(f"dc spin current at f = {d['f_THz']:.2f} THz", fontsize=14)
    return ax


def compuesta(name):
    png = os.path.join(HERE, ESQ.get(name, f"paper_{name}_labels.png")); img = mpimg.imread(png)
    ys, xs = np.nonzero(img[..., 3] > 0.02)                         # crop the transparent margins of the render
    p = 12; img = img[max(ys.min() - p, 0):ys.max() + p, max(xs.min() - p, 0):xs.max() + p]
    fig = plt.figure(figsize=(13.0, 5.2)); gs = fig.add_gridspec(1, 2, width_ratios=[1.9, 1], wspace=0.14,
                                                                left=0.0, right=0.975, bottom=0.15, top=0.88)
    a = fig.add_subplot(gs[0]); a.imshow(img); a.axis("off")
    b = curva(name, fig, gs[1])
    fig.text(0.01, 0.93, "(a)", fontsize=18, weight="bold"); fig.text(0.625, 0.93, "(b)", fontsize=18, weight="bold")
    out = os.path.join(HERE, f"compuesta_{name}")
    fig.savefig(out + ".png", dpi=170); fig.savefig(out + ".pdf"); plt.close(fig); print("->", out + ".png")


for n in (sys.argv[1:] or ["lockin", "edge", "nonlocal", "lsse", "nv", "neutron", "photo"]):
    if os.path.exists(os.path.join(HERE, "curvas", f"{n}.json")):
        compuesta(n)
    else:
        print("missing curve:", n)
