"""
Brillouin-zone maps of the papers' figures (bands and Berry curvature), recomputed with qkt-magnons and drawn in the
paper's own k frame: k_paper = MAP k_package (the frame maps of the benchmark cases).  Cheng et al. Fig. 2,
Chern-Zhang-Kim Fig. 3.  Output: report/ours/<paper>_map*.png/pdf.
"""
import importlib.util
import os
import sys
import warnings

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.simplefilter("ignore")
B = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ours")
sys.path.insert(0, os.path.join(B, "..", "src"))
from qktmag import config as C, QKTGrid  # noqa: E402
from qktmag.engines.kinetic import band_curvature  # noqa: E402


def rot(deg):
    t = np.radians(deg)
    return np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])


def on_paper_axes(g, MAP, extent, n=301):
    """Band energies L and Berry curvature Omega of the grid g, looked up (nearest grid point, periodic in the
    reciprocal lattice) at the points of a square of side 2*extent in the paper's frame."""
    kx = np.linspace(-extent, extent, n)
    KX, KY = np.meshgrid(kx, kx, indexing="xy")
    kp = np.stack([KX, KY], -1)
    ko = kp @ np.linalg.inv(MAP).T                                   # package frame
    lat = g.lattice
    f = np.stack([ko @ lat.a1, ko @ lat.a2], -1) / (2 * np.pi)       # fractional coordinates
    idx = np.mod(np.rint(f * g.N - g.shift), g.N).astype(int)
    L = g.L[idx[..., 0], idx[..., 1]]
    Om = band_curvature(g)[idx[..., 0], idx[..., 1]]
    return kx, L, Om


def hexagon(ax, MAP, b1, b2, **kw):
    """Brillouin zone boundary in the paper's frame."""
    cand = [(i * b1 + j * b2) / 3 for i in range(-2, 3) for j in range(-2, 3)]
    r = np.linalg.norm(b1) / np.sqrt(3)                                # |K| of a hexagonal zone
    corners = sorted([c for c in cand if abs(np.linalg.norm(c) - r) < 1e-9], key=lambda c: np.arctan2(c[1], c[0]))
    P = np.array(corners + corners[:1]) @ MAP.T
    ax.plot(P[:, 0], P[:, 1], **kw)


def save(fig, name):
    fig.tight_layout(); fig.savefig(os.path.join(OUT, name + ".png"), dpi=150); fig.savefig(os.path.join(OUT, name + ".pdf"))
    plt.close(fig)


def cheng_fig2():
    """Cheng et al. Fig. 2: dispersion and Berry curvature of one magnon mode, MnPS3 (J1, J2, J3), KS = -0.0086 meV,
    D2 = 0.36 meV.  Their unit of length is the lattice constant (sqrt3 nearest-neighbour distances) and their zone has
    a vertex on top: k_paper = sqrt3 R(-90 deg) k_package (orientation read from the figure: the energy maxima)."""
    c = C.load(os.path.join(B, "cheng2016_spin_nernst", "model.toml"))
    c["interaction"][1]["D"] = 0.36
    m = C.model_from_config(c); g = QKTGrid(m, N=240, shift=0.5)
    MAP = np.sqrt(3) * rot(-90.0)
    kx, L, Om = on_paper_axes(g, MAP, 1.45 * np.pi)
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.1))
    E = L[..., 0]                                        # the mode with energy w + D2 g (alpha, spin-down)
    im0 = ax[0].contourf(kx, kx, E, levels=24, cmap="RdYlBu_r", vmin=1.0, vmax=16.0)
    im1 = ax[1].contourf(kx, kx, Om[..., 0] / 3.0 * 1e3, levels=np.linspace(-18, 18, 37), cmap="RdYlGn_r", extend="both")
    for a, im, lab in ((ax[0], im0, "meV"), (ax[1], im1, r"$\times10^{-3}$")):
        hexagon(a, MAP, g.lattice.b1, g.lattice.b2, color="k", ls="--", lw=1)
        a.set_xticks([-np.pi, 0, np.pi]); a.set_xticklabels([r"$-\pi$", "0", r"$\pi$"])
        a.set_yticks([-np.pi, 0, np.pi]); a.set_yticklabels([r"$-\pi$", "0", r"$\pi$"]); a.set_aspect("equal")
        fig.colorbar(im, ax=a, shrink=0.85, label=lab)
    ax[0].set_title("Cheng Fig. 2, dispersion (qkt-magnons)", fontsize=8); ax[1].set_title("Berry curvature (lattice-constant units)", fontsize=8)
    save(fig, "cheng2016_fig2_map")


def chern_fig3():
    """Chern-Zhang-Kim Fig. 3: LSWT bands (in S|K|) of the +a and -a polarized states and their Berry curvature (in a^2),
    K = -1, Gamma = 0.2, Gamma' = -0.02, field h/S|K| = 0.2 (their Fig. 2 value; Fig. 3 does not state it).
    Frame: theta_z = 180 gives their a, b axes; their unit of length is the lattice constant a = sqrt3:
    k_paper = sqrt3 k_package."""
    sys.path.insert(0, os.path.join(B, "chern2021_kitaev"))
    spec = importlib.util.spec_from_file_location("chern_run", os.path.join(B, "chern2021_kitaev", "run.py"))
    run = importlib.util.module_from_spec(spec); spec.loader.exec_module(run)
    MAP = np.sqrt(3) * np.eye(2)
    res = {}
    for lab, phi in (("+a", 0.0), ("-a", np.pi)):
        m, _ = run.model(-1.0, 0.2, -0.02, 0.2, phi)
        g = QKTGrid(m, N=240, shift=0.5)
        res[lab] = (g,) + on_paper_axes(g, MAP, 2 * np.pi)
    S, K = 0.5, 1.0
    fig, ax = plt.subplots(3, 2, figsize=(5.2, 7.2), sharex=True, sharey=True)
    g, kx, L, Om = res["+a"]
    for j, (n, col) in enumerate(((1, 1), (2, 0))):                   # n = 1 lower band (index 1), n = 2 upper (index 0)
        # their colour bar reads eps/S|K|, but its values match eps/|K| of the LSWT bands (a factor S = 1/2 in the label)
        im = ax[0, j].pcolormesh(kx, kx, L[..., col] / K, cmap="viridis", vmin=0.15, vmax=1.1, shading="auto")
        ax[0, j].set_title(f"n = {n}", fontsize=9)
        for i, labf in ((1, "+a"), (2, "-a")):
            g2, _, _, Om2 = res[labf]
            im2 = ax[i, j].pcolormesh(kx, kx, Om2[..., col] / 3.0, cmap="seismic", vmin=-4.5, vmax=4.5, shading="auto")
    fig.colorbar(im, ax=ax[0, :], shrink=0.8, label=r"$\varepsilon_{nk}/|K|$ (their label: $/S|K|$)")
    fig.colorbar(im2, ax=ax[1:, :], shrink=0.6, label=r"$\Omega_{nk}$ ($a^2$)")
    for a in ax.ravel():
        hexagon(a, MAP, g.lattice.b1, g.lattice.b2, color="w" if a in ax[0] else "k", lw=1)
        a.set_xticks([-2 * np.pi, -np.pi, 0, np.pi, 2 * np.pi]); a.set_xticklabels([r"$-2\pi$", r"$-\pi$", "0", r"$\pi$", r"$2\pi$"], fontsize=6)
        a.set_yticks([-2 * np.pi, -np.pi, 0, np.pi, 2 * np.pi]); a.set_yticklabels([r"$-2\pi$", r"$-\pi$", "0", r"$\pi$", r"$2\pi$"], fontsize=6)
        a.set_aspect("equal")
    for i, t in enumerate(("(a) bands", "(b) +a", "(c) -a")):
        ax[i, 0].set_ylabel(t + r"   $k_ya$", fontsize=8)
    for a in ax[2]:
        a.set_xlabel(r"$k_xa$", fontsize=8)
    fig.savefig(os.path.join(OUT, "chern2021_fig3_map.png"), dpi=150); fig.savefig(os.path.join(OUT, "chern2021_fig3_map.pdf"))
    plt.close(fig)


if __name__ == "__main__":
    cheng_fig2(); chern_fig3(); print("ok")
