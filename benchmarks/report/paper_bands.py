"""
Band structures of the papers' figures, recomputed with qkt-magnons on the same k paths, energy ranges and band
colours: Owerre Fig. 2, Mook-Henk-Mertig Figs. 3(a) and 5, Ghader Fig. 2(a).  Output: report/ours/<paper>_bands*.png/pdf.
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
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, os.path.join(B, "..", "src")); sys.path.insert(0, B)
from qktmag import config as C  # noqa: E402
from qktmag.engines.diagonalize import colpa_grid  # noqa: E402


def module(case, name):
    spec = importlib.util.spec_from_file_location(f"{case}_{name}", os.path.join(B, case, name + ".py"))
    sys.path.insert(0, os.path.join(B, case))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    sys.path.pop(0)
    return mod


def path(points, n=200, equal=False):
    """Straight segments through the points; returns k (M, 2), arc length and the tick positions (equal=True: every
    segment drawn with the same width, as in some figures)."""
    ks, xs, ticks, x0 = [], [], [0.0], 0.0
    for a, b in zip(points[:-1], points[1:]):
        t = np.linspace(0, 1, n, endpoint=False)[:, None]
        seg = a + t * (b - a); L = 1.0 if equal else np.linalg.norm(b - a)
        ks.append(seg); xs.append(x0 + t[:, 0] * L); x0 += L; ticks.append(x0)
    ks.append(points[-1][None, :]); xs.append(np.array([x0]))
    return np.vstack(ks), np.concatenate(xs), ticks


def bands(m, k):
    """Physical magnon energies at the momenta k, ascending (FM: Hermitian; otherwise Colpa)."""
    H = m["H"](k); eta = np.asarray(m["metric"], float)
    eta = np.diag(eta) if eta.ndim == 2 else eta
    if np.allclose(eta, 1):
        return np.linalg.eigvalsh(H)
    L = colpa_grid(H, eta)[0]
    return np.sort(np.where(L > 0, L, np.nan), -1)[..., : L.shape[-1] // 2]


def save(fig, name):
    fig.tight_layout(); fig.savefig(os.path.join(OUT, name + ".png"), dpi=150); fig.savefig(os.path.join(OUT, name + ".pdf"))
    plt.close(fig)


# ------------------------------------------------------------------ Owerre Fig. 2 (same frame as the package)
def owerre():
    m = C.model_from_config(C.load(os.path.join(B, "owerre2016_honeycomb_fm", "model.toml")))
    lat = m["lattice"]; b1, b2 = lat.b1, lat.b2
    # zone corner K (|K| = 4 pi / 3 a) and edge centre M adjacent to it (|M| = 2 pi / sqrt3 a), a = lattice constant
    a = np.linalg.norm(lat.a1)
    cand = [(i * b1 + j * b2) / 3 for i in range(-2, 3) for j in range(-2, 3)]
    K = [c for c in cand if abs(np.linalg.norm(c) - 4 * np.pi / (3 * a)) < 1e-9][0]
    mids = [(i * b1 + j * b2) / 2 for i in range(-1, 2) for j in range(-1, 2)]
    M = min((c for c in mids if abs(np.linalg.norm(c) - 2 * np.pi / (np.sqrt(3) * a)) < 1e-9), key=lambda c: np.linalg.norm(c - K))
    G = np.zeros(2)
    k, x, t = path([G, K, M, G], equal=True); e = bands(m, k)
    import copy
    c = copy.deepcopy(C.load(os.path.join(B, "owerre2016_honeycomb_fm", "model.toml")))
    for it in c["interaction"]:
        if it.get("type") == "heisenberg" and it.get("shell") == 2:
            it["J"] = 0.0                                   # J' = 0 and h = 0.05 reproduce the published figure
    c["field"]["Bz"] = 0.05
    e2 = bands(C.model_from_config(c), k)
    fig, ax = plt.subplots(figsize=(3.6, 2.9))
    ax.plot(x, e[:, 0], "b", label=r"caption: $J'=D=0.1$, $\mu_BB=0.1$"); ax.plot(x, e[:, 1], "r")
    ax.plot(x, e2[:, 0], "b--", lw=0.9, label=r"$J'=0$, $h=0.05$ (= their figure)"); ax.plot(x, e2[:, 1], "r--", lw=0.9)
    ax.legend(fontsize=6, frameon=False, loc="center right")
    for v in t[1:-1]:
        ax.axvline(v, color="k", ls="--", lw=0.8)
    ax.set_xticks(t); ax.set_xticklabels([r"$\Gamma$", r"K$_+$", "M", r"$\Gamma$"]); ax.set_xlim(t[0], t[-1])
    ax.set_ylim(0, 3.2); ax.set_ylabel(r"$\epsilon(\mathbf{k})$"); ax.set_title("Owerre Fig. 2 (qkt-magnons)", fontsize=8)
    save(fig, "owerre2016_bands")


# ------------------------------------------------------------------ Mook Figs. 3(a), 5 (k_paper = 2 R(60) k_pkg)
def mook():
    run = module("mook2014_kagome_fm", "run")
    Gp, Mp, Kp = np.zeros(2), np.pi * np.array([1.0, 1 / np.sqrt(3)]), np.array([4 * np.pi / 3, 0.0])
    to_pkg = lambda kp: np.linalg.solve(run.MAP, kp.T).T
    cols = ("r", "#22cc22", "b")
    # Fig. 5(a): Gamma - M - K - Gamma, D = J_N = 1 meV
    vals = (0.0, (3 - np.sqrt(3)) / 6, 0.5, (3 + np.sqrt(3)) / 6, 1.0)
    labs = ("0", r"$\frac{3-\sqrt{3}}{6}$", "0.5", r"$\frac{3+\sqrt{3}}{6}$", "1")
    fig, ax = plt.subplots(1, 8, figsize=(10, 2.4), gridspec_kw=dict(width_ratios=[1] * 5 + [1.15] * 3))
    kp, x, t = path([Gp, Mp, Kp, Gp])
    for a, v, lab in zip(ax[:5], vals, labs):
        m, _ = run.model(JN=1.0, D=1.0, JNN=v, s=1.0)
        e = bands(m, to_pkg(kp))
        for i in range(3):
            a.plot(x, e[:, i], color=cols[i], lw=1.5)
        a.set_xticks(t); a.set_xticklabels([r"$\Gamma$", "M", "K", r"$\Gamma$"], fontsize=7); a.set_xlim(t[0], t[-1])
        a.set_ylim(0, 16); a.set_title(r"$J_{NN}/J_N$ = " + lab, fontsize=7)
    ax[0].set_ylabel(r"$\varepsilon$ (meV)")
    kp, x, t = path([Kp, Gp])
    for a, v, lab in zip(ax[5:], (0.7, (3 + np.sqrt(3)) / 6, 0.82), ("0.7", r"$\frac{3+\sqrt{3}}{6}$", "0.82")):
        m, _ = run.model(JN=1.0, D=1.0, JNN=v, s=1.0)
        e = bands(m, to_pkg(kp))
        for i in range(3):
            a.plot(x, e[:, i], color=cols[i], lw=1.5)
        a.set_xticks(t); a.set_xticklabels(["K", r"$\Gamma$"], fontsize=7); a.set_xlim(t[0], t[-1]); a.set_ylim(4, 7)
        a.set_title(r"$J_{NN}/J_N$ = " + lab, fontsize=7)
    ax[5].set_ylabel(r"$\varepsilon$ (meV)")
    save(fig, "mook2014_fig5_bands")
    # Fig. 3(a): J_N = 4, D = 1 meV, J_NN = 0
    m, _ = run.model(JN=4.0, D=1.0, JNN=0.0, s=1.0)
    kp, x, t = path([Gp, Mp, Kp, Gp]); e = bands(m, to_pkg(kp))
    fig, a = plt.subplots(figsize=(2.4, 3.0))
    for i in range(3):
        a.plot(x, e[:, i], color=cols[i], lw=1.5)
    a.set_xticks(t); a.set_xticklabels([r"$\Gamma$", "M", "K", r"$\Gamma$"]); a.set_xlim(t[0], t[-1]); a.set_ylim(0, 23)
    a.set_ylabel(r"$\varepsilon$ (meV)"); a.set_title("Mook Fig. 3(a)", fontsize=8)
    save(fig, "mook2014_fig3a_bands")


# ------------------------------------------------------------------ Ghader Fig. 2(a): FM K model, K = 2J, J_perp = 0.3J
def ghader():
    run = module("ghader2021_bilayers", "run"); ref = module("ghader2021_bilayers", "reference")
    m = run.model_for("FM", 2.0, 0.0, 0.0, 0.3)
    G = np.zeros(2); K = np.asarray(ref.KPT, float); M = np.asarray(ref.MPT, float)
    k, x, t = path([K, G, M, K]); e = run.package_bands(m, k)
    fig, a = plt.subplots(figsize=(3.2, 3.0))
    for i, c in enumerate(("r", "g", "m", "b")):
        a.plot(x, e[:, i], color=c, lw=2)
    for v in t:
        a.axvline(v, color="k", ls="--", lw=0.8)
    a.set_xticks(t); a.set_xticklabels(["K", r"$\Gamma$", "M", "K"]); a.set_xlim(t[0], t[-1]); a.set_ylim(0, 11)
    a.set_ylabel(r"$\epsilon/JS$"); a.set_title("Ghader Fig. 2(a)", fontsize=8)
    save(fig, "ghader2021_fig2a_bands")


if __name__ == "__main__":
    owerre(); mook(); ghader()
    print(sorted(f for f in os.listdir(OUT) if "bands" in f))
