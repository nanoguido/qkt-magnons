"""
Figures and tables written by `qkt run` / `qkt bands`.

Color code: heat (energy) orange, spin blue, light green.  Line style encodes the second attribute
(drive or power of tau), so identity never relies on color alone.
"""
import csv
import os

import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

COLOR = {"heat": "#eb6834", "spin": "#2166ac", "light": "#1b9e77"}
INK, MUTED = "#222222", "#8a8880"
STYLE = {"gradient": "-", "force": "--", 2: "-", 1: ":", 0: "--"}
mpl.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.5,
                     "axes.grid": True, "grid.color": "#e4e2dc", "grid.linewidth": 0.6, "legend.frameon": False,
                     "axes.edgecolor": MUTED, "xtick.color": INK, "ytick.color": INK})


def _save(fig, folder, name):
    p = os.path.join(folder, name)
    fig.savefig(p + ".png", dpi=200, bbox_inches="tight"); fig.savefig(p + ".pdf", bbox_inches="tight")
    plt.close(fig)
    return p + ".png"


def bands(x, up, dn, ticks, labels, folder):
    """up: magnons of spin-up sites (spin -1), dn: magnons of spin-down sites (spin +1)."""
    fig, ax = plt.subplots(figsize=(4, 3))
    for n in range(up.shape[1]):
        ax.plot(x, up[:, n], "-", color=INK, lw=1.2, label=r"magnon $S^z=-1$" if n == 0 else None)
    for n in range(dn.shape[1]):
        ax.plot(x, dn[:, n], "--", color=COLOR["spin"], lw=1.2, label=r"magnon $S^z=+1$" if n == 0 else None)
    ax.set_xticks(ticks); ax.set_xticklabels(labels); ax.set_xlim(x[0], x[-1])
    ax.set_ylabel("magnon energy"); ax.grid(axis="x")
    if up.shape[1] and dn.shape[1]:
        ax.legend(fontsize=7)
    return _save(fig, folder, "bands")


# ------------------------------------------------------------------ bulk
def write_csv(rows, path):
    """List of flat dicts -> CSV."""
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader(); w.writerows(rows)


def bulk_tables(res, folder):
    """One CSV per observable/drive: linear and second-order coefficients versus T."""
    keys = sorted({k.split("_", 1)[1] for r in res for k in r if k.startswith(("linear_", "second_")) and
                   not k.endswith(("_total", "_exact"))})
    for tag in keys:
        rows = []
        for r in res:
            row = {"T": r["T"]}
            lin = r.get(f"linear_{tag}")
            if lin:
                row.update({f"linear_{k}": v for k, v in lin.items()})
            sec = r.get(f"second_{tag}")
            if sec:
                for n, comps in sec.items():
                    row.update({f"second_{n}_{c}": v for c, v in comps.items()})
            rows.append(row)
        with open(os.path.join(folder, f"bulk_{tag}.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader(); w.writerows(rows)


def bulk_plots(res, folder):
    """Hall coefficient and the three second-order coefficients (x;yy, y;xx) versus T, only for what was computed."""
    T = np.array([r["T"] for r in res])
    out = []
    for obs in ("heat", "spin"):
        lin = sorted({k[len("linear_"):] for k in res[0] if k.startswith(f"linear_{obs}")})
        sec = sorted({k[len("second_"):] for k in res[0] if k.startswith(f"second_{obs}") and not k.endswith(("_total", "_exact"))})
        if not lin and not sec:
            continue
        sym = r"\kappa" if obs == "heat" else r"\alpha"
        panels = []                                   # (title, list of (label, style, values))
        if lin:
            panels.append((rf"linear Hall ${sym}_{{xy}}$",
                           [(t.split("_")[1], STYLE[t.split("_")[1]], [r[f"linear_{t}"]["hall"] for r in res]) for t in lin]))
        for n, comp, name in (("n=2", "x;yy", "Drude"), ("n=1", "y;xx", "Berry dipole"), ("n=0", "x;yy", "intrinsic")):
            if sec:
                sup = n[-1]
                panels.append((rf"{name} ${sym}^{{({sup})}}_{{{comp}}}$",
                               [(t.split("_")[1], STYLE[t.split("_")[1]], [r[f"second_{t}"][n][comp] for r in res])
                                for t in sec]))
        scale = max(np.abs(v).max() for _, ser in panels for _, _, v in ser) or 1.0
        fig, axs = plt.subplots(1, len(panels), figsize=(2.75 * len(panels), 2.6), squeeze=False)
        for ax, (title, ser) in zip(axs[0], panels):
            zero = max(np.abs(v).max() for _, _, v in ser) < 1e-5 * scale
            for lab, ls, v in ser:
                ax.plot(T, np.zeros_like(T) if zero else v, ls, color=COLOR[obs], label=lab)
            ax.axhline(0, color=MUTED, lw=0.6)
            ax.set_title(title, fontsize=9); ax.set_xlabel(r"$k_BT$")
            if zero:
                # below 1e-5 of the largest coefficient: zero within the k-grid error (falls as N^-4); exact values in the CSV
                ax.set_ylim(-1, 1); ax.set_yticks([0])
                ax.text(0.5, 0.62, "zero within k-grid precision\n(< 1e-5 of the largest; see CSV)", transform=ax.transAxes,
                        ha="center", va="center", fontsize=8, color=MUTED)
            if len(ser) > 1:
                ax.legend(fontsize=7)
        fig.tight_layout()
        out.append(_save(fig, folder, f"bulk_{obs}"))
    return out


# ------------------------------------------------------------------ ribbon
def ribbon_plot(out, folder):
    fig, ax = plt.subplots(figsize=(4.5, 3))
    for rec in out:
        ls = STYLE[rec["drive"]]
        ax.plot(rec["y"], rec["coefficient_profile"], ls, color=COLOR[rec["observable"]],
                label=f"{rec['observable']}, {rec['drive']}, T={rec['T']:g}, tau={rec['tau']:g}")
    ax.set_xlabel("y (lattice units)"); ax.set_ylabel("second-order coefficient (local)")
    ax.axhline(0, color=MUTED, lw=0.6)
    if len(out) > 1:
        ax.legend(fontsize=7)
    return _save(fig, folder, "ribbon_profiles")


# ------------------------------------------------------------------ flake
def flake_plot(out, folder):
    rec = out[0]
    r = np.asarray(rec["r"])
    fig, axs = plt.subplots(1, 2, figsize=(8, 3.6))
    key, name = "spin_accumulation", "spin"
    if np.all(np.isnan(np.asarray(rec[key][1], float))):          # non-collinear order: S^z not conserved
        key, name = "energy_accumulation", "energy"
    for ax, n, t in ((axs[0], 1, f"{name} accumulation, first order"), (axs[1], 2, f"{name} accumulation, second order")):
        v = np.asarray(rec[key][n]); vmax = np.abs(v).max() or 1.0
        sc = ax.scatter(r[:, 0], r[:, 1], c=v, cmap="RdBu_r", vmin=-vmax, vmax=vmax, s=6)
        ax.set_aspect("equal"); ax.set_title(t, fontsize=9); ax.grid(False); ax.set_xticks([]); ax.set_yticks([])
        fig.colorbar(sc, ax=ax, shrink=0.8)
    fig.suptitle(f"T = {rec['T']:g}, tau = {rec['tau']:g}", fontsize=9)
    return _save(fig, folder, "flake_maps")


# ------------------------------------------------------------------ light
def light_plot(out, folder):
    """Panels: photocurrent along x, along y, absorbed power.  Color = observable, line style = polarization."""
    pols = []
    for spec in out:
        if spec["polarization"] not in pols:
            pols.append(spec["polarization"])
    ls = {p: st for p, st in zip(pols, ["-", "--", ":", "-."] * 4)}
    fig, axs = plt.subplots(1, 3, figsize=(11, 3))
    seen = set()
    for spec in out:
        w = np.asarray(spec["omega"]); J = np.asarray(spec["current"]); p = spec["polarization"]
        lab = f"{spec['observable']}, pol {p}" + (f", T={spec['T']:g}" if len({s_['T'] for s_ in out}) > 1 else "")
        for k in (0, 1):
            axs[k].plot(w, J[:, k], ls[p], color=COLOR[spec["observable"]], label=lab)
        key = (p, spec["T"])
        if key not in seen:
            seen.add(key)
            axs[2].plot(w, spec["absorption"], ls[p], color=COLOR["light"], label=f"pol {p}")
    for ax, t in zip(axs, ("DC photocurrent $j_x$", "DC photocurrent $j_y$", "absorbed power")):
        ax.set_title(t, fontsize=9); ax.set_xlabel(r"$\hbar\omega$"); ax.axhline(0, color=MUTED, lw=0.6)
        ax.legend(fontsize=7)
    fig.tight_layout()
    return _save(fig, folder, "light_spectra")


def heater_plot(out, folder):
    """Self-consistent heater: even (circular) and odd (domain-dependent) parts of the lattice temperature."""
    from matplotlib.tri import Triangulation
    rec = out[0]
    r = np.asarray(rec["r"]); tri = Triangulation(r[:, 0], r[:, 1])
    fig, axs = plt.subplots(1, 2, figsize=(8, 3.6))
    for a, key, name, cm in ((axs[0], "even", "even part (both domains)", "Oranges"),
                             (axs[1], "odd", "odd part (reverses with the order)", "RdBu_r")):
        v = np.asarray(rec[key], float); m = np.abs(v).max()
        im = a.tripcolor(tri, v, shading="gouraud", cmap=cm, vmin=(0 if key == "even" else -m), vmax=m)
        a.set_aspect("equal"); a.axis("off"); a.set_title(name)
        fig.colorbar(im, ax=a, shrink=0.8)
    fig.suptitle(f"lattice temperature around a heater, T = {rec['T']:.3g}, tau = {rec['tau']:.3g}")
    path = os.path.join(folder, "heater.png")
    fig.savefig(path, dpi=150, bbox_inches="tight"); plt.close(fig)
    return path
