"""
Virtual experiments on a magnon model: inelastic neutron scattering and NV-centre T1 relaxometry.

    python examples/experiments/neutron_and_nv.py

1. Neutron: the kagome antiferromagnet with jarosite DMI (examples/kagome_afm_jarosite.toml, non-collinear umbrella
   order) -- LSWT intensity along Gamma-K-M-Gamma with the Fe3+ form factor (lattice constant in Angstrom set below)
   and a constant-energy cut.
2. NV relaxometry: the honeycomb ferromagnet with DMI (examples/fm_honeycomb.toml), read in meV and Angstrom: relaxation
   rate of an NV (axis normal to the layer) versus height, at the two ESR frequencies of a field along the NV axis
   (the same field enters the magnet as its Zeeman gap).
Figures go to examples/experiments/results/.  Runs in about ten seconds.
"""
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from qinetic import config as C
from qinetic.experiments import neutron as NE
from qinetic.experiments import nv_relaxometry as NV

HERE = os.path.dirname(os.path.abspath(__file__))
EXAMPLES = os.path.join(HERE, "..")
OUT = os.path.join(HERE, "results")
os.makedirs(OUT, exist_ok=True)


def neutron_kagome():
    cfg = C.load(os.path.join(EXAMPLES, "kagome_afm_jarosite.toml"))
    m = C.model_from_config(cfg)                            # non-collinear: BdG with local frames
    a_nn = 3.65                                             # Angstrom (Fe-Fe distance of a jarosite)
    S, J = cfg["model"]["S"], cfg["interaction"][0]["J"]
    K = np.array([4 * np.pi / 3, 0.0]) / 2                  # kagome zone corner for nearest-neighbour distance 1
    Mp = np.array([np.pi / 2, np.pi / (2 * np.sqrt(3))])
    pts = [[1e-3, 1e-3], K, Mp, [1e-3, 1e-3]]
    om = np.linspace(0.0, 2.6 * J * S, 241)
    x, ticks, _, I = NE.spectrum_along_path(m, pts, om, n=150, T=0.0, fwhm=0.04 * J * S, ion="Fe3+",
                                            length_unit_angstrom=a_nn)
    g = np.linspace(-2 * np.pi, 2 * np.pi, 161) + 1e-3
    cut = NE.constant_energy_cut(m, 1.2 * J * S, g, g, fwhm=0.2 * J * S, ion="Fe3+", length_unit_angstrom=a_nn)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].pcolormesh(x, om / (J * S), I.T, shading="auto", cmap="viridis", vmax=np.percentile(I, 99))
    ax[0].set_xticks(ticks); ax[0].set_xticklabels([r"$\Gamma$", "K", "M", r"$\Gamma$"])
    ax[0].set_ylabel(r"$\hbar\omega / JS$"); ax[0].set_title("kagome AFM (jarosite DMI): LSWT intensity")
    ax[1].pcolormesh(g, g, cut.T, shading="auto", cmap="viridis"); ax[1].set_aspect("equal")
    ax[1].set_xlabel("$q_x a$"); ax[1].set_ylabel("$q_y a$"); ax[1].set_title(r"cut at $\hbar\omega = 1.2\,JS$")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "neutron_kagome_jarosite.png"), dpi=150)
    print("neutron map written")


def nv_honeycomb_fm():
    B = 0.05                                                # T along the NV axis (= the layer normal)
    f_minus, f_plus = NV.nv_frequencies(B)
    cfg = C.load(os.path.join(EXAMPLES, "fm_honeycomb.toml"))
    cfg["model"]["bdg"] = True                              # the structure factor needs the BdG basis
    cfg["model"]["S"] = 1.5
    cfg["interaction"][0]["J"] = -1.0                       # meV
    cfg["interaction"][1]["D"] = 0.05                       # meV
    cfg["field"]["Bz"] = 2.0 * NV.MU_B * B / NV.MEV         # Zeeman gap g muB B of the magnet, meV
    a_nn = 3.96                                             # Angstrom (CrI3-like)
    cfg["lattice"]["a1"] = list(np.array(cfg["lattice"]["a1"]) * a_nn)
    cfg["lattice"]["a2"] = list(np.array(cfg["lattice"]["a2"]) * a_nn)
    cfg["lattice"]["sites"] = (np.array(cfg["lattice"]["sites"]) * a_nn).tolist()
    m = C.model_from_config(cfg)
    hs = np.geomspace(2e-9, 50e-9, 10)
    fig, ax = plt.subplots(figsize=(5, 4))
    for f, lab in ((f_minus, r"$f_-$"), (f_plus, r"$f_+$")):
        E = NV.HBAR * 2 * np.pi * f / NV.MEV
        G = [NV.relaxation_rate(m, h, f, 10.0, linewidth=0.01 * E, nq=300, ntheta=12)[1]["gamma"] for h in hs]
        ax.loglog(hs * 1e9, G, "o-", label=f"{lab} = {f/1e9:.3f} GHz")
        print(f"f = {f/1e9:.3f} GHz: Gamma(h) = " + ", ".join(f"{g:.3g}" for g in G) + " 1/s")
    ax.set_xlabel("NV height h (nm)"); ax.set_ylabel(r"$\Gamma$ (1/s)")
    ax.set_title(f"honeycomb FM, B = {B} T, T = 10 K"); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "nv_honeycomb_fm.png"), dpi=150)


if __name__ == "__main__":
    neutron_kagome()
    nv_honeycomb_fm()
