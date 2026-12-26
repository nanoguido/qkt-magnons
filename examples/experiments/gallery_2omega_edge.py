"""Characteristic figures of virtual experiments 1 (2-omega lock-in Hall bar) and 3 (edge spin accumulation),
MnPS3 (examples/mnps3.toml).  Writes results/gallery_2omega_edge.png."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from qinetic import config as C, QKTGrid
from qinetic.analysis.tools import MEV, KB, HBAR
from qinetic.experiments import lockin_2omega as X
from qinetic.experiments import edge_accumulation as E

HERE = os.path.dirname(os.path.abspath(__file__))
cfg = C.load(os.path.join(HERE, "..", "mnps3.toml"))
E0, A0 = cfg["units"]["energy_meV"], cfg["units"]["length_A"]
g = QKTGrid(C.model_from_config(cfg), N=60, shift=0.5)
code_T = lambda TK: TK * KB / (E0 * MEV)
tau = 10e-12 * E0 * MEV / HBAR
L, W, t = 200e-6, 40e-6, 50e-9


def dT2(TK, I, angle):
    tens = X.tensors_from_engine(g, code_T(TK), tau, E0, A0, t, layer_spacing_A=6.5, kappa_phonon=1.0, C=1.5e5)
    h = X.Heater(0.95 * L, L, 0.0, W, X.joule_heater(0.0, I, 100.0))
    bar = X.HallBar(L, W, t, [h], angle=angle, nx=81, ny=17)
    bar.heaters[0].power = {0: bar.heaters[0].power[0], 1: bar.heaters[0].power[2]}
    return X.solve(bar, tens, omega=2 * np.pi * 13.0).transverse(2, 0.5 * L)


fig = plt.figure(figsize=(10, 3.2))
ax1 = fig.add_subplot(1, 3, 1, projection="polar")
ang = np.linspace(0, 360, 25)
v = np.array([dT2(30.0, 20e-6, a).real for a in ang]) * 1e9
ax1.plot(np.radians(ang), np.abs(v), "o-", color="#d9822b", ms=3)
ax1.plot(np.radians(ang[v < 0]), np.abs(v[v < 0]), "o", color="#1f5fa8", ms=3)
ax1.set_title(r"(a) $|\Delta T_\perp(2\omega)|$ (nK) vs bar angle" + "\norange > 0, blue < 0: trefoil", fontsize=8)
ax2 = fig.add_subplot(1, 3, 2)
Is = np.array([5, 10, 20, 40]) * 1e-6
ax2.loglog(Is * 1e6, [abs(dT2(30.0, I, 30.0)) for I in Is], "o-", color="#d9822b")
ax2.loglog(Is * 1e6, abs(dT2(30.0, Is[0], 30.0)) * (Is / Is[0]) ** 4, "k--", lw=0.8, label=r"$\propto I^4$ ($\propto P^2$)")
ax2.set_xlabel("heater current (uA)"); ax2.set_ylabel(r"$|\Delta T_\perp(2\omega)|$ (K)"); ax2.legend(fontsize=7, frameon=False)
ax2.set_title("(b) second order in the heating power", fontsize=8)
ax3 = fig.add_subplot(1, 3, 3)
w = 20e-6; y = np.linspace(-w / 2, w / 2, 201)
for TK, c in ((10.0, "#7fb3e0"), (20.0, "#1f5fa8"), (40.0, "#d9822b")):
    mag = E.coefficients_from_engine(g, code_T(TK), tau, E0, A0, 6.5, length=1e-6)
    ax3.plot(y * 1e6, E.solve(mag, w, 1e3).spin_density(y), color=c, label=f"{TK:.0f} K")
ax3.axhline(0, color="0.6", lw=0.5); ax3.set_xlabel(r"$y$ ($\mu$m)"); ax3.set_ylabel(r"$S^z$ accumulation ($\hbar$/m$^3$)")
ax3.set_title(r"(c) spin Nernst edge accumulation, 1 K/mm" + "\nsign reversal above ~30 K", fontsize=8); ax3.legend(fontsize=7, frameon=False)
fig.tight_layout(); os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
fig.savefig(os.path.join(HERE, "results", "gallery_2omega_edge.png"), dpi=150); print("ok")
