"""
Virtual experiments 2 and 4: nonlocal magnon transport between Pt strips and the longitudinal spin Seebeck effect,
with the bulk magnon coefficients of the engine for a model of the input format.

    python examples/experiments/nonlocal_and_spin_seebeck.py [model.toml]

Default model: examples/fm_honeycomb.toml (honeycomb ferromagnet), read with energies in meV and the
nearest-neighbour distance as length unit (3.5 A here; set your material's values below).  Inputs the engine cannot
provide (Pt, interface, magnon relaxation) are given with literature values for YIG|Pt (Cornelissen et al., PRB 94,
014412 (2016), Table II).  Runs in a few seconds; writes results/experiments/nonlocal_lsse.png.
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from qinetic import config as C, QKTGrid
from qinetic.experiments import nonlocal_pt as NL, spin_seebeck as SS

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "fm_honeycomb.toml")

# ---- units of the model file and material inputs (SI)
ENERGY_UNIT = 1.602176634e-22     # J per energy unit of the file (meV)
LENGTH_UNIT = 3.5e-10             # m per length unit of the file
LAYER_SPACING = 6.5e-10           # m between stacked layers
TAU = 1e-13                       # s, transport relaxation time
ALPHA_G = 1e-3                    # Gilbert damping of thermal magnons: magnon-number relaxation 2 alpha eps / hbar
T_K = 150.0                       # K
LAMBDA_M = 2e-6                   # m, magnon relaxation length used for the signals (input, e.g. from experiment);
                                  # the engine estimate from ALPHA_G is printed for comparison

injector = NL.PtContact(width=300e-9, thickness=7e-9, g_s=9.6e12)     # Pt strips (sigma_e, theta, l_s: defaults)
detector = NL.PtContact(width=300e-9, thickness=7e-9, g_s=9.6e12)
film = 200e-9                                                         # magnetic film thickness, m

cfg = C.load(MODEL)
g = QKTGrid(C.model_from_config(cfg), N=90, shift=0.5)
bulk = NL.bulk_from_engine(g, T_K, TAU, energy_unit=ENERGY_UNIT, length_unit=LENGTH_UNIT,
                           layer_spacing=LAYER_SPACING, alpha_G=ALPHA_G)
print(f"{cfg['model']['name']} at {T_K:g} K:  sigma_m = {bulk.sigma_m:.3e} S/m,  L = {bulk.L:.3e} A/m,  "
      f"kappa_m = {bulk.kappa_m:.3e} W/mK,  lambda_m (Gilbert estimate) = {bulk.lambda_m * 1e6:.4f} um")
channel = bulk.channel(kappa=7.0, lambda_m=LAMBDA_M)

# ---- nonlocal signal vs distance: first harmonic (electrical) and second harmonic (Joule heating)
d = np.geomspace(0.5e-6, 8 * LAMBDA_M, 18)
R1 = np.array([NL.lateral_nonlocal(injector, detector, channel, x, film).R_per_length for x in d])
R2 = np.array([NL.lateral_nonlocal(injector, detector, channel, x, film, mode="thermal").R_per_length for x in d])

# ---- LSSE vs temperature (1 um film on a substrate, Pt 7 nm)
TK = np.linspace(30, 300, 10)
lsse = SS.lsse_from_engine(g, TK, TAU, 1e-6, detector, energy_unit=ENERGY_UNIT, length_unit=LENGTH_UNIT,
                           layer_spacing=LAYER_SPACING, lambda_m=LAMBDA_M)

fig, ax = plt.subplots(1, 3, figsize=(11, 3.2))
ax[0].semilogy(d * 1e6, np.abs(R1), "o-", color="C0", ms=3)
ax[0].set_xlabel("d (um)"); ax[0].set_ylabel(r"$|R_{1\omega}|$ / length ($\Omega$/m)")
ax[0].set_title("electrical injection", fontsize=9)
ax[1].plot(d * 1e6, R2, "o-", color="C1", ms=3); ax[1].axhline(0, color="0.6", lw=0.6)
ax[1].set_xlabel("d (um)"); ax[1].set_ylabel(r"$V/I^2$ / length (V A$^{-2}$ m$^{-1}$)")
ax[1].set_title("thermal injection", fontsize=9)
ax[2].plot(lsse["T"], lsse["sigma_sse"] * 1e9, "o-", color="C1", ms=3)
ax[2].set_xlabel("T (K)"); ax[2].set_ylabel(r"$\sigma_{SSE}$ (nV/K)"); ax[2].set_title("LSSE, 1 um film", fontsize=9)
fig.tight_layout()
out = os.path.join("results", "experiments")
os.makedirs(out, exist_ok=True)
fig.savefig(os.path.join(out, "nonlocal_lsse.png"), dpi=150)
print("figure:", os.path.join(out, "nonlocal_lsse.png"))
