"""Tutorial 12: NV relaxation rate above a 2D ferromagnet against Chatterjee, Rodriguez-Nieva, Demler (2019), Eq. (16)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from checks import Report, reference, results_folder, load, inputs  # noqa: E402

out = results_folder("tutorial_12")
ch = reference("chatterjee2019_nv_relaxometry")
cfg = inputs(out)
S, J = cfg["model"]["S"], -cfg["interaction"][0]["J"]            # J > 0: ferromagnetic exchange in meV
a = cfg["lattice"]["a"] * cfg["units"]["length_A"] * 1e-10          # nearest-neighbour distance (m)
meV = 1.602176634e-22
A = 0.75 * J * S * meV * a ** 2 / ch.HBAR                           # eps_q = hbar A q^2 (m^2/s) at small q
n_s = 2 / (1.5 * np.sqrt(3) * a ** 2)                               # spins per area (two per honeycomb cell)
G_NV = 2.0028                                                       # NV g factor: spin-1 NV -> spin-1/2 qubit

runs = [(ex["T"], load(out, f"experiment_{k}_nv.json")) for k, ex in enumerate(cfg["experiment"], 1)]
(T1, d1), (T2, d2) = runs[0], runs[1]
h, f = np.array(d1["heights_m"]), np.array(d1["frequencies_Hz"])
G1, G2 = np.array(d1["rate"]), np.array(d2["rate"])                 # [frequency, height]
w = 2 * np.pi * f[0]

r = Report("Tutorial 12: NV relaxometry above a 2D ferromagnet, Chatterjee et al. (2019)")
r.close(f"Gamma({h[0] * 1e9:g} nm) / Gamma({h[-1] * 1e9:g} nm), {f[0] / 1e9:g} GHz", G1[0, 0] / G1[0, -1],
        ch.fm_form(w, T1, h[0], A) / ch.fm_form(w, T1, h[-1], A), rtol=0.01, source="exp(-2 q_w d)")
r.close(f"Gamma({T2:g} K) / Gamma({T1:g} K), {f[0] / 1e9:g} GHz", G2[0, 0] / G1[0, 0],
        ch.coth_factor(w, T2) / ch.coth_factor(w, T1), rtol=1e-6, source="coth(w/2T)")
r.close(f"Gamma({f[-1] / 1e9:g} GHz) / Gamma({f[0] / 1e9:g} GHz), {h[0] * 1e9:g} nm", G1[-1, 0] / G1[0, 0],
        ch.fm_form(2 * np.pi * f[-1], T1, h[0], A) / ch.fm_form(w, T1, h[0], A), rtol=0.01, source="Eq. (16)")
ratio = np.concatenate([(G / ch.fm_form(2 * np.pi * f[:, None], T, h[None, :], A)).ravel() for T, G in ((T1, G1), (T2, G2))])
r.close(f"spread of Gamma / Eq. (16) form, {len(ratio)} points", np.ptp(ratio) / np.mean(ratio), 0.0, atol=0.015,
        source="w coth(w/2T) exp(-2 q_w d)")
qubit = G1[0, 0] * (2 / G_NV) ** 2 / 2
r.close("absolute: qubit rate / Eq. (16)", qubit / ch.eq16(w, T1, h[0], J * S * meV, a), 4 * np.pi * n_s * a ** 2,
        rtol=0.02, source="= 4 pi n_s a^2, conventions: README")
r.finish()
