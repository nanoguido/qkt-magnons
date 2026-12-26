"""
Spin-qubit / NV relaxometry above a 2D magnet: experiments/nv_relaxometry.py (LSWT structure factor + dipolar
filter + golden rule) against Chatterjee et al., PRB 99, 104425 (2019), Sec. IV A (reference.py).

  1. honeycomb FM (model.toml; S = 1/2, J = 1 meV, a = 4 A, gapless): spin-1 NV along z, frequencies 1-8 GHz,
     heights 1-8 nm, T = 0.1, 4, 300 K; points with q_w d <= 3 and q_w a <= 0.3 (quadratic band, resonant magnons
     dominate the Lorentzian tails).  Compared: the scale-free form w coth(w/2T) e^{-2 q_w d} of Eq. (16), the closed
     form derived in reference.fm_closed, and the absolute value of Eq. (16) for a spin-1/2 qubit (H = muB sigma.B);
  2. Neel AFM on the same lattice (J1 = +1 meV): frequencies 10-80 GHz, heights 1-8 nm, T = 4, 300 K; compared with
     the w^4 coth(w/2T) e^{-2 q_w d} law of the paper and reference.afm_closed.
Magnon linewidth (Lorentzian FWHM): 0.5 % of h f.  Cost: about 2 minutes on one core.
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import common  # noqa: E402
import reference as REF  # noqa: E402
from qinetic import config as C  # noqa: E402
from qinetic.experiments import neutron as NE  # noqa: E402
from qinetic.experiments import nv_relaxometry as NV  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
F_FM = np.array([1.0, 2.0, 4.0, 8.0]) * 1e9
F_AFM = np.array([10.0, 20.0, 40.0, 80.0]) * 1e9
HS = np.array([1.0, 2.0, 4.0, 8.0]) * 1e-9
T_FM = np.array([0.1, 4.0, 300.0])
T_AFM = np.array([4.0, 300.0])
REL_WIDTH = 5e-3
GAMMA_QUBIT = 2 * NV.MU_B / NV.HBAR          # H = muB sigma.B = 2 muB S.B


def rate(m, h, f, T, nq=400):
    E = NV.HBAR * 2 * np.pi * f / NV.MEV
    r = NV.relaxation_rate(m, h, f, T, linewidth=REL_WIDTH * E, nq=nq, ntheta=12)
    return r[1]["gamma"], r[-1]["gamma"]


def main():
    t0 = time.time()
    cfg = C.load(os.path.join(HERE, "model.toml")); m = C.model_from_config(cfg)
    S, J, a = cfg["model"]["S"], -cfg["interaction"][0]["J"], cfg["lattice"]["a"]
    lat = m["lattice"]; n_s = len(lat.sites) / (lat.cell_area * 1e-20)
    A = 0.75 * J * S * a ** 2 * NV.MEV / NV.HBAR * 1e-20                    # rad/s m^2
    rows = []
    for f in F_FM:
        w = 2 * np.pi * f; qw = np.sqrt(w / A)
        for h in HS:
            if qw * h > 3 or qw * a * 1e-10 > 0.3:
                continue
            for T in T_FM:
                gp, gm = rate(m, h, f, T)
                rows.append((f, h, T, qw * h, gp, gm, REF.fm_closed(w, T, h, A, n_s, S, NV.GAMMA_NV),
                             REF.fm_form(w, T, h, A), REF.eq16(w, T, h, J * S * NV.MEV, a * 1e-10)))
        print(f"FM f = {f/1e9:.0f} GHz done ({time.time()-t0:.0f} s)", flush=True)
    out = {"fm": np.array(rows)}     # f, h, T, q_w h, Gamma(+), Gamma(-), closed, form, Eq.(16) [qubit]
    out["fm_qubit_factor"] = (GAMMA_QUBIT / NV.GAMMA_NV) ** 2 / 2          # spin-1 NV -> spin-1/2 qubit
    out["n_s_a2"] = n_s * (a * 1e-10) ** 2

    cfg2 = C.load(os.path.join(HERE, "model.toml"))
    cfg2["interaction"][0]["J"] = J; cfg2["lattice"]["spins"] = [1, -1]
    m2 = C.model_from_config(cfg2)
    c = NE.lswt_modes(m2, np.array([[1e-4, 0.0]])).energies[0, 0] / 1e-4 * NV.MEV / NV.HBAR * 1e-10   # rad/s m
    rows = []
    for f in F_AFM:
        w = 2 * np.pi * f; qw = w / c
        for h in HS:
            if qw * h > 3:
                continue
            for T in T_AFM:
                gp, gm = rate(m2, h, f, T, nq=600)
                rows.append((f, h, T, qw * h, gp, gm, REF.afm_closed(w, T, h, c, n_s, S, a * 1e-10, NV.GAMMA_NV),
                             REF.afm_form(w, T, h, c)))
        print(f"AFM f = {f/1e9:.0f} GHz done ({time.time()-t0:.0f} s)", flush=True)
    out["afm"] = np.array(rows)      # f, h, T, q_w h, Gamma(+), Gamma(-), closed, form
    out["afm_c"] = c
    common.save(__file__, out, dict(model=cfg, f_fm=F_FM, f_afm=F_AFM, h=HS, T_fm=T_FM, T_afm=T_AFM,
                                     linewidth=f"{REL_WIDTH} h f (Lorentzian FWHM)", nv_axis="z"))
    print(f"done in {time.time()-t0:.0f} s")


if __name__ == "__main__":
    main()
