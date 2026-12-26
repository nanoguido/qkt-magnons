"""
Du et al. (2017), Eqs. (1)-(2): NV relaxation rate with a magnon chemical potential, from experiments/nv_relaxometry.py
(LSWT FM proxy, model.toml).  NV axis z, f = 2.0 GHz, gap h x 1.5 GHz, height d = 5 nm; mu = 0 ... 0.95 gap;
T = 300 K (the paper's regime), 4 K and 0.1 K (Bose-Einstein corrections).
Cost: about 30 s on one core.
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
from qinetic.experiments import nv_relaxometry as NV  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
F_NV, F_GAP, H = 2.0e9, 1.5e9, 5e-9
TS = np.array([300.0, 4.0, 0.1])
MU_FRAC = np.linspace(0.0, 0.95, 11)


def main():
    t0 = time.time()
    cfg = C.load(os.path.join(HERE, "model.toml"))
    gap = NV.HBAR * 2 * np.pi * F_GAP / NV.MEV
    cfg["field"]["Bz"] = gap
    m = C.model_from_config(cfg)
    E = NV.HBAR * 2 * np.pi * F_NV / NV.MEV
    lw = 0.02 * (E - gap)
    G = np.zeros((len(TS), len(MU_FRAC), 3))          # gamma, absorption, emission (sigma = +1)
    for i, T in enumerate(TS):
        for j, x in enumerate(MU_FRAC):
            r = NV.relaxation_rate(m, H, F_NV, T, linewidth=lw, mu=x * gap, nq=400, ntheta=12)[1]
            G[i, j] = r["gamma"], r["absorption"], r["emission"]
        print(f"T = {T} K done ({time.time()-t0:.0f} s)", flush=True)
    mu = MU_FRAC * gap
    out = dict(T=TS, mu=mu, E=E, gap=gap, G=G,
               mu_ext=np.array([REF.mu_extracted(G[i, 0, 0], G[i, :, 0], E) for i in range(len(TS))]),
               mu_bose=np.array([REF.mu_extracted_bose(mu, E, NV.K_B * T / NV.MEV) for T in TS]))
    common.save(__file__, out, dict(model=cfg, f_nv=F_NV, f_gap=F_GAP, h=H, T=TS, mu_over_gap=MU_FRAC,
                                     linewidth=f"{lw} meV (Lorentzian FWHM)", nv_axis="z"))
    print(f"done in {time.time()-t0:.0f} s")


if __name__ == "__main__":
    main()
