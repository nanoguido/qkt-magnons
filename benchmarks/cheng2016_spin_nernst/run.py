"""
Cheng, Okamoto and Xiao (2016): magnon spin Nernst coefficient of MnPS3-like honeycomb antiferromagnets.

  1. spectrum of the J1-D2-K model against Eq. (6) (frame independent: |f(k)| and |g(k)| from our own bonds);
  2. map alpha^s_xy(T, D2), T = 1..100 K, D2 = 0.02..0.5 meV, for three variants:
       A  J1 J2 J3 + Kc = -0.00215 (reading A: K S = -0.0086), the default;
       B  J1 J2 J3 + Kc = -0.00344 (reading B: Kc S = -0.0086);
       C  J1 only (their Eq. 3) + Kc = -0.00215;
     the location of the extremum and the sign reversal are compared with the text of the paper;
  3. convergence: the row D2 = 0.21 meV again at a finer grid.
"""
import copy
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import common  # noqa: E402
import reference as REF  # noqa: E402
from qinetic import config as C, QKTGrid, responses as R  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = C.load(os.path.join(HERE, "model.toml"))
TK = np.geomspace(1.0, 100.0, 40)
D2S = np.round(np.linspace(0.02, 0.50, 25), 4)
VARIANTS = {"A": dict(K=-0.00215, j23=True), "B": dict(K=-0.00344, j23=True), "C": dict(K=-0.00215, j23=False)}


def cfg(D2, K=-0.00215, j23=True):
    c = copy.deepcopy(BASE)
    c["interaction"][1]["D"] = float(D2)
    c["anisotropy"]["K"] = K
    if not j23:
        c["interaction"] = c["interaction"][:2]
    return c


def alpha(c, T_meV, N):
    g = QKTGrid(C.model_from_config(c), N=N, shift=0.5)
    return R.linear(g, T_meV, "spin", "gradient")["hall"] / g.cell_area


def spectrum_check():
    """Our bands of the J1-D2-K model against Eq. (6), with f and g built from our own bond vectors."""
    S, J1, D2, Kc = 2.5, 1.54, 0.21, -0.00215
    m = C.model_from_config(cfg(D2, Kc, j23=False))
    g = QKTGrid(m, N=60, shift=0.37)
    k = g.k.reshape(-1, 2)
    d = np.array([[0.0, -1.0], [np.sqrt(3) / 2, 0.5], [-np.sqrt(3) / 2, 0.5]])      # A -> B
    a = np.array([[np.sqrt(3), 0.0], [-np.sqrt(3) / 2, 1.5], [-np.sqrt(3) / 2, -1.5]])  # three second neighbours
    f_abs = np.abs(np.exp(1j * k @ d.T).sum(1))
    gk = 2 * np.sin(k @ a.T).sum(1)
    wa, wb = REF.bands(f_abs, gk, J1, D2, Kc * (2 * S - 1) / S, S)
    L = g.L.reshape(-1, 2)
    ours = np.sort(np.stack([L[:, 0], -L[:, 1]], 1), 1)
    ref1 = np.sort(np.stack([wa, wb], 1), 1)
    # the set {w_alpha, w_beta} is fixed; which one sits at k or -k depends on the orientation of xi_ij
    return float(np.abs(ours - ref1).max())


def main():
    t0 = time.time(); out = {"TK": TK, "D2": D2S}
    out["band_err"] = spectrum_check()
    print(f"spectrum vs Eq. (6): max error {out['band_err']:.1e} meV", flush=True)
    for name, v in VARIANTS.items():
        A = np.zeros((len(D2S), len(TK)))
        for i, D2 in enumerate(D2S):
            for j, T in enumerate(TK):
                A[i, j] = alpha(cfg(D2, **v), T / REF.KELVIN_PER_MEV, 300)
            print(f"{name} D2={D2:.3f}: min {A[i].min():+.3e} at {TK[A[i].argmin()]:.1f} K, "
                  f"max {A[i].max():+.3e} at {TK[A[i].argmax()]:.1f} K  ({time.time()-t0:.0f} s)", flush=True)
        out[f"alpha_{name}"] = A
    i21 = int(np.argmin(np.abs(D2S - 0.21)))
    out["row021_N300"] = out["alpha_A"][i21]
    out["row021_N450"] = np.array([alpha(cfg(D2S[i21], **VARIANTS["A"]), T / REF.KELVIN_PER_MEV, 450) for T in TK])
    common.save(__file__, out, dict(model=BASE, variants=VARIANTS, TK=TK, D2=D2S, grid="N = 300 (450 check), shift 0.5"))
    print(f"done in {time.time()-t0:.0f} s")


if __name__ == "__main__":
    main()
