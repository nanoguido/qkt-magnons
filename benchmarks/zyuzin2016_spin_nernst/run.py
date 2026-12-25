"""
Zyuzin and Kovalev (2016): bands, Berry curvature and spin Nernst coefficient of the J-D honeycomb antiferromagnet,
qkt-magnons against the closed formulas of the paper (reference.py).

  1. bands and Berry curvature on a grid, D = 0.1 and 0.2 (their figures): the k map between frames is
     k_theirs = sqrt(3) R(150 deg) k_ours (lengths: their lattice constant 1 = our sqrt(3) nearest-neighbour
     distances), and Omega_ours = 3 Omega_theirs;
  2. alpha^s_xy(T) for D = 0.05, 0.1, 0.2 and 0.02 <= T/JS <= 2, per unit area (dimensionless, units of k_B);
  3. the low-temperature law, Eq. (17).
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import common  # noqa: E402
import reference as REF  # noqa: E402
from qktmag import config as C, QKTGrid, responses as R  # noqa: E402
from qktmag.engines.kinetic import band_curvature  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DS = (0.05, 0.1, 0.2)
TS = np.geomspace(0.02, 2.0, 25)
ROT = np.radians(150.0)
MAP = np.sqrt(3) * np.array([[np.cos(ROT), -np.sin(ROT)], [np.sin(ROT), np.cos(ROT)]])


def model(D):
    c = C.load(os.path.join(HERE, "model.toml"))
    c["interaction"][1]["D"] = D
    return C.model_from_config(c), c


def grid_N(T):
    """k grid resolving the thermal magnons near the gapless Gamma point (k ~ T / v, v ~ 1.5 JS)."""
    return int(min(1500, max(240, 60 / T)))


def main():
    t0 = time.time(); out = {"T": TS, "D": np.array(DS)}
    for D in (0.1, 0.2):                                           # 1. bands and curvature
        m, _ = model(D)
        g = QKTGrid(m, N=90, shift=0.37)
        kt = g.k.reshape(-1, 2) @ MAP.T
        Ep, Em = REF.bands(kt[:, 0], kt[:, 1], D)
        L = g.L.reshape(-1, 2); Om = band_curvature(g).reshape(-1, 2)
        out[f"band_err_D{D}"] = max(np.abs(L[:, 0] - Ep).max(), np.abs(-L[:, 1] - Em).max())
        out[f"curv_err_D{D}"] = np.abs(Om[:, 0] - 3 * REF.omega(kt[:, 0], kt[:, 1])).max()
        out[f"curv_max_D{D}"] = np.abs(Om[:, 0]).max()
        print(f"D={D}: band error {out[f'band_err_D{D}']:.1e}, curvature error {out[f'curv_err_D{D}']:.1e}", flush=True)
    for D in DS:                                                   # 2. alpha^s(T)
        ours, ref = [], []
        m, _ = model(D)
        for T in TS:
            N = grid_N(T)
            g = QKTGrid(m, N=N, shift=0.5)
            ours.append(R.linear(g, T, "spin", "gradient")["hall"] / g.cell_area)
            ref.append(REF.alpha_s(T, D, N))
            print(f"D={D} T={T:.4f} N={N}: ours {ours[-1]:+.6e}  ref {ref[-1]:+.6e}  ratio {ours[-1]/ref[-1]:.6f}"
                  f"  ({time.time()-t0:.0f} s)", flush=True)
        out[f"ours_D{D}"] = np.array(ours); out[f"ref_D{D}"] = np.array(ref)
        out[f"eq17_D{D}"] = REF.alpha_s_lowT(TS, D)
    _, cfg = model(0.1)
    common.save(__file__, out, dict(model=cfg, D=list(DS), T=TS, grid="N = min(1500, max(240, 60/T)), shift 0.5",
                                     k_map="k_theirs = sqrt(3) R(150 deg) k_ours"))
    print(f"done in {time.time()-t0:.0f} s")


if __name__ == "__main__":
    main()
