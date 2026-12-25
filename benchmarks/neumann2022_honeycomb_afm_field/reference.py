"""
Reference of Neumann, Mook, Henk and Mertig, arXiv:2109.00278 (MnPS3 parameters, energies in meV).

Closed formulas for the classical critical fields (K = A, the sublattice anisotropy):
  Eq. (5)  g muB B1^(m) / S = sqrt((3 Jz + K)^2 - 9 J^2) - K          (AFM -> spin flop)
  Eq. (6)  g muB B2^(m) / S = 3 Jz + sqrt(9 J^2 + K^2) - K            (spin flop -> field polarized)
Table I (meV): A = 0:   B1 = 0.416, B2 = 23.107, B1^(t) = 0.416, B2^(t) = 1.901, B3^(t) = 13.368
               A = 0.1: B1 = 2.202, B2 = 22.860 (no topological transitions listed)
Topological phases (Fig. 2b, text): Chern number C1 of the lowest band in {0, -1, +1}; the transitions are gap
closings between the two magnon bands.
kappa_xy (Eq. 8) of the 2D layer divided by the interlayer distance 7.278 A gives their 3D conductivity.
"""
import numpy as np

J, JZ, JA, S = 1.54, 1.541, 0.02, 2.5
TABLE = {0.0: dict(B1m=0.416, B2m=23.107, B2t=1.901, B3t=13.368), 0.1: dict(B1m=2.202, B2m=22.860)}
INTERLAYER_M = 7.278e-10
KB_MEV_OVER_HBAR_W_PER_K = 1.380649e-23 * 1.602176634e-22 / 1.054571817e-34      # k_B * meV / hbar, W/K
KELVIN_PER_MEV = 11.604518


def B1(K, J=J, Jz=JZ, S=S):
    return S * (np.sqrt((3 * Jz + K) ** 2 - 9 * J ** 2) - K)


def B2(K, J=J, Jz=JZ, S=S):
    return S * (3 * Jz + np.sqrt(9 * J ** 2 + K ** 2) - K)
