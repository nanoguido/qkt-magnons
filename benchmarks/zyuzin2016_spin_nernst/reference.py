"""
Reference of Zyuzin and Kovalev, PRL 117, 217203 (2016): their closed formulas, implemented independently of the
package, in their own frame (lattice constant 1, nearest-neighbour distance 1/sqrt(3)), energies in JS.

  Eq. (13)  E_k = JS (Delta_k + sqrt(9 - |gamma_k|^2))            (block I; block II has Delta_k -> -Delta_k)
            gamma_k = 2 exp(i k_x/(2 sqrt3)) cos(k_y/2) + exp(-i k_x/sqrt3)
            Delta_k = 2 (D/J) [sin k_y - 2 sin(k_y/2) cos(sqrt3 k_x/2)]
  Eq. (16)  Omega_xy(k) = -3/(2 (9 - |gamma|^2)^(3/2)) [d_x Re g d_y Im g - d_y Re g d_x Im g]
  Eq. (15)  J_O = -(1/V) sum_k 2 Omega(k) [c1(E_k) - c1(E_-k)] grad chi,  c1(x) = int_0^x eta g'(eta) d eta,
            g = 1/(e^(eta/T) - 1), chi = -T(r)/T,  J_O = -alpha^s grad T   (spin density a^+a - b^+b)
  Eq. (17)  low T, Gamma point: J_x = 5 zeta(5)/(9 sqrt3 pi) (D/J) (T/JS)^4 d_yT

alpha^s_xy is dimensionless in two dimensions (units of k_B), so it does not depend on the unit of length.
"""
import numpy as np
from scipy.special import zeta

S3 = np.sqrt(3.0)
B1 = 2 * np.pi * np.array([1 / S3, 1.0])          # reciprocal of a1 = (sqrt3, 1)/2, a2 = (sqrt3, -1)/2
B2 = 2 * np.pi * np.array([1 / S3, -1.0])


def gamma(kx, ky):
    return 2 * np.exp(1j * kx / (2 * S3)) * np.cos(ky / 2) + np.exp(-1j * kx / S3)


def dgamma(kx, ky):
    """(d gamma/d kx, d gamma/d ky)."""
    gx = 2 * (1j / (2 * S3)) * np.exp(1j * kx / (2 * S3)) * np.cos(ky / 2) + (-1j / S3) * np.exp(-1j * kx / S3)
    gy = -np.exp(1j * kx / (2 * S3)) * np.sin(ky / 2)
    return gx, gy


def delta(kx, ky, D):
    return 2 * D * (np.sin(ky) - 2 * np.sin(ky / 2) * np.cos(S3 * kx / 2))


def bands(kx, ky, D):
    """The two magnon energies of block I at k: E_k and E_{-k} (Eq. 13); block II has the same pair at -k."""
    w = np.sqrt(9 - np.abs(gamma(kx, ky)) ** 2)
    d = delta(kx, ky, D)
    return w + d, w - d


def omega(kx, ky):
    g = gamma(kx, ky); gx, gy = dgamma(kx, ky)
    return -3 / (2 * (9 - np.abs(g) ** 2) ** 1.5) * (gx.real * gy.imag - gy.real * gx.imag)


def c1(x, T):
    """c1(x) = int^x eta g'(eta) d eta = x g(x) - T ln(1 - e^(-x/T)) up to a constant (it diverges at 0; only
    differences enter Eq. 15).  Check: d/dx [x g - T ln(1 - e^(-x/T))] = g + x g' - g = x g'."""
    return x / np.expm1(x / T) - T * np.log(-np.expm1(-x / T))


def alpha_s(T, D, N=600, shift=0.5):
    """alpha^s_xy from Eq. (15) on an N x N grid of their Brillouin zone (J_x = -alpha_xy d_yT)."""
    u = (np.arange(N) + shift) / N
    U, V = np.meshgrid(u, u, indexing="ij")
    k = U[..., None] * B1 + V[..., None] * B2
    kx, ky = k[..., 0], k[..., 1]
    Ep, Em = bands(kx, ky, D)                        # E_k, E_-k
    Om = omega(kx, ky)
    meas = abs(B1[0] * B2[1] - B1[1] * B2[0]) / N ** 2 / (2 * np.pi) ** 2
    # J_x = -sum 2 Om_xy [c1(E_k) - c1(E_-k)] d_y chi ,  d_y chi = -d_yT / T   ->  J_x = (2/T) sum Om dc1 d_yT
    Jx_per_dyT = (2 / T) * np.sum(Om * (c1(Ep, T) - c1(Em, T))) * meas
    return -Jx_per_dyT                               # alpha_xy, with J_x = -alpha_xy d_yT


def alpha_s_lowT(T, D):
    """Eq. (17), the Gamma-point contribution at T << JS, as alpha_xy (J_x = -alpha_xy d_yT)."""
    return -5 * zeta(5) / (9 * S3 * np.pi) * D * T ** 4
