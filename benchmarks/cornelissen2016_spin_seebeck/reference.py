"""
Reference of the LSSE benchmark: the one-dimensional magnon chemical-potential model of
  L. J. Cornelissen, K. J. H. Peters, G. E. W. Bauer, R. A. Duine and B. J. van Wees, PRB 94, 014412 (2016),
  Sec. III D, Eqs. 29-32 and Fig. 11 (CPBDW; equation numbers of arXiv:1604.03706v1),
with Table II (YIG|Pt at 300 K) and the bulk spin Seebeck coefficient L of Table I at tau = 0.1 ps.
Fig. 11: Pt thickness t = 10 nm, T0 = 300 K; "saturation sigma_SSE ~ 0.1 - 1 uV/K" (text).
"""
import math

from scipy.special import zeta

KB, E, HBAR = 1.380649e-23, 1.602176634e-19, 1.054571817e-34
J_S = 8.458e-40           # J m^2
LAMBDA_M = 9.4e-6         # m
SIGMA_M = 5e5             # S/m
G_S = 9.6e12              # S/m^2
SIGMA_PT = 2.0e6          # S/m
LAMBDA_S = 1.5e-9         # m
THETA = 0.11
T0 = 300.0                # K
T_PT = 10e-9              # m (Fig. 11)
TAU = 1e-13               # s (Fig. 11 caption)
SATURATION_RANGE = (1e-7, 1e-6)   # V/K, "0.1 - 1 uV/K"


def L_table(T=T0, tau=TAU, J_s=J_S):
    """Table I: L = 10 zeta(5/2) e J_s k_B T tau / (hbar^2 Lambda^3),  Lambda = sqrt(4 pi J_s / k_B T)."""
    Lam = math.sqrt(4 * math.pi * J_s / (KB * T))
    return 10 * zeta(2.5) * E * J_s * KB * T * tau / (HBAR ** 2 * Lam ** 3)


def sigma_sse(d, L=None, gs=G_S, sm=SIGMA_M, lm=LAMBDA_M, se=SIGMA_PT, ls=LAMBDA_S, theta=THETA, t=T_PT, T=T0):
    """Eq. 30: sigma_SSE = g_s l_s l_m L theta (cosh(d/l_m) - 1) /
                         (t sigma_e T0 [g_s l_m cosh(d/l_m) + sigma_m (1 + 2 g_s l_s / sigma_e) sinh(d/l_m)])."""
    L = L_table(T) if L is None else L
    C, S = math.cosh(d / lm), math.sinh(d / lm)
    return gs * ls * lm * L * theta * (C - 1) / (t * se * T * (gs * lm * C + sm * (1 + 2 * gs * ls / se) * S))


def sigma_sse_opaque(L=None, gs=G_S, sm=SIGMA_M, lm=LAMBDA_M, se=SIGMA_PT, ls=LAMBDA_S, theta=THETA, t=T_PT, T=T0):
    """Eq. 31 (opaque interface, d >> l_m): g_s l_s l_m L theta / (t T0 sigma_e sigma_m)."""
    L = L_table(T) if L is None else L
    return gs * ls * lm * L * theta / (t * T * se * sm)


def sigma_sse_transparent(L=None, se=SIGMA_PT, ls=LAMBDA_S, theta=THETA, t=T_PT, T=T0):
    """Eq. 32 (transparent interface, d -> infinity): l_s L theta / (t T0 sigma_e)."""
    L = L_table(T) if L is None else L
    return ls * L * theta / (t * T * se)
