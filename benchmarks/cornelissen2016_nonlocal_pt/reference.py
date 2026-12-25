"""
Reference values and closed formulas of
  L. J. Cornelissen, K. J. H. Peters, G. E. W. Bauer, R. A. Duine and B. J. van Wees, "Magnon spin transport driven
  by the magnon chemical potential in a magnetic insulator", PRB 94, 014412 (2016), arXiv:1604.03706  (CPBDW),
and the fit function of
  L. J. Cornelissen, J. Liu, R. A. Duine, J. Ben Youssef and B. J. van Wees, "Long-distance transport of magnon spin
  information in a magnetic insulator at room temperature", Nat. Phys. 11, 1022 (2015).
All numbers below are quoted from the text and tables of CPBDW (arXiv source, v1; equation and table numbers of
that version); none is digitized from a figure.
"""
import math

from scipy.special import zeta

# ---------------------------------------------------------------- CPBDW Table II (YIG|Pt, room temperature)
A_YIG = 12.376e-10          # m, lattice constant
S_CELL = 10                 # spin per YIG unit cell
J_S = 8.458e-40             # J m^2, spin-wave stiffness
LAMBDA_M = 9.4e-6           # m, magnon spin diffusion length (fit, also Nat. Phys. 2015)
SIGMA_M = 5e5               # S/m, magnon spin conductivity (fit of the 2D model)
G_MIX = 1.6e14              # S/m^2, real part of the spin-mixing conductance (from SMR, Sec. III A 2)
SIGMA_PT = 2.0e6            # S/m
LAMBDA_S = 1.5e-9           # m
THETA = 0.11
T0 = 300.0                  # K

# ---------------------------------------------------------------- statements of the text
GS_OVER_GMIX = 0.06         # Sec. II C, below Eq. 10
G_S = 9.6e12                # S/m^2, Sec. III B 3
MU_S_A = 9.6e-6             # V, injector accumulation at I = 100 uA, geometry A (Sec. III B 2)
MU_S_B = 7.7e-6             # V, geometry B
ETA_S_SATURATION = 4e-3     # spin transfer efficiency for d -> 0 (equivalent circuit, Sec. III C 2)
CURRENT = 100e-6            # A
SMR = 2.6e-4                # Delta rho / rho measured (Fig. 4), Pt thickness 13.5 nm

# CPBDW Table III: the two lateral geometries (YIG thickness 200 nm for A, 210 nm for B)
GEOMETRY = {"A": dict(width=140e-9, thickness=13.5e-9, t_yig=200e-9, d=(0.2e-6, 5e-6)),
            "B": dict(width=300e-9, thickness=7e-9, t_yig=210e-9, d=(2e-6, 42.5e-6))}
T_PT_FIG3 = 10e-9           # Pt thickness of the 1D curve (Fig. 3)


# ---------------------------------------------------------------- closed formulas
def mu_s(j_c, t, ls=LAMBDA_S, sigma=SIGMA_PT, theta=THETA):
    """Eq. 20: mu_s = 2 theta j_c (l_s / sigma_e) tanh(t / 2 l_s)."""
    return 2 * theta * j_c * ls / sigma * math.tanh(t / (2 * ls))


def g_s_eq17(T=T0, g_mix=G_MIX):
    """Eq. 10: g_s = 3 zeta(3/2) g_mix / (2 pi s Lambda^3),  Lambda = sqrt(4 pi J_s / k_B T)."""
    kB = 1.380649e-23
    Lam = math.sqrt(4 * math.pi * J_S / (kB * T))
    return 3 * zeta(1.5) * g_mix / (2 * math.pi * (S_CELL / A_YIG ** 3) * Lam ** 3)


def smr(g_mix, t=13.5e-9, ls=LAMBDA_S, sigma=SIGMA_PT, theta=THETA):
    """Eq. 14 (Chen et al.): Delta rho / rho = theta^2 (l_s/t) 2 l_s g tanh^2(t/2l_s) / (sigma + 2 l_s g coth(t/l_s))."""
    return theta ** 2 * ls / t * 2 * ls * g_mix * math.tanh(t / (2 * ls)) ** 2 / (
        sigma + 2 * ls * g_mix / math.tanh(t / ls))


def eta_transparent(d, t, sm=SIGMA_M, lm=LAMBDA_M, se=SIGMA_PT, ls=LAMBDA_S, theta=THETA):
    """Eq. 15 (sigma_m/l_m, sigma_e/l_s << g_s, t >> l_s)."""
    return theta ** 2 * lm * se * sm / (t * (sm ** 2 + (lm / ls) ** 2 * se ** 2)) / math.sinh(d / lm)


def eta_transparent_metal(d, t, sm=SIGMA_M, lm=LAMBDA_M, se=SIGMA_PT, ls=LAMBDA_S, theta=THETA):
    """Eq. 16 (additionally sigma_m ~ sigma_e and l_m >> l_s)."""
    return theta ** 2 * ls ** 2 * sm / (lm * t * se) / math.sinh(d / lm)


def eta_opaque(d, t, gs=G_S, sm=SIGMA_M, lm=LAMBDA_M, se=SIGMA_PT, ls=LAMBDA_S, theta=THETA):
    """Eq. 17 (interfaces dominate)."""
    return theta ** 2 * gs ** 2 * ls ** 2 * lm / (t * se * sm) / math.sinh(d / lm)


def eta_s_circuit(d, w, t, l=1.0, t_yig=200e-9, gs=G_S, sm=SIGMA_M, se=SIGMA_PT, ls=LAMBDA_S):
    """Eq. 25: eta_s = R_Pt / (R_YIG + 2 R_int + 2 R_Pt),  R_Pt = l_s / (sigma A_int tanh(t/l_s)),
    R_int = 1 / (g_s A_int),  R_YIG = d / (sigma_m A_YIG),  A_int = w l,  A_YIG = l t_YIG  (no relaxation: d < l_m)."""
    A_int, A_yig = w * l, l * t_yig
    R_pt = ls / (se * A_int * math.tanh(t / ls))
    return R_pt / (d / (sm * A_yig) + 2 / (gs * A_int) + 2 * R_pt)


def nat_phys_form(d, C, lam):
    """Nat. Phys. 11, 1022 (2015): R_nl = (C/lam) exp(d/lam) / (1 - exp(2d/lam))."""
    return (C / lam) * math.exp(d / lam) / (1 - math.exp(2 * d / lam))
