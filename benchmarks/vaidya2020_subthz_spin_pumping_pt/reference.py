"""
Reference of Vaidya et al., Science 368, 160 (2020) [arXiv:2005.01203]: ISHE voltage of coherent sub-THz spin
pumping from MnF2 into Pt, their Eq. (4), implemented independently of the package:

    V_ISHE = L theta_S (H_A/H_E) (lambda/d_N) hbar e (gamma B_perp)^2 / (alpha^2 omega_R)
             * g_r tanh(d_N / 2 lambda) / (h sigma + 2 lambda e^2 g_r coth(d_N / 2 lambda))

L: distance between the voltage leads (not printed in the main text), gamma = g mu_B / hbar (gamma_e),
omega_R = 2 pi f.  Numbers below their Eq. (4): H_A/H_E ~ 1.8 %, alpha ~ 0.5e-3, d_N ~ 4 nm, theta ~ 0.08,
lambda ~ 1.4 nm, sigma ~ 4e6 S/m; at the 240 GHz resonance B_perp ~ 200 mG and V ~ 25 nV, from which
g_r ~ 2.86e18 m^-2 (~0.66 e^2/h per unit cell area).
"""
import os

import numpy as np

try:
    import tomllib
except ModuleNotFoundError:                     # Python < 3.11
    import tomli as tomllib

HERE = os.path.dirname(os.path.abspath(__file__))
HBAR, E, H = 1.054571817e-34, 1.602176634e-19, 2 * np.pi * 1.054571817e-34
GAMMA_E = 1.76085963023e11                      # rad / (s T)

with open(os.path.join(HERE, "model.toml"), "rb") as f:
    P = tomllib.load(f)


def precession_factor(HA_HE=None, B=None, alpha=None, f_GHz=None):
    """P = (H_A/H_E) (gamma B_perp)^2 / (alpha^2 omega_R)  (1/s)."""
    a = P["antiferromagnet"]
    HA_HE = a["H_A_over_H_E_quoted"] if HA_HE is None else HA_HE
    B = P["light"]["B_perp_T"] if B is None else B
    alpha = a["alpha"] if alpha is None else alpha
    w = 2 * np.pi * 1e9 * (a["frequency_GHz"] if f_GHz is None else f_GHz)
    return HA_HE * (GAMMA_E * B) ** 2 / (alpha ** 2 * w)


def eq4(L, g_r, **kw):
    """Their Eq. (4) (V)."""
    p = P["platinum"]
    d, th, lam, s = p["d_N"], p["theta_SH"], p["lambda_N"], p["sigma_N"]
    x = d / (2 * lam)
    return (L * th * (lam / d) * HBAR * E * precession_factor(**kw) * g_r * np.tanh(x)
            / (H * s + 2 * lam * E ** 2 * g_r / np.tanh(x)))


def g_r_from_voltage(V, L, **kw):
    """Invert Eq. (4) for g_r:  V = c g_r / (h sigma + b g_r)  ->  g_r = V h sigma / (c - V b)."""
    p = P["platinum"]
    d, th, lam, s = p["d_N"], p["theta_SH"], p["lambda_N"], p["sigma_N"]
    x = d / (2 * lam)
    c = L * th * (lam / d) * HBAR * E * precession_factor(**kw) * np.tanh(x)
    b = 2 * lam * E ** 2 / np.tanh(x)
    return V * H * s / (c - V * b)


def implied_lead_distance():
    """L for which Eq. (4) with the printed numbers gives V = 25 nV at g_r = 2.86e18 m^-2."""
    m = P["measurement"]
    return m["V_ISHE"] / eq4(1.0, m["g_r_extracted"])


def per_cell_area(g_r, face="ab"):
    """g_r in units of e^2/h per unit-cell face area (a^2 for the (001) face, a c for (100))."""
    a, c = P["antiferromagnet"]["a_A"] * 1e-10, P["antiferromagnet"]["c_A"] * 1e-10
    return g_r * (a * a if face == "ab" else a * c)
