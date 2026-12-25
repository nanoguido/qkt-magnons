"""
Reference of Zhang and Cheng, Phys. Rev. Applied 16, 034035 (2021) (arXiv:2103.06870): their closed formulas,
implemented independently of the package, in their dimensionless form.

Model (their Sec. II): up and down magnons, densities rho_up, rho_dn, spin Nernst coefficients sigma_up = -sigma_dn
= sigma, diffusion D_m, lifetime tau_m, lambda_m = sqrt(D_m tau_m); interface G (m/s) on each species, leads of
thickness d, spin diffusion lambda_e, D_e;  eta_m = G lambda_m / D_m,  eta_e = G lambda_e / D_e.

  Eq. (5)  V = -d_xT (sigma theta_s L)/(e G d) eta_m eta_e tanh(d/2lambda_e)
                 / [eta_m + coth(w/2lambda_m)(1 + 2 eta_e coth(d/lambda_e))]
  ballistic (w << lambda_m):  V = -d_xT (w L/2d)(sigma theta_s/(e D_m)) eta_e tanh(d/2lambda_e)/[1 + 2 eta_e coth(d/lambda_e)]
  Eq. (6)  (w >> lambda_m, d >> lambda_e):  V = -d_xT (sigma theta_s L/(e d)) G lambda_e lambda_m
                 / [D_e D_m + G (D_e lambda_m + 2 D_m lambda_e)]
  Eq. (8)  open edges:  rho_s(y) = -2 d_xT (sigma lambda_m / D_m) sech(w/2lambda_m) sinh(y/lambda_m)
Fig. 2 plots V in units of -d_xT sigma theta_s L/(e G lambda_e) with eta_m = eta_e = 16; Fig. 3 rho_s for
w = 5 lambda_m in units of -2 d_xT sigma lambda_m / D_m.
Estimates in the text: g_r = 1e18 m^-2 -> G ~ 526 ... 1645 m/s (10 ... 40 K), tau_m ~ 10 ns, lambda_m ~ 1 um,
tau_e ~ 10 ps, lambda_e ~ 1 nm, eta_m ~ eta_e ~ 16 at 40 K; sigma ~ 2.5e-2 k_B/hbar (CrSiTe3); d_xT ~ 0.1 ... 1 K/um;
"edge spin accumulation roughly 1e13 ... 1e14 hbar/m^2" (film of about ten layers).
"""
import numpy as np

KB, HBAR = 1.380649e-23, 1.054571817e-34


def V_eq5(w_l, d_le, eta_m, eta_e):
    """Eq. (5) in units of -d_xT sigma theta L/(e G lambda_e); w_l = w/lambda_m, d_le = d/lambda_e."""
    return (1.0 / d_le) * eta_m * eta_e * np.tanh(d_le / 2) / (eta_m + (1 + 2 * eta_e / np.tanh(d_le)) / np.tanh(w_l / 2))


def V_ballistic(w_l, d_le, eta_m, eta_e):
    """Ballistic limit in the same unit: (w/2lambda_m)(lambda_e/d) eta_m eta_e tanh(d/2lambda_e)/(1 + 2 eta_e coth)."""
    return 0.5 * w_l / d_le * eta_m * eta_e * np.tanh(d_le / 2) / (1 + 2 * eta_e / np.tanh(d_le))


def V_eq6(d_le, eta_m, eta_e):
    """Eq. (6) in the same unit: (lambda_e/d) eta_m eta_e / (1 + eta_m + 2 eta_e)."""
    return (1.0 / d_le) * eta_m * eta_e / (1 + eta_m + 2 * eta_e)


def rho_eq8(y_l, w_l):
    """Eq. (8) in units of -2 d_xT sigma lambda_m / D_m; y_l = y/lambda_m."""
    return np.sinh(y_l) / np.cosh(w_l / 2)


def edge_density_estimate(sigma_kB_hbar=2.5e-2, dxT=1e6, lam=1e-6, tau=10e-9, layers=1):
    """Edge spin density (hbar/m^2) from Eq. (8) at w >> lambda_m with the numbers of the text:
    |rho_s| = 2 sigma d_xT lambda_m / D_m per layer (sigma a 2D coefficient in k_B/hbar), D_m = lambda_m^2/tau_m."""
    sigma = sigma_kB_hbar * KB / HBAR
    return 2 * sigma * dxT * lam / (lam ** 2 / tau) * layers
