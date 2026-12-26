"""
Collisions: how the quasiparticles relax.

    relaxation_rate     order-n rate of the force drive ('same' 1/tau, or 'adiabatic' n/tau, Varshney et al.)
    mode_rates          rate of every mode: constant 1/tau, Gilbert 1/tau + 2 alpha |eps|, or any rate(|eps|)
    pair_rates          rate of a coherence (n, m): (G_n + G_m)/2
    pair_den            1 + i (L_n - L_m) / G_nm  (steady state rho = F / den)
    kubo_mori_weights   W_nm = (w_n - w_m)/(L_n - L_m), w'(L_n) on the diagonal (Kubo-Mori local equilibrium)
The single and two-channel (energy-conserving) relaxation of finite pieces is built from these in
geometries/heater.py.  Rates between several species: next versions.
"""
import numpy as np

from .statistics import w_occ, Bose


def relaxation_rate(relaxation, n):
    """Relaxation rate of order n in units of 1/tau: 1 ('same') or n ('adiabatic')."""
    if relaxation == "same":
        return 1
    if relaxation == "adiabatic":
        return n
    raise ValueError("relaxation must be 'same' or 'adiabatic'")


def mode_rates(L, tau, alpha=0.0, rate=None):
    """Relaxation rate of every mode of energy L: rate(|L|) if given, else 1/tau + 2 alpha |L|."""
    if rate is not None:
        return np.asarray(rate(np.abs(L)), float)
    return 1.0 / tau + 2.0 * alpha * np.abs(L)


def pair_rates(G):
    """Rate of the coherence between modes n and m: (G_n + G_m)/2."""
    return 0.5 * (G[:, None] + G[None, :])


def pair_den(L, tau, alpha=0.0, rate=None):
    """1 + i (L_n - L_m) / G_nm: the steady state is rho = F / den.  G_nm = 1/tau (constant), or the pair rate
    (G_n + G_m)/2 with G_n = 1/tau + 2 alpha |L_n| (Gilbert) or rate(|L_n|) (energy-dependent relaxation)."""
    if alpha == 0.0 and rate is None:
        return 1.0 + 1j * tau * (L[:, None] - L[None, :])
    return 1.0 + 1j * (L[:, None] - L[None, :]) / pair_rates(mode_rates(L, tau, alpha, rate))


def kubo_mori_weights(L, T, h=None, tol=1e-9):
    """W_nm = (w_n - w_m)/(L_n - L_m), and w'(L_n) for degenerate pairs: the first-order Kubo-Mori local equilibrium is
    F = -(1/T) W o (T^-1 eta H_v T)."""
    w = w_occ(L, T)
    if h is None:                                          # exact: w'(L) = -n(1+n)/T at E = |L|
        wp = Bose.docc_dE(L, T)
    else:
        wp = (w_occ(L + h, T) - w_occ(L - h, T)) / (2 * h)
    dL = L[:, None] - L[None, :]
    deg = np.abs(dL) < tol
    return np.where(deg, 0.5 * (wp[:, None] + wp[None, :]), (w[:, None] - w[None, :]) / np.where(deg, 1.0, dL))
