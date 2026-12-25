"""
Du et al., Science 357, 195 (2017), Eqs. (1) and (2):

  Eq. (1)  Gamma_+-(mu) = n(omega_+-, mu) int D(omega_+-, k) f(k, d) dk + Gamma^0,  n(omega, mu) = k_B T / (hbar omega - mu)
           (Rayleigh-Jeans occupation, room temperature)
  Eq. (2)  mu = hbar omega_+- (1 - Gamma_+-(0) / Gamma_+-(mu))                      (Gamma^0 negligible)

With the Bose-Einstein occupation and the relaxation rate (Gamma_abs + Gamma_em)/2 (nv_relaxometry.py) the
thermal factor is (1/2) coth((hbar omega - mu) / 2 k_B T), so Eq. (2) returns
  mu_extracted = hbar omega [1 - coth(hbar omega / 2kT) / coth((hbar omega - mu) / 2kT)],
equal to mu up to O((hbar omega / k_B T)^2) in the Rayleigh-Jeans regime.
"""
import numpy as np

HBAR = 1.054571817e-34
K_B = 1.380649e-23


def mu_extracted(gamma0, gamma_mu, E):
    """Eq. (2): mu = E (1 - Gamma(0)/Gamma(mu)), E = hbar omega (any energy unit)."""
    return E * (1 - gamma0 / gamma_mu)


def mu_extracted_bose(mu, E, kT):
    """Eq. (2) applied to Bose-Einstein rates (same energy unit for mu, E, kT)."""
    return E * (1 - np.tanh((E - mu) / (2 * kT)) / np.tanh(E / (2 * kT)))
