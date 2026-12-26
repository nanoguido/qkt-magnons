"""
Occupations of the quasiparticles, by statistics.

Bose (magnons, phonons, any boson): the vacuum-subtracted Bose function of a SIGNED energy, w(L) = sign(L) n(|L|),
as needed with the para-unitary (Colpa) eigenvalues of a BdG problem, and its analytic temperature derivatives.
Fermi: the Fermi-Dirac function of energies measured from the chemical potential.
"""
import numpy as np


def bose(x, T):
    with np.errstate(over="ignore"):                      # E/T beyond the float range: occupation 0
        return 1.0 / np.expm1(x / T)


def fermi(L, T):
    """Fermi-Dirac occupation of energies L measured from the chemical potential."""
    return 0.5 * (1.0 - np.tanh(0.5 * L / T))


def w_occ(L, T):
    """Vacuum-subtracted Bose occupation of a signed energy."""
    out = np.zeros_like(L)
    pos = L > 0
    out[pos] = bose(L[pos], T)
    out[~pos] = -bose(-L[~pos], T)
    return out


def w_occ_dT(L, T):
    """Analytic first and second temperature derivatives of w_occ (exact; no finite differences).
    n = 1/(e^{E/T} - 1), E = |L|:  d_T n = (E/T^2) n (1+n),
    d_T^2 n = n (1+n) [ -2E/T^3 + (E/T^2)^2 (1+2n) ];  w = sign(L) n(|L|)."""
    E = np.abs(L); s = np.sign(L)
    n = bose(E, T); nn = n * (1 + n)
    d1 = (E / T ** 2) * nn
    d2 = nn * (-2 * E / T ** 3 + (E / T ** 2) ** 2 * (1 + 2 * n))
    return s * d1, s * d2
