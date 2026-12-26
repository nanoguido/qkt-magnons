"""
Occupations of the quasiparticles, by statistics.

Bose (magnons, phonons, any boson): the vacuum-subtracted Bose function of a SIGNED energy, w(L) = sign(L) n(|L|),
as needed with the para-unitary (Colpa) eigenvalues of a BdG problem, and its analytic temperature derivatives.
Fermi: the Fermi-Dirac function of energies measured from the chemical potential.
"""
import numpy as np
from scipy.special import spence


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


def fermi_dT(L, T):
    """Analytic first and second temperature derivatives of the Fermi function at fixed L (measured from mu):
    d_T f = (L/T^2) f(1-f),  d_T^2 f = f(1-f) [ -2L/T^3 + (L/T^2)^2 (1-2f) ]."""
    f = fermi(L, T); ff = f * (1 - f)
    return (L / T ** 2) * ff, ff * (-2 * L / T ** 3 + (L / T ** 2) ** 2 * (1 - 2 * f))


def _li2_minus_exp(x):
    """Li2(-e^{-x}) for any real x (scipy: Li2(z) = spence(1 - z)); inversion formula for x < 0, where e^{-x}
    overflows:  Li2(-e^{-x}) = -pi^2/6 - x^2/2 - Li2(-e^{x})."""
    x = np.asarray(x, float)
    out = np.empty_like(x)
    pos = x >= 0
    out[pos] = spence(1 + np.exp(-x[pos]))
    xn = x[~pos]
    out[~pos] = -np.pi ** 2 / 6 - 0.5 * xn ** 2 - spence(1 + np.exp(xn))
    return out


def band_integrals(stats, L, T, order=0):
    """Ingredients of the closed-form magnetizations (responses.magnetization), for Bose (sigma = +1) or Fermi
    (sigma = -1) occupations f:
        s, rho = f(E), I0 = int_E^inf f, I1 = int_E^inf eps f     (E = |L| with s = sign L for Bose (Colpa);
                                                                    E = L, s = 1 for Fermi)
    and their first (order=1) or second (order=2) temperature derivatives at fixed E (x = E/T, nn = f(1 + sigma f)):
        d rho = nn x / T,                     d I0 = I0/T + x f,          d I1 = 2 I1/T + T x^2 f
        d2 rho = nn (x/T^2)[(1 + 2 sigma f) x - 2],   d2 I0 = nn x^2 / T,   d2 I1 = 2 I1/T^2 + x^2 f + x^3 nn."""
    if stats.name == "bose":
        sig, s, E = 1.0, np.sign(L), np.abs(L)
        rho = bose(E, T); x = E / T
        I0 = T * np.log1p(rho)
        I1 = T ** 2 * (x * np.log1p(rho) + spence(1 - rho / (1 + rho)))
    else:
        sig, s, E = -1.0, np.ones_like(L), L
        rho = fermi(E, T); x = E / T
        lg = np.logaddexp(0.0, -x)                                 # ln(1 + e^{-x}), stable for both signs
        I0 = T * lg
        I1 = T ** 2 * (x * lg - _li2_minus_exp(x))
    nn = rho * (1 + sig * rho)
    if order == 0:
        return s, rho, I0, I1
    if order == 1:
        return s, nn * x / T, I0 / T + x * rho, 2 * I1 / T + T * x ** 2 * rho
    return (s, nn * (x / T ** 2) * ((1 + 2 * sig * rho) * x - 2), nn * x ** 2 / T,
            2 * I1 / T ** 2 + x ** 2 * rho + x ** 3 * nn)


class Bose:
    """Bose statistics.  occ: vacuum-subtracted occupation of a signed (Colpa) energy, sign(L) n(|L|);
    n: the Bose function itself at any energy (for a negative energy it includes the vacuum term, -1 - n(|L|))."""
    name = "bose"

    @staticmethod
    def occ(L, T):
        return w_occ(L, T)

    @staticmethod
    def occ_dT(L, T):
        return w_occ_dT(L, T)

    @staticmethod
    def n(L, T):
        return bose(L, T)

    @staticmethod
    def dn_dE(L, T):
        """d n / d E = -n (1 + n) / T (exact)."""
        n = bose(L, T)
        return -n * (1 + n) / T

    @staticmethod
    def docc_dE(L, T):
        """d occ / d L: the same for both signs, -n(1+n)/T at E = |L|."""
        n = bose(np.abs(L), T)
        return -n * (1 + n) / T


class Fermi:
    """Fermi-Dirac statistics; the chemical potential is already subtracted in H (energies measured from mu)."""
    name = "fermi"

    @staticmethod
    def occ(L, T):
        return fermi(L, T)

    @staticmethod
    def occ_dT(L, T):
        return fermi_dT(L, T)

    n = occ

    @staticmethod
    def dn_dE(L, T):
        f = fermi(L, T)
        return -f * (1 - f) / T

    docc_dE = dn_dE


def statistics_of(species):
    """The statistics object of a model's species."""
    return Fermi() if species.statistics == "fermi" else Bose()
