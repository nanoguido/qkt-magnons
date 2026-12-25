"""
Closed LSWT results for the square-lattice Heisenberg antiferromagnet (J = a = 1, spin S):

  dispersion      eps(q) = 4 J S sqrt(1 - g^2),  g = (cos qx + cos qy)/2               (Anderson 1952)
  one magnon      S^xx(q, w) = S^yy(q, w) = (S/2) sqrt((1 - g)/(1 + g)) delta(w - eps(q)),  S^zz = 0
                  (transverse to the moment; per spin, extended zone)                  (e.g. Harris et al. 1971)
  first moment    int w S^xx(q, w) dw = 2 J S^2 (1 - g)          (Hohenberg-Brinkman with classical correlations)
  zero point      Delta S = (1/2) [ <1/sqrt(1 - g^2)>_BZ - 1 ] = 0.1966                 (Anderson 1952)
"""
import numpy as np
from scipy import integrate


def gamma(qx, qy):
    return 0.5 * (np.cos(qx) + np.cos(qy))


def eps(qx, qy, S=0.5, J=1.0):
    return 4 * J * S * np.sqrt(1 - gamma(qx, qy) ** 2)


def weight_xx(qx, qy, S=0.5):
    g = gamma(qx, qy)
    return 0.5 * S * np.sqrt((1 - g) / (1 + g))


def first_moment_xx(qx, qy, S=0.5, J=1.0):
    return 2 * J * S ** 2 * (1 - gamma(qx, qy))


def delta_S():
    """(1/2)[<(1 - g^2)^{-1/2}> - 1] by adaptive quadrature on the quarter zone (integrable singularity at Gamma, M)."""
    f = lambda y, x: 1.0 / np.sqrt(1 - gamma(x, y) ** 2)
    val, _ = integrate.dblquad(f, 0, np.pi, 0, np.pi, epsabs=1e-11, epsrel=1e-11)
    return 0.5 * (val / np.pi ** 2 - 1)


PAPER = dict(delta_S=0.197)          # Anderson (1952): <S> = S - 0.197 for the square lattice
