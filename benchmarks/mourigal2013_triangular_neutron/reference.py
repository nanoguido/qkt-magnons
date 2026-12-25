"""
Harmonic (LSWT) dynamical structure factor of the triangular-lattice Heisenberg AFM, 120-degree order,
Mourigal et al., PRB 88, 094407 (2013), lattice constant 1, Q = (4 pi/3, 0):

  Eq. (11)  eps_q = 3JS sqrt((1 - g_q)(1 + 2 g_q)),  g_q = [cos qx + 2 cos(qx/2) cos(sqrt3 qy/2)] / 3
  Eq. (14)  local frame, harmonic (Lambda = 1, A_11 = delta(w - eps)):
            S^{yy}_loc(q, w) = (S/2) (u - v)^2 delta,   S^{xx}_loc(q, w) = (S/2) (u + v)^2 delta,
            with (u + v)^2 = sqrt((1 + 2g)/(1 - g)) (in-plane transverse) and (u - v)^2 = sqrt((1 - g)/(1 + 2g))
            (out of plane): A_q = 3JS(1 + g/2), B_q = -(9/2)JS g, (u -+ v)^2 = (A_q +- B_q)/eps_q
  Eqs. (4), (5)  laboratory frame (mixed terms vanish in the harmonic one-magnon part):
            S^{out}(q, w) = S^{yy}_loc(q, w),   S^{in-plane, sum of both}(q, w) = (1/2)[S^{xx}_loc(q+Q) + S^{xx}_loc(q-Q)]
  Zero-point reduction (LSWT, S = 1/2): Delta S = 0.261 (Chubukov, Sachdev, Senthil 1994; Chernyshev and
  Zhitomirsky 2009): Delta S = (1/2)[<A_q / eps_q>_BZ - 1].
"""
import warnings

import numpy as np
from scipy import integrate

S3 = np.sqrt(3.0)
Q = np.array([4 * np.pi / 3, 0.0])


def gamma(q):
    q = np.atleast_2d(q)
    return (np.cos(q[:, 0]) + 2 * np.cos(q[:, 0] / 2) * np.cos(S3 * q[:, 1] / 2)) / 3


def eps(q, S=0.5, J=1.0):
    g = gamma(q)
    return 3 * J * S * np.sqrt((1 - g) * (1 + 2 * g))


def out_of_plane(q, S=0.5):
    g = gamma(q)
    return 0.5 * S * np.sqrt((1 - g) / (1 + 2 * g))


def in_plane_local(q, S=0.5):
    g = gamma(q)
    return 0.5 * S * np.sqrt((1 + 2 * g) / (1 - g))


def delta_S():
    """(1/2)[<A/eps> - 1] over the triangular-lattice Brillouin zone (rhombus b1, b2 of the unit-spacing lattice)."""
    b1 = 2 * np.pi * np.array([1.0, -1 / S3]); b2 = 2 * np.pi * np.array([0.0, 2 / S3])

    def f(u, v):
        q = (u * b1 + v * b2)[None]
        g = gamma(q)[0]
        return (1 + g / 2) / np.sqrt(max((1 - g) * (1 + 2 * g), 1e-300))
    # integrable singularities at Gamma (corners) and at K = (1/3, 2/3), (2/3, 1/3): split the unit square there
    cuts = [0.0, 1 / 3, 2 / 3, 1.0]
    val = 0.0
    warnings.filterwarnings("ignore", category=integrate.IntegrationWarning)
    for i in range(3):
        for j in range(3):
            val += integrate.nquad(f, [[cuts[i], cuts[i + 1]], [cuts[j], cuts[j + 1]]],
                                   opts=dict(limit=200, epsabs=1e-11, epsrel=1e-10))[0]
    return 0.5 * (val - 1)


PAPER = dict(delta_S=0.261)
