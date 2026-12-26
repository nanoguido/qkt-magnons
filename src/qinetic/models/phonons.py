"""
Harmonic phonons as a quadratic boson model.

    H = sum_i p_i^2 / (2 m_i) + (1/2) sum_{i a, j b, R} u_{i a} Phi_{i a, j b}(R) u_{j b}(R)        (hbar = 1)

Mass-weighted coordinates q = sqrt(m) u, pi = p / sqrt(m) give H = pi^2/2 + q D q / 2 with the dynamical matrix
D(R) = Phi(R) / sqrt(m_i m_j).  With a reference frequency w0 and a = (sqrt(w0) q + i pi / sqrt(w0)) / sqrt(2),

    H = sum a^dag M a + (1/2) (a^dag P a^dag + h.c.),     M = (w0 + D / w0) / 2,    P = (D / w0 - w0) / 2,

a bosonic BdG problem whose para-unitary eigenvalues are the phonon frequencies w(k) for any w0 (a canonical
transformation): the same engine as magnons.  Acoustic modes vanish at k = 0 (the k grids are then shifted).

Force constants:
  springs on a neighbour shell or explicit bonds, V = (1/2) sum_bonds [k_L (e.du)^2 + k_T (e_perp.du)^2 + k_Z (z.du)^2],
  du = u_i - u_j, e the bond direction, e_perp = z x e;  or explicit 3x3 blocks Phi_ij(R) (crystal frame).
  The on-site blocks follow from the acoustic sum rule Phi_ii = - sum_{j,R} Phi_ij(R) (translational invariance).
Displacement directions: 'xyz' (default), 'xy' (in plane) or 'z' (flexural only).
"""
import numpy as np

from .lattice import Lattice
from .model import QuadraticModel, Species
from .spins.noncollinear import _bloch

_IDX = {"x": 0, "y": 1, "z": 2}


def spring_block(d, kL=0.0, kT=0.0, kZ=0.0):
    """Off-diagonal force-constant block -[k_L e e^T + k_T e_perp e_perp^T + k_Z z z^T] of a bond with vector d."""
    e = np.array([d[0], d[1], 0.0]) / np.linalg.norm(d)
    ep = np.cross([0.0, 0.0, 1.0], e)
    z = np.array([0.0, 0.0, 1.0])
    return -(kL * np.outer(e, e) + kT * np.outer(ep, ep) + kZ * np.outer(z, z))


def build_phonons(lat: Lattice, masses, blocks, directions="xyz", w0=1.0, name="phonons"):
    """
    masses : one mass per site
    blocks : iterable of (i, j, n1, n2, Phi) with Phi the 3x3 off-diagonal block of the ordered bond i -> j(R); every
             physical bond from both ends (the reversed one with Phi^T), as interaction bonds are listed
    directions : displacement components kept ('xyz', 'xy' or 'z')
    w0     : reference frequency of the (a, a^dag) basis (does not change the frequencies)
    """
    n = lat.n
    m = np.broadcast_to(np.asarray(masses, float), (n,))
    if np.any(m <= 0):
        raise ValueError("masses must be positive")
    comp = [_IDX[c] for c in directions]
    nd = len(comp); dim = n * nd
    blocks = list(blocks)
    Phi = {}

    def add(R, i, j, X):
        if R not in Phi:
            Phi[R] = np.zeros((n, n, 3, 3))
        Phi[R][i, j] += X
    for i, j, n1, n2, X in blocks:
        X = np.asarray(X, float)
        add((int(n1), int(n2)), int(i), int(j), X)
        add((0, 0), int(i), int(i), -X)                       # acoustic sum rule
    sq = np.sqrt(np.outer(m, m))
    M, P = {}, {}
    for R, F in Phi.items():
        D = np.zeros((dim, dim))
        for i in range(n):
            for j in range(n):
                D[i * nd:(i + 1) * nd, j * nd:(j + 1) * nd] = F[i, j][np.ix_(comp, comp)] / sq[i, j]
        M[R] = (D / w0).astype(complex) / 2
        P[R] = (D / w0).astype(complex) / 2
    I = np.eye(dim) * w0 / 2
    M[(0, 0)] = M.get((0, 0), np.zeros((dim, dim), complex)) + I
    P[(0, 0)] = P.get((0, 0), np.zeros((dim, dim), complex)) - I
    Rs, mats, _ = _bloch(M, P, dim, lat)
    pos = np.repeat(lat.sites, nd, axis=0)
    metric = np.diag(np.r_[np.ones(dim), -np.ones(dim)])
    species = Species("bose", metric, {}, nambu=0.5)
    model = QuadraticModel(lattice=lat, hoppings=dict(zip(Rs, mats)), positions=np.vstack([pos, pos]),
                           species=species, name=name, bdg=True)
    model.extra.update(masses=m.copy(), displacements=directions, w0=w0,
                       force_blocks=[(int(i), int(j), int(a), int(b), np.asarray(X, float)) for i, j, a, b, X in blocks])
    return model
