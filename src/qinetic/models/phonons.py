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

Raman (spin-phonon) interaction, the time-reversal breaking term behind the phonon Hall effect (Strohm, Rikken and
Wyder, PRL 95, 155901 (2005); Sheng, Sheng and Ting, PRL 96, 155901 (2006); Zhang, Ren, Wang and Li, PRL 105, 225901
(2010)), in the gauge form that keeps H positive:
    H = (1/2) (pi - A q)^T (pi - A q) + (1/2) q^T D q,     A = h_i J on the in-plane components of site i,
    J = [[0, 1], [-1, 0]],   i.e.  H = pi^2/2 + q (D + h^2) q / 2 + sum_i h_i L^z_i,   L^z = q_x pi_y - q_y pi_x.
In the (a, a^dag) basis h L^z = a^dag (-i h J) a (no pairing).  For an isotropic site (D = w^2 on x, y) the
frequencies are sqrt(w^2 + h^2) +- h, carrying angular momentum +-1.

Phonon angular momentum (Zhang and Niu, PRL 112, 085503 (2014)): L^z = sum_i a_i^dag sigma_y a_i on the in-plane
components, stored as model.extra['angular_momentum'] (BdG matrix diag(C, C^T)); analysis.phonon_angular_momentum.
"""
import numpy as np

from .lattice import Lattice
from .model import QuadraticModel, Species
from .bdg import assemble

_IDX = {"x": 0, "y": 1, "z": 2}


def spring_block(d, kL=0.0, kT=0.0, kZ=0.0):
    """Off-diagonal force-constant block -[k_L e e^T + k_T e_perp e_perp^T + k_Z z z^T] of a bond with vector d."""
    e = np.array([d[0], d[1], 0.0]) / np.linalg.norm(d)
    ep = np.cross([0.0, 0.0, 1.0], e)
    z = np.array([0.0, 0.0, 1.0])
    return -(kL * np.outer(e, e) + kT * np.outer(ep, ep) + kZ * np.outer(z, z))


def build_phonons(lat: Lattice, masses, blocks, directions="xyz", w0=1.0, name="phonons", raman=None):
    """
    masses : one mass per site
    blocks : iterable of (i, j, n1, n2, Phi) with Phi the 3x3 off-diagonal block of the ordered bond i -> j(R); every
             physical bond from both ends (the reversed one with Phi^T), as interaction bonds are listed
    directions : displacement components kept ('xyz', 'xy' or 'z')
    w0     : reference frequency of the (a, a^dag) basis (does not change the frequencies)
    raman  : Raman (spin-phonon) coupling h per site (or one value), frequency units; needs x and y displacements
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
    # in-plane angular momentum per site, L^z = a^dag sigma_y a on (x, y)
    Lz = np.zeros((dim, dim), complex)
    inplane = "x" in directions and "y" in directions
    if inplane:
        ix, iy = directions.index("x"), directions.index("y")
        for i in range(n):
            a, b = i * nd + ix, i * nd + iy
            Lz[a, b], Lz[b, a] = -1j, 1j
    if raman is not None and np.any(np.asarray(raman, float) != 0):
        if not inplane:
            raise ValueError("the Raman term needs the in-plane displacements (directions 'xy' or 'xyz')")
        h = np.broadcast_to(np.asarray(raman, float), (n,))
        H2 = np.zeros((dim, dim)); Hl = np.zeros((dim, dim), complex)
        for i in range(n):
            for c in (ix, iy):
                H2[i * nd + c, i * nd + c] = h[i] ** 2
            Hl[i * nd:(i + 1) * nd, i * nd:(i + 1) * nd] = h[i] * Lz[i * nd:(i + 1) * nd, i * nd:(i + 1) * nd]
        M[(0, 0)] = M[(0, 0)] + H2 / w0 / 2 + Hl        # q h^2 q / 2 and h L^z
        P[(0, 0)] = P[(0, 0)] + H2 / w0 / 2
    Rs, mats, _ = assemble(M, P, dim, lat)
    pos = np.repeat(lat.sites, nd, axis=0)
    metric = np.diag(np.r_[np.ones(dim), -np.ones(dim)])
    species = Species("bose", metric, {}, nambu=0.5)
    model = QuadraticModel(lattice=lat, hoppings=dict(zip(Rs, mats)), positions=np.vstack([pos, pos]),
                           species=species, name=name, bdg=True)
    if inplane:
        model.extra["angular_momentum"] = np.block([[Lz, np.zeros_like(Lz)], [np.zeros_like(Lz), Lz.T]])
    model.extra.update(masses=m.copy(), displacements=directions, w0=w0, raman=raman,
                       force_blocks=[(int(i), int(j), int(a), int(b), np.asarray(X, float)) for i, j, a, b, X in blocks])
    return model
