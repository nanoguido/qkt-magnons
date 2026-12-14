"""
Linear spin-wave theory (Holstein-Primakoff) for collinear magnets with spins along +z or -z.

Spin Hamiltonian (each bond counted once, energies in any unit):

    H = sum_<ij> J_ij S_i . S_j  +  sum_<ij> D_ij z . (S_i x S_j)  +  sum_i K_i (S_i^z)^2  -  sum_i B_i S_i^z

J > 0 is antiferromagnetic, K < 0 is easy axis, B is a field along +z in energy units (g mu_B B).
All these terms conserve the total S^z, so the quadratic magnon Hamiltonian can be written in the
reduced Nambu basis (no doubling):

    psi_s = a_s       for a site with spin up   (s_i = +1),
    psi_s = b^dag_s   for a site with spin down (s_i = -1),
    H = sum_k psi_k^dag H(k) psi_k + const,     metric eta = diag(s_i).

A magnon on site i carries spin -s_i, so the spin operator is Sz = diag(-s_i).
H(k) is returned in the periodic gauge, H(k) = sum_R t(R) e^{i k.R}, with the basis positions
supplied separately (the kinetic engine adds them through its covariant derivative).
"""
from dataclasses import dataclass
import numpy as np

from .lattice import Lattice


@dataclass(frozen=True)
class Op:
    """Single magnon operator c (dag = False) or c^dag (dag = True) on site `site` of cell R."""
    site: int
    R: tuple
    dag: bool


class QuadraticForm:
    """Accumulates bilinears c c in the reduced basis psi and returns the Bloch matrix H(k)."""

    def __init__(self, spins):
        self.s = np.asarray(spins, int)
        self.n = len(self.s)
        self.t = {}                                         # R -> (n, n) complex

    def _psi_dag(self, op):
        # psi = c on spin-up sites, psi = c^dag on spin-down sites
        return op.dag ^ (self.s[op.site] < 0)

    def _add(self, x, y, coef):
        """Add coef * psi^dag_x psi_y with x = (site, R), y = (site, R)."""
        (sx, Rx), (sy, Ry) = x, y
        R = (Ry[0] - Rx[0], Ry[1] - Rx[1])
        if R not in self.t:
            self.t[R] = np.zeros((self.n, self.n), complex)
        self.t[R][sx, sy] += coef

    def add(self, coef, o1, o2):
        """Add coef * o1 o2 (magnon operators)."""
        if coef == 0:
            return
        d1, d2 = self._psi_dag(o1), self._psi_dag(o2)
        x, y = (o1.site, o1.R), (o2.site, o2.R)
        if d1 and not d2:                                   # psi^dag_x psi_y
            self._add(x, y, coef)
        elif d2 and not d1:                                 # psi_x psi^dag_y = psi^dag_y psi_x + const
            self._add(y, x, coef)
        else:
            raise ValueError("term does not conserve S^z: not allowed for a collinear z magnet")

    def bloch(self):
        Rs = list(self.t)
        mats = np.array([self.t[R] for R in Rs])            # (nR, n, n)
        nvec = np.array(Rs, float)                          # (nR, 2) integer coordinates
        return nvec, mats


def _spin_ops(i, R, s, S):
    """Linear Holstein-Primakoff parts:  S^+ = sqrt(2S) c (up) or sqrt(2S) c^dag (down)."""
    up = s > 0
    amp = np.sqrt(2 * S)
    Sp = (amp, Op(i, R, dag=not up))
    Sm = (amp, Op(i, R, dag=up))
    return Sp, Sm


@dataclass
class Interaction:
    kind: str                       # 'heisenberg', 'dmi'
    value: float
    bonds: list                     # ordered bonds (i, j, n1, n2, nu) ; nu = DMI orientation sign (1 for J)


def kane_mele_nu(lat, i, j, n1, n2, tol=1e-6):
    """DMI orientation nu_ij = sign[(d1 x d2)_z] through the unique common nearest neighbor k,
    d1 = r_k - r_i, d2 = r_j - r_k  (Kane-Mele / Haldane convention)."""
    ri = lat.sites[i]
    rj = lat.sites[j] + lat.R(n1, n2)

    def common(dist):
        """Sites k with |r_k - r_i| = |r_j - r_k| = dist."""
        out = []
        for (a, b, m1, m2, d, r) in lat.all_bonds():
            if a == i and abs(r - dist) < tol and abs(np.linalg.norm(rj - ri - d) - dist) < tol:
                out.append(ri + d)
        return out

    cands = common(lat.shell_distances(1, tol)[0])
    if len(cands) != 1:
        # no unique common nearest neighbour: the bond's own equilateral triangle (kagome rule; needed for the
        # down triangles of a breathing kagome lattice, which are not nearest neighbours)
        eq = common(np.linalg.norm(rj - ri))
        if len(eq) == 1:
            cands = eq
    if len(cands) != 1:
        raise ValueError(f"bond ({i},{j},{n1},{n2}): {len(cands)} common nearest neighbours, so the Kane-Mele "
                         "orientation is not defined; give the bonds with explicit DMI signs [i, j, n1, n2, nu]. "
                         "(For a site with inversion symmetry, e.g. the square lattice, an out-of-plane DMI is "
                         "symmetry-forbidden: a nonzero value needs a polar or staggered structure.)")
    d1, d2 = cands[0] - ri, rj - cands[0]
    return float(np.sign(d1[0] * d2[1] - d1[1] * d2[0]))


def build_model(lat: Lattice, spins, S, interactions, K=None, B=None, quantum_anisotropy=True, name="model"):
    """
    Collinear LSWT model for the kinetic engine.

    interactions : list of Interaction (ordered bonds, each physical bond from both ends: weight 1/2)
    K, B         : per-site single-ion anisotropy and field (arrays of length n), or None
    quantum_anisotropy : K (S^z)^2 -> -K (2S - 1) n  (True, exact for the quadratic order)
                         or -2 K S n (False, classical large-S form)
    Returns the model dict used by qktmag.engine.QKTGrid.
    """
    s = np.asarray(spins, int)
    if lat.n != len(s):
        raise ValueError("one spin direction per basis site is needed")
    if not np.all(np.isin(s, (-1, 1))):
        raise ValueError("spins must be +1 or -1")
    q = QuadraticForm(s)
    o = (0, 0)
    for it in interactions:
        for (i, j, n1, n2, nu) in it.bonds:
            Rj = (n1, n2)
            w = 0.5 * it.value                               # ordered bond: each physical bond twice
            Spi, Smi = _spin_ops(i, o, s[i], S)
            Spj, Smj = _spin_ops(j, Rj, s[j], S)
            if it.kind == "heisenberg":
                # S^z S^z, quadratic part: -s_i s_j S (n_i + n_j)
                zz = -s[i] * s[j] * S * w
                q.add(zz, Op(i, o, True), Op(i, o, False))
                q.add(zz, Op(j, Rj, True), Op(j, Rj, False))
                # (1/2)(S+_i S-_j + S-_i S+_j)
                q.add(0.5 * w * Spi[0] * Smj[0], Spi[1], Smj[1])
                q.add(0.5 * w * Smi[0] * Spj[0], Smi[1], Spj[1])
            elif it.kind == "dmi":
                # z.(S_i x S_j) = (i/2)(S+_i S-_j - S-_i S+_j)
                c = 0.5j * w * nu
                q.add(c * Spi[0] * Smj[0], Spi[1], Smj[1])
                q.add(-c * Smi[0] * Spj[0], Smi[1], Spj[1])
            else:
                raise ValueError(f"unknown interaction kind {it.kind!r}")
    if K is not None:
        for i, Ki in enumerate(np.broadcast_to(np.asarray(K, float), (lat.n,))):
            coef = -Ki * (2 * S - 1) if quantum_anisotropy else -2 * Ki * S
            q.add(coef, Op(i, o, True), Op(i, o, False))
    if B is not None:
        for i, Bi in enumerate(np.broadcast_to(np.asarray(B, float), (lat.n,))):
            q.add(Bi * s[i], Op(i, o, True), Op(i, o, False))   # -B S^z = -B s (S - n) -> + B s n

    nvec, mats = q.bloch()
    Rcart = nvec[:, :1] * lat.a1 + nvec[:, 1:] * lat.a2     # (nR, 2)

    def H(k):
        ph = np.exp(1j * np.einsum("...i,ri->...r", k, Rcart))
        return np.einsum("...r,rab->...ab", ph, mats)

    eta = np.diag(s.astype(float))
    return dict(H=H, metric=eta, pos=lat.sites.copy(), Sz=-eta, nambu=1.0, lattice=lat, name=name,
                hoppings={tuple(int(x) for x in R): M for R, M in zip(nvec, mats)})
