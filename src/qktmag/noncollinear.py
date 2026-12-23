"""
Linear spin-wave theory for non-collinear (and collinear) orders: rotated local basis and bosonic BdG.

Spin Hamiltonian (package conventions, each bond counted once, J > 0 antiferromagnetic):

    H = sum_<ij> S_i^T J_ij S_j  +  sum_i K_i (S_i . u_i)^2  -  sum_i B_i . S_i ,
    J_ij = J 1 + [D_ij]_x ,     S_i^T [D]_x S_j = D . (S_i x S_j).

(The note this follows writes H = -sum J s.s, i.e. calJ -> -calJ with respect to it.)

Local basis.  At every site alpha an orthonormal triad {e^1, e^2, e^3} with <S_alpha> = S e^3_alpha and
e^a x e^b = eps_abc e^c.  With e^{+-} = e^1 +- i e^2 and the spherical components

    n^1 = e^- / sqrt2,  n^2 = e^+ / sqrt2,  n^3 = e^3 ;     S~^1 = S^+ / sqrt2,  S~^2 = S^- / sqrt2,  S~^3 = S^3,

the spin is S_alpha = n^a_alpha S~^a_alpha, and a bond becomes

    S_alpha^T J S_beta = calJ^{ab}_{alpha beta} S~^a_alpha S~^b_beta,     calJ^{ab}_{alpha beta} = n^a_alpha . J . n^b_beta .

Holstein-Primakoff to quadratic order, S~^1 ~ sqrt(S) a, S~^2 ~ sqrt(S) a^dag, S~^3 = S - a^dag a:

    S~^1 S~^1 -> S a a,   S~^1 S~^2 -> S a a^dag,   S~^2 S~^1 -> S a^dag a,   S~^2 S~^2 -> S a^dag a^dag,
    S~^3 S~^3 -> -S (n_alpha + n_beta)     (+ constants; the S^{3/2} linear terms cancel at a classical
                                             stationary point, checked by `stationarity`).

Single-ion term (same site, operator ordering matters), c_a = u . n^a:

    (S . u)^2 -> q_off (c_1^2 a a + c_2^2 a^dag a^dag) + q_d (|c_1|^2 - c_3^2) n,
    quantum_anisotropy = True :  q_off = sqrt(S (S - 1/2)),  q_d = 2S - 1   (exact to quadratic order; 0 for S = 1/2)
    quantum_anisotropy = False:  q_off = S,                  q_d = 2S       (large-S form)

which reduces to the collinear K (S^z)^2 -> -K (2S - 1) n (or -2 K S n) of lswt.py.  Zeeman: -B . S -> (B . e^3) n.

BdG.  With Psi_k = (a_k, a^dag_{-k}) (periodic gauge, a_{i R} = N^{-1/2} sum_k e^{i k.R} a_{i k}):

    H2 = (1/2) sum_k Psi_k^dag H(k) Psi_k,    H(k) = [[M(k), P(k)], [P(k)^dag, M(-k)^T]],    metric eta = diag(1, -1),

so the engine runs with nambu = 1/2.  The local frames are chosen so that a site along +z has e = (x, y, z) and a site
along -z has e = (x, -y, -z): for a collinear order the BdG model is then the reduced model of lswt.py doubled.
Spin: the quadratic part of S^z_total = -sum_i (z . e^3_i) n_i  (not conserved for a non-collinear order; the spin
current is that of this component, see `spin_axis`).
"""
import numpy as np

from .lattice import Lattice
from .types.model import QuadraticModel, Species


# ------------------------------------------------------------------ single-ion terms
def anisotropy_terms(K, axes, n):
    """Normalize the single-ion anisotropy to a list of terms [(K_i (n,), u_i (n, 3)), ...] for
    sum_terms sum_i K_i (S_i . u_i)^2.
        one term   : K scalar or (n,), axes (3,) or (n, 3)                (the original interface)
        m terms    : K 2-D, (m, 1) or (m, n), axes (m, 3) or (m, n, 3)     (e.g. an easy axis z and a weaker axis x)
    K = None gives no term."""
    if K is None:
        return []
    Ka = np.asarray(K, float)
    ax = np.asarray([0.0, 0.0, 1.0] if axes is None else axes, float)
    if Ka.ndim <= 1:
        if ax.ndim > 2:
            raise ValueError("anisotropy: several axes need a 2-D K (one row per axis)")
        terms = [(np.broadcast_to(Ka, (n,)), np.broadcast_to(ax, (n, 3)))]
    else:
        m = Ka.shape[0]
        if ax.ndim == 2:
            ax = ax[:, None, :]
        if ax.shape[0] != m:
            raise ValueError("anisotropy: one axis per row of K")
        terms = [(np.broadcast_to(Ka[t], (n,)), np.broadcast_to(ax[t], (n, 3))) for t in range(m)]
    return [(np.array(Kt, float), np.array(ut, float) / np.linalg.norm(ut, axis=1)[:, None]) for Kt, ut in terms]


# ------------------------------------------------------------------ local frames
def local_frame(n, tol=1e-12):
    """Triad (e1, e2, e3) with e3 = n: the rotation taking z to n about z x n (identity for n = z, and the
    pi rotation about x for n = -z, so that e = (x, -y, -z) there)."""
    n = np.asarray(n, float); n = n / np.linalg.norm(n)
    z = np.array([0.0, 0.0, 1.0])
    c = n @ z
    if c > -1 + tol:
        v = np.cross(z, n)
        Vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        R = np.eye(3) + Vx + Vx @ Vx / (1 + c)               # Rodrigues, z -> n
    else:
        R = np.diag([1.0, -1.0, -1.0])
    return R[:, 0], R[:, 1], R[:, 2]


def spherical(n):
    """n^1 = e^-/sqrt2, n^2 = e^+/sqrt2, n^3 = e^3 for the local triad of direction n.  Returns (3, 3) complex,
    row a = n^a."""
    e1, e2, e3 = local_frame(n)
    return np.array([(e1 - 1j * e2) / np.sqrt(2), (e1 + 1j * e2) / np.sqrt(2), e3.astype(complex)])


def directions_from_angles(angles):
    """[[theta, phi], ...] in degrees (polar angle from z, azimuth from x) -> unit vectors."""
    out = []
    for th, ph in angles:
        t, p = np.radians(th), np.radians(ph)
        out.append([np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)])
    return np.array(out)


def dmi_matrix(D):
    """[D]_x with S_i^T [D]_x S_j = D . (S_i x S_j):  M_bc = eps_abc D_a."""
    Dx, Dy, Dz = D
    return np.array([[0.0, Dz, -Dy], [-Dz, 0.0, Dx], [Dy, -Dx, 0.0]])


# ------------------------------------------------------------------ bonds
class Bond:
    """Ordered bond i (cell 0) -> j (cell R) with exchange tensor Jt (3x3); every physical bond is listed from both
    ends (weight 1/2 each), the reversed one carrying Jt^T."""
    __slots__ = ("i", "j", "R", "Jt")

    def __init__(self, i, j, R, Jt):
        self.i, self.j, self.R, self.Jt = int(i), int(j), (int(R[0]), int(R[1])), np.asarray(Jt, float)


def classical_field(lat, dirs, bonds, S, K=None, axes=None, B=None):
    """Gradient of the classical energy, g_i = dE/dn_i (E with S_i = S n_i):
        g_i = S^2 sum_{(i,j)} J_ij n_j + 2 K_i S^2 (u_i . n_i) u_i - S B_i."""
    g = np.zeros((lat.n, 3))
    for b in bonds:
        g[b.i] += S ** 2 * (b.Jt @ dirs[b.j])
    for Kt, ut in anisotropy_terms(K, axes, lat.n):
        g += 2 * S ** 2 * (Kt * np.sum(ut * dirs, 1))[:, None] * ut
    if B is not None:
        g -= S * B
    return g


def stationarity(lat, dirs, bonds, S, K=None, axes=None, B=None):
    """Largest torque |g_i - (g_i . n_i) n_i| / max|g| : zero at a classical stationary point (the linear
    Holstein-Primakoff terms vanish)."""
    g = classical_field(lat, dirs, bonds, S, K, axes, B)
    t = g - np.sum(g * dirs, 1)[:, None] * dirs
    scale = max(np.max(np.linalg.norm(g, axis=1)), 1e-300)
    return float(np.max(np.linalg.norm(t, axis=1)) / scale)


# ------------------------------------------------------------------ BdG assembly
def _acc(D, n, R, i, j, v):
    if R not in D:
        D[R] = np.zeros((n, n), complex)
    D[R][i, j] += v


def _add_bonds(M, P, n, nv, S, bonds, tensor):
    """Quadratic bond terms of sum_<ij> S_i^T X_ij S_j for the tensors X_ij = tensor(bond) (linear in X):
    normal blocks M(R) and pairing P(R) with H2 = sum_k [a^dag M a + (1/2)(a^dag P a^dag + h.c.)]."""
    o = (0, 0)
    for b in bonds:
        X = tensor(b)
        w = 0.5                                             # ordered bond: each physical bond twice
        cJ = np.array([[nv[b.i][a] @ X @ nv[b.j][c] for c in range(3)] for a in range(3)])   # calJ^{ab}
        mR = (-b.R[0], -b.R[1])
        _acc(M, n, b.R, b.i, b.j, w * S * cJ[1, 0])        # S~^2_i S~^1_j -> S a^dag_i a_j
        _acc(M, n, mR, b.j, b.i, w * S * cJ[0, 1])         # S~^1_i S~^2_j -> S a^dag_j a_i
        _acc(M, n, o, b.i, b.i, -w * S * cJ[2, 2])         # S~^3 S~^3 -> -S (n_i + n_j)
        _acc(M, n, o, b.j, b.j, -w * S * cJ[2, 2])
        _acc(P, n, b.R, b.i, b.j, 2 * w * S * cJ[1, 1])    # S~^2_i S~^2_j -> S a^dag_i a^dag_j = (1/2) a^dag P a^dag


def _bloch(M, P, n, lat):
    """BdG blocks H(R) = [[M(R), P(R)], [P(-R)^dag, M(-R)^T]] (pairing symmetrized, P(k) = P(-k)^T), and H(k)."""
    Rs = set(M) | set(P) | {(-R[0], -R[1]) for R in list(M) + list(P)}
    Z = np.zeros((n, n), complex)
    Ps = {R: 0.5 * (P.get(R, Z) + P.get((-R[0], -R[1]), Z).T) for R in Rs}
    Hb = {}
    for R in Rs:
        mR = (-R[0], -R[1])
        Hb[R] = np.block([[M.get(R, Z), Ps[R]], [Ps[mR].conj().T, M.get(mR, Z).T]])
    for R in Rs:                                            # hermiticity: H(R)^dag = H(-R)
        if not np.allclose(Hb[R].conj().T, Hb[(-R[0], -R[1])], atol=1e-12):
            raise RuntimeError("BdG Hamiltonian is not Hermitian (internal error)")
    Rs = sorted(Rs)
    nvec = np.array(Rs, float)
    mats = np.array([Hb[R] for R in Rs])
    Rcart = nvec[:, :1] * lat.a1 + nvec[:, 1:] * lat.a2

    def H(k):
        ph = np.exp(1j * np.einsum("...i,ri->...r", k, Rcart))
        return np.einsum("...r,rab->...ab", ph, mats)
    return Rs, mats, H


# ------------------------------------------------------------------ light: Aharonov-Casher (Meier-Loss) vertices
GZ = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])     # generator of rotations about z


def _light_vertices(lat, n, nv, S, bonds, dirs):
    """
    Coupling to light of a magnet in the plane, through the Aharonov-Casher phase of the moving moments (Meier and
    Loss, PRL 90, 167204 (2003)): the spins of bond ij are rotated about d_ij x E, i.e. about z for an in-plane field,
    by the angle theta_ij = A . d_ij (A = lambda E x z, the vector potential used by the light engine):

        J_ij(A) = R_z(theta/2) J_ij R_z(theta/2),    dJ/dtheta = (1/2){G, J},   d2J/dtheta2 = (1/4)(G^2 J + 2 G J G + J G^2).

    Returns dict with H1[b](k) = dH/dA_b and H2[b][c](k) = d2H/dA_b dA_c (BdG matrices, same convention as H), their
    Bloch tables H1_hop[b], H2_hop[b][c] ({R: matrix}, for exact k-derivatives in the engine), and
    'linear' (2, n, 3): the transverse classical torque dg_i/dA_b, i.e. the one-magnon (electromagnon) coupling,
    which the bilinear theory does not include.  For a collinear order along z, A enters as the phases e^{+-i A.d}
    and H1, H2 are the k-derivatives of H (minimal coupling), as in the reduced basis.
    """
    T1 = lambda J: 0.5 * (GZ @ J + J @ GZ)
    T2 = lambda J: 0.25 * (GZ @ GZ @ J + 2 * GZ @ J @ GZ + J @ GZ @ GZ)
    dv = {id(b): lat.bond_vector(b.i, b.j, *b.R) for b in bonds}
    H1, H2 = [], [[None, None], [None, None]]
    H1h, H2h = [], [[None, None], [None, None]]
    for bb in (0, 1):
        M, P = {}, {}
        _add_bonds(M, P, n, nv, S, bonds, lambda b: dv[id(b)][bb] * T1(b.Jt))
        Rs, mats, f = _bloch(M, P, n, lat)
        H1.append(f); H1h.append(dict(zip(Rs, mats)))
        for cc in (0, 1):
            M, P = {}, {}
            _add_bonds(M, P, n, nv, S, bonds, lambda b: dv[id(b)][bb] * dv[id(b)][cc] * T2(b.Jt))
            Rs, mats, f = _bloch(M, P, n, lat)
            H2[bb][cc] = f; H2h[bb][cc] = dict(zip(Rs, mats))
    lin = np.zeros((2, n, 3))
    for bb in (0, 1):
        g1 = np.zeros((n, 3))
        for b in bonds:
            g1[b.i] += S ** 2 * dv[id(b)][bb] * (T1(b.Jt) @ dirs[b.j])
        lin[bb] = g1 - np.sum(g1 * dirs, 1)[:, None] * dirs
    return dict(H1=H1, H2=H2, H1_hop=H1h, H2_hop=H2h, linear=lin)


# ------------------------------------------------------------------ model
def build_model(lat: Lattice, dirs, S, bonds, K=None, axes=None, B=None, quantum_anisotropy=True, name="model",
                spin_axis=(0.0, 0.0, 1.0), tol=1e-6):
    """
    Bosonic BdG model of the order `dirs` (n x 3 unit vectors) for the kinetic engine.

    bonds : list of Bond (ordered, both ends)
    K, axes : single-ion K_i (S_i . u_i)^2 (arrays of length n and n x 3), or None; several terms with
              a 2-D K (m, 1) or (m, n) and axes (m, 3) or (m, n, 3) (see anisotropy_terms)
    B     : field vectors (n x 3, energy units), or None
    spin_axis : component of the total spin whose current is computed (default z)
    Raises ValueError if the order is not a classical stationary point.
    """
    n = lat.n
    dirs = np.asarray(dirs, float)
    dirs = dirs / np.linalg.norm(dirs, axis=1)[:, None]
    if dirs.shape != (n, 3):
        raise ValueError("one spin direction (3-vector) per basis site is needed")
    terms = anisotropy_terms(K, axes, n)
    B = None if B is None else np.broadcast_to(np.asarray(B, float), (n, 3))
    torque = stationarity(lat, dirs, bonds, S, K, axes, B)
    if torque > tol:
        raise ValueError(f"the spin directions are not a classical stationary point of the Hamiltonian (relative "
                         f"torque {torque:.3g}); the linear spin-wave expansion needs the classical ground state")

    nv = [spherical(d) for d in dirs]                       # nv[alpha][a] = n^a_alpha
    M, P = {}, {}
    _add_bonds(M, P, n, nv, S, bonds, lambda b: b.Jt)
    o = (0, 0)
    q_off, q_d = (np.sqrt(S * (S - 0.5)) if S > 0.5 else 0.0, 2 * S - 1) if quantum_anisotropy else (S, 2 * S)
    for Kt, ut in terms:
        for i in range(n):
            c = nv[i] @ ut[i]                               # c_a = u . n^a
            _acc(M, n, o, i, i, Kt[i] * q_d * (abs(c[0]) ** 2 - abs(c[2]) ** 2))
            _acc(P, n, o, i, i, 2 * Kt[i] * q_off * c[1] ** 2)
    if B is not None:
        for i in range(n):
            _acc(M, n, o, i, i, B[i] @ dirs[i])
    Rs, mats, H = _bloch(M, P, n, lat)
    light = _light_vertices(lat, n, nv, S, bonds, dirs)

    eta = np.diag(np.r_[np.ones(n), -np.ones(n)])
    sz = -(dirs @ (np.asarray(spin_axis, float) / np.linalg.norm(spin_axis)))
    Sz = np.diag(np.r_[sz, sz])
    species = Species(statistics="bose", metric=eta, charges={"spin": Sz}, nambu=0.5)
    return QuadraticModel(lattice=lat, hoppings={R: Mx for R, Mx in zip(Rs, mats)},
                          positions=np.vstack([lat.sites, lat.sites]), species=species, name=name, bdg=True,
                          directions=dirs,
                          classical=dict(bonds=bonds, S=S, K=K, axes=axes, B=B, terms=terms,
                                         quantum_anisotropy=quantum_anisotropy,
                                         spin_axis=np.asarray(spin_axis, float)),
                          light=light)


def edge_torque(model, cells):
    """Largest relative classical torque on the sites of a finite piece made of the unit cells `cells` (a set of
    (n1, n2)), with the bulk directions: bonds leaving the piece are missing.  Zero for a collinear order along z;
    nonzero where cutting the lattice leaves a non-collinear order off its classical stationary point (the linear
    spin-wave expansion is then only approximate near the edges)."""
    c = model["classical"]; d = model["directions"]; S = c["S"]
    n = len(d); worst = 0.0
    for (n1, n2) in cells:
        for i in range(n):
            g = np.zeros(3)
            for b in c["bonds"]:
                if b.i == i and (n1 + b.R[0], n2 + b.R[1]) in cells:
                    g += S ** 2 * (b.Jt @ d[b.j])
            for Kt, ut in c["terms"]:
                g += 2 * Kt[i] * S ** 2 * (ut[i] @ d[i]) * ut[i]
            if c["B"] is not None:
                g -= S * c["B"][i]
            t = g - (g @ d[i]) * d[i]
            worst = max(worst, float(np.linalg.norm(t) / max(np.linalg.norm(g), 1e-300)))
    return worst


# ------------------------------------------------------------------ classical relaxation
def relax_directions(lat, dirs, bonds, S, K=None, axes=None, B=None, tol=1e-11, maxiter=200000):
    """Relax the directions to the nearest classical stationary point by projected steepest descent on the spheres,
    n_i <- normalize(n_i - lam t_i), t_i = g_i - (g_i . n_i) n_i, inside the magnetic cell given.  Returns the
    relaxed directions and the classical energy per cell; raises RuntimeError if it does not converge."""
    n = lat.n
    d = np.asarray(dirs, float); d = d / np.linalg.norm(d, axis=1)[:, None]
    # small deterministic kick: a symmetric guess (e.g. coplanar) can be a stationary saddle the descent never leaves
    d = d + 1e-3 * np.random.default_rng(12345).standard_normal(d.shape)
    d = d / np.linalg.norm(d, axis=1)[:, None]
    B = None if B is None else np.broadcast_to(np.asarray(B, float), (n, 3))
    for it in range(maxiter):
        g = classical_field(lat, d, bonds, S, K, axes, B)
        t = g - np.sum(g * d, 1)[:, None] * d
        scale = max(np.max(np.linalg.norm(g, axis=1)), 1e-300)
        if np.max(np.linalg.norm(t, axis=1)) / scale < tol:
            break
        d = d - (0.3 / scale) * t
        d = d / np.linalg.norm(d, axis=1)[:, None]
    else:
        raise RuntimeError("classical relaxation did not converge; start from a closer guess")
    return d, classical_energy(lat, d, bonds, S, K, axes, B)


def classical_energy(lat, dirs, bonds, S, K=None, axes=None, B=None):
    """Classical energy per magnetic cell, E = S^2 sum_<ij> n_i J n_j + S^2 sum K (u.n)^2 - S sum B.n."""
    E = sum(0.5 * S ** 2 * dirs[b.i] @ b.Jt @ dirs[b.j] for b in bonds)
    for Kt, ut in anisotropy_terms(K, axes, len(dirs)):
        E += S ** 2 * float(np.sum(Kt * np.sum(ut * dirs, 1) ** 2))
    if B is not None:
        E -= S * float(np.sum(np.asarray(B) * dirs))
    return float(E)


def minimize_spins(field, energy, d0, tol=1e-11, maxiter=200000, kick=1e-3):
    """Minimize a classical spin energy over unit vectors n_i (any number of sites).
    field(d) -> g (n, 3) = dE/dn_i;  energy(d) -> E.  L-BFGS on free vectors v_i (n_i = v_i/|v_i|), then projected
    steepest descent on the spheres until the relative torque max|g_i - (g_i.n_i) n_i| / max|g| < tol.
    A small deterministic kick avoids symmetric saddles.  Returns (d, E, torque)."""
    from scipy.optimize import minimize
    d = np.asarray(d0, float); d = d / np.linalg.norm(d, axis=1)[:, None]
    if kick:
        d = d + kick * np.random.default_rng(12345).standard_normal(d.shape)
        d = d / np.linalg.norm(d, axis=1)[:, None]
    n = len(d)

    def fun(x):
        v = x.reshape(n, 3); nv = np.linalg.norm(v, axis=1)[:, None]; dd = v / nv
        g = field(dd)
        return energy(dd), ((g - np.sum(g * dd, 1)[:, None] * dd) / nv).ravel()
    res = minimize(fun, d.ravel(), jac=True, method="L-BFGS-B",
                   options=dict(maxiter=200000, gtol=1e-13, ftol=1e-16, maxcor=30))
    d = res.x.reshape(n, 3); d = d / np.linalg.norm(d, axis=1)[:, None]
    for _ in range(maxiter):
        g = field(d); t = g - np.sum(g * d, 1)[:, None] * d
        scale = max(np.max(np.linalg.norm(g, axis=1)), 1e-300)
        tq = np.max(np.linalg.norm(t, axis=1)) / scale
        if tq < tol:
            break
        d = d - (0.3 / scale) * t; d = d / np.linalg.norm(d, axis=1)[:, None]
    else:
        raise RuntimeError(f"classical minimization did not converge (relative torque {tq:.2e})")
    return d, float(energy(d)), float(tq)


def ground_state(lat, bonds, S, K=None, axes=None, B=None, seeds=(), nrandom=6, tol=1e-11):
    """Lowest classical state of the magnetic cell among several starting points: the seeds given (n x 3 arrays),
    uniform states along +-x, +-y, +-z, and nrandom random states (fixed generator).  Each start is minimized with
    minimize_spins; the state of lowest energy per cell is returned as (dirs, E).  The magnetic cell is the one given:
    orders that need a larger cell (spirals) are not found."""
    n = lat.n
    Bv = None if B is None else np.broadcast_to(np.asarray(B, float), (n, 3))
    field = lambda d: classical_field(lat, d, bonds, S, K, axes, Bv)
    energy = lambda d: classical_energy(lat, d, bonds, S, K, axes, Bv)
    starts = [np.asarray(x, float) for x in seeds]
    for e in np.vstack([np.eye(3), -np.eye(3)]):
        starts.append(np.tile(e, (n, 1)))
    rng = np.random.default_rng(2024)
    starts += [rng.standard_normal((n, 3)) for _ in range(nrandom)]
    best = None
    for d0 in starts:
        try:
            d, E, _ = minimize_spins(field, energy, d0, tol=tol)
        except RuntimeError:
            continue
        if best is None or E < best[1] - 1e-12:
            best = (d, E)
    if best is None:
        raise RuntimeError("no classical minimum found")
    return best
