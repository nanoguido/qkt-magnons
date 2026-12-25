"""
Reference of A. Mook, J. Henk and I. Mertig, PRB 89, 134409 (2014): the closed formulas of the paper, implemented
independently of the package, in the paper's frame (lattice constant a = 1, nearest-neighbour distance 1/2),
energies in meV, temperatures in K, kappa in W/K (two-dimensional, one kagome layer).

  Eq. (1)   H_H = -1/2 sum_{n != m} J^n_m s_m . s_n                        (each pair once: J > 0 ferromagnetic)
  Eq. (3)   H_DM = 1/2 sum_{m != n} D^n_m . (s_m x s_n),  D^n_m = -D^m_n
  Fig. 1(c) DM vectors along +z (-z) for counterclockwise (clockwise) chirality A-B-C (C-B-A); length D
  Eq. (8)   a1 = (1, sqrt3) a/2,  a2 = (-1, sqrt3) a/2;  sites A, B, C at the triangle corners
            [READING: A = 0, B = a1/2, C = a2/2, the positions implied by the bonds of Fig. 4 and Eqs. (20)-(22)]
  Eq. (11)  Omega_j = i sum_{i != j} <i|grad H|j> x <j|grad H|i> / (eps_i - eps_j)^2
  Eq. (12)  kappa_xy = k_B^2 T / ((2 pi)^2 hbar) sum_i int_BZ c2(rho_i) Omega^z_i d^2k
  Eq. (13)  c2(x) = (1 + x) (ln((1 + x)/x))^2 - (ln x)^2 - 2 Li2(-x)
  Eq. (14)  C_i = (1/2pi) int_BZ Omega^z_i d^2k
  Eqs. (18)-(22)  H(k) = [[H_AA, H_AB, H_AC], [H_AB*, H_AA, H_BC], [H_AC*, H_BC*, H_AA]],  H_AA(k) = 0,
            H_AB = -(J_N + iD) s (1 + e^{i(-kx - sqrt3 ky)/2}) - J_NN s (e^{-i kx} + e^{i(kx - sqrt3 ky)/2})
            H_AC = -(J_N - iD) s (1 + e^{i(kx - sqrt3 ky)/2}) - J_NN s (e^{i kx} + e^{i(-kx - sqrt3 ky)/2})
            H_BC = -(J_N + iD) s (1 + e^{i kx}) - 2 J_NN s e^{i kx/2} cos(sqrt3 ky/2)
  Eqs. (23)-(26)  at K = (-4 pi/3, 0): x = -(J_N + iD) s (1 + e^{2 pi i/3}) - 2 J_NN s e^{2 pi i/3},
            eigenvalues 2 Re x and -Re x +- sqrt3 |Im x|
  Eq. (27)  K-point phase boundary: D/J_N = sqrt3 |2 J_NN/J_N - 1|                    (Delta C = +-2)
  Eq. (28)  Gamma-point boundary:   D/J_N = sqrt3 |J_NN/J_N + 1|        (inside the antiferromagnetic region)
  Eq. (34)  kappa_lim = -k_B / ((2 pi)^2 hbar) sum_i int_BZ eps_i Omega^z_i d^2k     (T -> infinity)
  Fig. 3    J_N = 4 meV, D = 1 meV, J_NN = 0: Chern numbers (C1, C2, C3) = (1, 0, -1)
  Fig. 5    D = J_N = 1 meV; gap closing at K for J_NN/J_N = (3 -+ sqrt3)/6; degeneracy along Gamma-K near
            J_NN/J_N = (3 + sqrt3)/6 ... 0.82 (nonlinear boundary, Delta C = +-6)
  Fig. 6(d) phases (1,0,-1), (1,-2,1), (3,-4,1), (-3,2,1) and the antiferromagnetic region
  Fig. 7    D/J_N = 1/4, J_N = 4 meV: kappa_lim = 4.33, -0.01, -4.05 (1e-11 W/K) for J_NN/J_N = 0.1, 387/800, 0.75
  Fig. 11   J_NN/J_N = 1/2, D/J_N = 1/4, J_N = 4 meV: kappa_lim = -2.12e-12 W/K; kappa(T) has a positive maximum at
            low T and vanishes at T_s = 113 K
  Text      "Only the topological phases (1,0,-1) and (-3,2,1) show conductivities with the same sign as the
            associated high-temperature limit."

Not stated in the paper, fixed here:
  * the constant diagonal dropped in Eq. (19).  The magnon energies need it (rho_i in Eq. 12; "negative magnon
    energies" define the antiferromagnetic region): from Eqs. (1), (3) and (10) in linear spin-wave theory it is
    4 J_N s + 4 J_NN s + g mu_B H.  The field is not given for Figs. 3-11; H = 0 here.  kappa_lim and the Chern
    numbers do not depend on the constant (sum_i C_i = 0).
  * the spin length s (Sec. III): s = 1, fixed by kappa_lim of Fig. 7 at J_NN/J_N = 0.1 (s = 1/2 gives half;
    kappa_lim is proportional to s).
  * the sign: with Eqs. (11) and (18)-(22) exactly as printed, Fig. 3 parameters give (C1, C2, C3) = (-1, 0, 1)
    and Fig. 7 gives kappa_lim = -4.33.  The paper's numbers carry the opposite overall sign (a sign
    inconsistency between Eq. (11) or Eqs. (20)-(22) and the reported results).  So only quantities that do not
    depend on the overall sign are compared: |C|, sign(kappa) sign(C1), ratios, zeros.
  * gauge: Eqs. (18)-(22) use Bloch phases of the lattice vectors only (periodic gauge).  The package uses the
    positions of the sites (omega(..., gauge="position") for the local comparison).  The local Berry curvature
    differs between the two; Chern numbers, kappa(T) and kappa_lim do not (checked numerically, 1e-12).
"""
import numpy as np
from scipy.special import spence

S3 = np.sqrt(3.0)
A1 = np.array([0.5, S3 / 2]); A2 = np.array([-0.5, S3 / 2])
POS = np.array([[0.0, 0.0], A1 / 2, A2 / 2])                       # A, B, C
_det = A1[0] * A2[1] - A1[1] * A2[0]
B1 = 2 * np.pi * np.array([A2[1], -A2[0]]) / _det
B2 = 2 * np.pi * np.array([-A1[1], A1[0]]) / _det
K_POINT = np.array([-4 * np.pi / 3, 0.0])                         # below Eq. (22)

KB = 1.380649e-23            # J/K
HBAR = 1.054571817e-34       # J s
MEV = 1.602176634e-22        # J
K_TO_MEV = KB / MEV          # k_B T in meV per K

# parameters of the figures (meV, s = 1)
FIG3 = dict(s=1.0, JN=4.0, D=1.0, JNN=0.0)
FIG7 = [dict(s=1.0, JN=4.0, D=1.0, JNN=4.0 * r) for r in (0.1, 387 / 800, 0.75)]
FIG7_KLIM = np.array([4.33, -0.01, -4.05]) * 1e-11                # W/K
FIG11 = dict(s=1.0, JN=4.0, D=1.0, JNN=2.0)
FIG11_KLIM = -2.12e-12                                             # W/K
FIG11_TS = 113.0                                                   # K


def _terms(s, JN, D, JNN):
    """Bonds of Eqs. (20)-(22) as (row, column, amplitude, (cx, cy)), element += amplitude e^{i(cx kx + cy ky)}."""
    tAB, tAC, tBC = -(JN + 1j * D) * s, -(JN - 1j * D) * s, -(JN + 1j * D) * s
    n = -JNN * s
    return [(0, 1, tAB, (0.0, 0.0)), (0, 1, tAB, (-0.5, -S3 / 2)), (0, 1, n, (-1.0, 0.0)), (0, 1, n, (0.5, -S3 / 2)),
            (0, 2, tAC, (0.0, 0.0)), (0, 2, tAC, (0.5, -S3 / 2)), (0, 2, n, (1.0, 0.0)), (0, 2, n, (-0.5, -S3 / 2)),
            (1, 2, tBC, (0.0, 0.0)), (1, 2, tBC, (1.0, 0.0)),
            # -2 J_NN s e^{i kx/2} cos(sqrt3 ky/2) = -J_NN s (e^{i(kx + sqrt3 ky)/2} + e^{i(kx - sqrt3 ky)/2})
            (1, 2, n, (0.5, S3 / 2)), (1, 2, n, (0.5, -S3 / 2))]


def onsite(s, JN, D, JNN, h=0.0):
    """Constant diagonal dropped in Eq. (19): 4 J_N s + 4 J_NN s + g mu_B H (linear spin-wave theory)."""
    return 4 * JN * s + 4 * JNN * s + h


def hamiltonian(kx, ky, s=1.0, JN=4.0, D=1.0, JNN=0.0, h=0.0, constant=True, order=None):
    """H(k) of Eqs. (18)-(22) (periodic gauge), plus the constant diagonal if constant=True.
    order = None: H;  'x' or 'y': d H / d k_x or d H / d k_y (analytic)."""
    kx = np.asarray(kx, float); ky = np.asarray(ky, float)
    M = np.zeros(kx.shape + (3, 3), complex)
    for (i, j, amp, (cx, cy)) in _terms(s, JN, D, JNN):
        f = amp * np.exp(1j * (cx * kx + cy * ky))
        if order == "x":
            f = f * 1j * cx
        elif order == "y":
            f = f * 1j * cy
        M[..., i, j] += f
    M = M + np.conj(np.swapaxes(M, -1, -2))
    if constant and order is None:
        M = M + onsite(s, JN, D, JNN, h) * np.eye(3)
    return M


def _to_position_gauge(M, kx, ky, order=None, M0=None):
    """U^+ M U with U = diag(e^{i k.r_alpha});  derivative: U^+ (d M + i [M, diag(r_c)]) U ... applied via
    d(U^+ M0 U) = U^+ (dM0 - i[r_c, M0]) U."""
    ph = np.exp(1j * (kx[..., None] * POS[:, 0] + ky[..., None] * POS[:, 1]))
    if order is None:
        X = M
    else:
        rc = POS[:, 0] if order == "x" else POS[:, 1]
        X = M - 1j * (rc[:, None] * M0 - M0 * rc[None, :])
    return np.conj(ph)[..., :, None] * X * ph[..., None, :]


def bands_and_curvature(kx, ky, s=1.0, JN=4.0, D=1.0, JNN=0.0, h=0.0, gauge="paper"):
    """Energies (ascending, with the constant) and Omega^z_j of Eq. (11) exactly as printed."""
    kx = np.asarray(kx, float); ky = np.asarray(ky, float)
    p = dict(s=s, JN=JN, D=D, JNN=JNN, h=h)
    H = hamiltonian(kx, ky, **p)
    dx = hamiltonian(kx, ky, **p, order="x"); dy = hamiltonian(kx, ky, **p, order="y")
    if gauge == "position":
        H0 = H
        dx = _to_position_gauge(dx, kx, ky, "x", H0); dy = _to_position_gauge(dy, kx, ky, "y", H0)
        H = _to_position_gauge(H0, kx, ky)
    E, U = np.linalg.eigh(H)
    Ud = np.conj(np.swapaxes(U, -1, -2))
    X = Ud @ dx @ U; Y = Ud @ dy @ U                                  # X[i, j] = <i|d_x H|j>
    dE = E[..., :, None] - E[..., None, :]
    off = ~np.eye(3, dtype=bool)
    den = np.where(off, dE, 1.0) ** 2
    T = np.where(off, (X * np.swapaxes(Y, -1, -2) - Y * np.swapaxes(X, -1, -2)) / den, 0.0)   # T[i, j]
    Om = np.real(1j * np.sum(T, axis=-2))                             # sum over i != j
    return E, Om


def bz_grid(N, shift=0.5):
    u = (np.arange(N) + shift) / N
    U, V = np.meshgrid(u, u, indexing="ij")
    k = U[..., None] * B1 + V[..., None] * B2
    return k[..., 0], k[..., 1], abs(B1[0] * B2[1] - B1[1] * B2[0]) / N ** 2


def chern(N=120, **p):
    kx, ky, dk = bz_grid(N, 0.37)
    _, Om = bands_and_curvature(kx, ky, **p)
    return np.sum(Om, axis=(0, 1)) * dk / (2 * np.pi)


def c2(x):
    x = np.maximum(np.asarray(x, float), 1e-300)
    return (1 + x) * np.log1p(1 / x) ** 2 - np.log(x) ** 2 - 2 * spence(1 + x)


def kappa(TK, N=150, shift=0.5, **p):
    """Eq. (12) in W/K (T in K, energies in meV)."""
    kx, ky, dk = bz_grid(N, shift)
    E, Om = bands_and_curvature(kx, ky, **p)
    with np.errstate(over="ignore"):
        rho = 1.0 / np.expm1(E / (TK * K_TO_MEV))
    return KB ** 2 * TK / ((2 * np.pi) ** 2 * HBAR) * np.sum(c2(rho) * Om) * dk


def kappa_lim(N=150, shift=0.5, **p):
    """Eq. (34) in W/K."""
    kx, ky, dk = bz_grid(N, shift)
    E, Om = bands_and_curvature(kx, ky, **p)
    return -KB / ((2 * np.pi) ** 2 * HBAR) * np.sum(E * MEV * Om) * dk


def k_point_levels(s=1.0, JN=4.0, D=1.0, JNN=0.0):
    """Eqs. (24)-(26): eigenvalues of H(K) without the constant, ascending."""
    w = np.exp(2j * np.pi / 3)
    x = -(JN + 1j * D) * s * (1 + w) - 2 * JNN * s * w
    return np.sort([2 * x.real, -x.real + S3 * abs(x.imag), -x.real - S3 * abs(x.imag)])


def boundary_K(D_over_JN):
    """Eq. (27) solved for J_NN/J_N: (1 -+ D/(sqrt3 J_N))/2."""
    return 0.5 * (1 - D_over_JN / S3), 0.5 * (1 + D_over_JN / S3)


def boundary_gamma(D_over_JN):
    """Eq. (28) solved for J_NN/J_N (the branch J_NN/J_N + 1 = -D/(sqrt3 J_N) and +D/(sqrt3 J_N))."""
    return -1 - D_over_JN / S3, -1 + D_over_JN / S3


def zero_crossings(T, kap):
    out = []
    for a in range(len(T) - 1):
        if np.sign(kap[a]) != np.sign(kap[a + 1]):
            la, lb = np.log(T[a]), np.log(T[a + 1])
            out.append(np.exp(la - kap[a] * (lb - la) / (kap[a + 1] - kap[a])))
    return np.array(out)
