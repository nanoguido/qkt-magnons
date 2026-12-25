"""
Reference of S. A. Owerre, J. Appl. Phys. 120, 043903 (2016), arXiv:1603.04331 (v6): the closed formulas of the
paper, implemented independently of the package, in the paper's own frame (nearest-neighbour distance a = 1),
units J = k_B = hbar = 1.

  Eq. (1)  H = -J sum_<ij> S_i.S_j - J' sum_<<ij>> S_i.S_j + sum_<<ij>> D_ij.S_i x S_j - h sum_i S^z_i ,
           D_ij = nu_ij D z,  J, J' > 0
  Eq. (3)  H_B(k) = h0 sigma0 + hx sigmax + hy sigmay + hz sigmaz ,  basis (b_kA, b_kB)
           h0 = v0 - 2 v_t cos(phi) p_k ,  hx = -v_s sum_mu cos(k.delta_mu) ,  hy = -v_s sum_mu sin(k.delta_mu) ,
           hz = 2 v_t sin(phi) rho_k ,  p_k = sum_mu cos(k.a_mu) ,  rho_k = sum_mu sin(k.a_mu)
           v0 = z v_s + z' v_s' + h ,  v_t = sqrt(v_s'^2 + v_D^2) ,  (v_s, v_s', v_D) = (JS, J'S, DS) ,  z = 3, z' = 6
           phi = arctan(D/J'),  so  v_t cos(phi) = J'S  and  v_t sin(phi) = DS
           delta_1 = (sqrt3, 1)/2, delta_2 = (-sqrt3, 1)/2, delta_3 = (0, -1)              (Fig. 1 text)
           a_1 = (sqrt3, 0), a_2 = (-sqrt3, 3)/2  (Fig. 1 caption);  a_3 = -(a_1 + a_2)   [READING: the three NNN
           vectors of p_k, rho_k are "shown in Fig. 1"; a_3 is not written.  a_3 = -(a_1 + a_2) is the only choice
           that makes rho_k odd and C3-symmetric with a_1, a_2; the opposite triad flips the sign of hz]
  Eq. (4)  eps_lambda(k) = h0(k) + lambda sqrt(hx^2 + hy^2 + hz^2) ,  lambda = +- (top, bottom)
  Eq. (7)  Omega_lambda(k) = -2 Im <d_kx psi_lambda | d_ky psi_lambda>
  Eq. (9)  C_lambda = (1/2pi) int_BZ d^2k Omega_lambda ;  Fig. 2: C_- = +1, C_+ = -1
  Eq. (12) kappa_xy = -(k_B^2 T/(2 pi)^2) sum_lambda int_BZ d^2k c2(n_lambda) Omega_lambda(k)
           c2(x) = (1 + x) (ln((1 + x)/x))^2 - (ln x)^2 - 2 Li2(-x)
  Eq. (13) kappa_xy^inf = (k_B^2/(2 pi)^2) sum_lambda int_BZ d^2k eps_lambda Omega_lambda(k)     (T -> infinity)
  Eq. (16) published low-T law (kappa_E only):
           kappa_E ~ (T/v_s^2)^2 v_t sin(phi) (h + 3 v_s)^2 / (6 sqrt3 pi) Li3(exp(-h/T))
  Fig. 2 / Fig. 3 parameters: S = 1/2, J = 1, J' = D = 0.1 J, mu_B B = 0.1 (h), phi = pi/4.

kappa_xy of Eq. (12) is per unit area of a single 2D layer and dimensionless in units of k_B^2 T/hbar times
(Omega d^2k): it does not depend on the unit of length.
"""
import numpy as np
from scipy.integrate import quad
from scipy.special import spence, zeta

S3 = np.sqrt(3.0)
DELTA = np.array([[S3 / 2, 0.5], [-S3 / 2, 0.5], [0.0, -1.0]])            # NN vectors (Owerre, below Eq. 6)
A1 = np.array([S3, 0.0]); A2 = np.array([-S3 / 2, 1.5])
A_NNN = np.array([A1, A2, -(A1 + A2)])                                      # NNN vectors, a_3 = -(a_1 + a_2)
# reciprocal vectors of Fig. 1: b1 = (4 pi/3a) y, b2 = 2 pi (x - y/sqrt3)/(sqrt3 a).  Check: a_i.b_j = 2 pi delta_ij
B1 = np.array([0.0, 4 * np.pi / 3]); B2 = 2 * np.pi / S3 * np.array([1.0, -1 / S3])
FIG2 = dict(S=0.5, J=1.0, Jp=0.1, D=0.1, h=0.1)


def couplings(S, J, Jp, D, h):
    vs, vsp, vD = J * S, Jp * S, D * S
    vt = np.hypot(vsp, vD); phi = np.arctan2(vD, vsp)
    v0 = 3 * vs + 6 * vsp + h
    return vs, vt, phi, v0


def hvec(kx, ky, S, J, Jp, D, h):
    """(h0, hx, hy, hz) of Eq. (3) and their k-derivatives [(d_x h0, ...), (d_y h0, ...)]."""
    vs, vt, phi, v0 = couplings(S, J, Jp, D, h)
    kd = [kx * d[0] + ky * d[1] for d in DELTA]
    ka = [kx * a[0] + ky * a[1] for a in A_NNN]
    h0 = v0 - 2 * vt * np.cos(phi) * sum(np.cos(x) for x in ka)
    hx = -vs * sum(np.cos(x) for x in kd)
    hy = -vs * sum(np.sin(x) for x in kd)
    hz = 2 * vt * np.sin(phi) * sum(np.sin(x) for x in ka)
    der = []
    for c in (0, 1):
        der.append((2 * vt * np.cos(phi) * sum(a[c] * np.sin(x) for a, x in zip(A_NNN, ka)),
                    vs * sum(d[c] * np.sin(x) for d, x in zip(DELTA, kd)),
                    -vs * sum(d[c] * np.cos(x) for d, x in zip(DELTA, kd)),
                    2 * vt * np.sin(phi) * sum(a[c] * np.cos(x) for a, x in zip(A_NNN, ka))))
    return (h0, hx, hy, hz), der


def bands(kx, ky, S=0.5, J=1.0, Jp=0.1, D=0.1, h=0.1):
    """Eq. (4): (eps_-, eps_+), bottom and top band."""
    (h0, hx, hy, hz), _ = hvec(kx, ky, S, J, Jp, D, h)
    e = np.sqrt(hx ** 2 + hy ** 2 + hz ** 2)
    return h0 - e, h0 + e


def omega(kx, ky, S=0.5, J=1.0, Jp=0.1, D=0.1, h=0.1):
    """Eq. (7) for the Hamiltonian of Eq. (3): (Omega_-, Omega_+).
    Evaluated with the identity Omega_n = -2 Im sum_{m != n} <n|d_x H|m><m|d_y H|n> / (E_n - E_m)^2, which is
    Eq. (7) written without derivatives of the eigenvectors (gauge free), for the explicit 2x2 matrix."""
    kx = np.asarray(kx, float); ky = np.asarray(ky, float)
    (h0, hx, hy, hz), der = hvec(kx, ky, S, J, Jp, D, h)
    sx = np.array([[0, 1], [1, 0]], complex); sy = np.array([[0, -1j], [1j, 0]]); sz = np.diag([1.0 + 0j, -1.0])
    s0 = np.eye(2, dtype=complex)
    mat = lambda c0, cx, cy, cz: (c0[..., None, None] * s0 + cx[..., None, None] * sx + cy[..., None, None] * sy
                                   + cz[..., None, None] * sz)
    H = mat(h0, hx, hy, hz)
    dH = [mat(*[np.broadcast_to(x, kx.shape) for x in der[c]]) for c in (0, 1)]
    E, U = np.linalg.eigh(H)                                    # ascending: (eps_-, eps_+)
    Ud = np.conj(np.swapaxes(U, -1, -2))
    X = Ud @ dH[0] @ U; Y = Ud @ dH[1] @ U
    dE = E[..., 0] - E[..., 1]
    om_minus = -2 * np.imag(X[..., 0, 1] * Y[..., 1, 0]) / dE ** 2
    return om_minus, -om_minus                                  # Omega_+ = -Omega_- (two bands)


def omega_eq8(kx, ky, S=0.5, J=1.0, Jp=0.1, D=0.1, h=0.1, eps=1e-6):
    """Eq. (8) as printed: Omega_lambda = (lambda/2) eps_{mu nu} d_mu Phi d_nu (hz/eps),  tan Phi = hy/hx
    (Eq. 6; the 'phi(k)' of Eq. 8 is read as Phi(k)).  Central finite differences.  Returns (Omega_-, Omega_+)."""
    def parts(x, y):
        (h0, hx, hy, hz), _ = hvec(x, y, S, J, Jp, D, h)
        return np.arctan2(hy, hx), hz / np.sqrt(hx ** 2 + hy ** 2 + hz ** 2)
    def d(c):
        dx, dy = (eps, 0.0) if c == 0 else (0.0, eps)
        Pp, Zp = parts(kx + dx, ky + dy); Pm, Zm = parts(kx - dx, ky - dy)
        dP = np.angle(np.exp(1j * (Pp - Pm))) / (2 * eps)
        return dP, (Zp - Zm) / (2 * eps)
    (Px, Zx), (Py, Zy) = d(0), d(1)
    om_plus = 0.5 * (Px * Zy - Py * Zx)
    return -om_plus, om_plus


def bz_grid(N, shift=0.5):
    """N x N grid of the Brillouin zone spanned by B1, B2; returns kx, ky and the measure d^2k."""
    u = (np.arange(N) + shift) / N
    U, V = np.meshgrid(u, u, indexing="ij")
    k = U[..., None] * B1 + V[..., None] * B2
    return k[..., 0], k[..., 1], abs(B1[0] * B2[1] - B1[1] * B2[0]) / N ** 2


def chern(N=120, **p):
    kx, ky, dk = bz_grid(N, 0.37)
    om_m, om_p = omega(kx, ky, **p)
    return np.sum(om_m) * dk / (2 * np.pi), np.sum(om_p) * dk / (2 * np.pi)


def bose(e, T):
    return 1.0 / np.expm1(e / T)


def c2(x):
    """c2(x) = (1 + x) (ln((1 + x)/x))^2 - (ln x)^2 - 2 Li2(-x);  Li2(-x) = spence(1 + x) (scipy convention)."""
    x = np.maximum(np.asarray(x, float), 1e-300)        # c2(x) -> 0 for x -> 0 (empty band); avoids 1/0
    return (1 + x) * np.log1p(1 / x) ** 2 - np.log(x) ** 2 - 2 * spence(1 + x)


def kappa(T, N=300, shift=0.5, **p):
    """Eq. (12), per unit area, units k_B^2 T / hbar -> (with k_B = hbar = 1) energy units of J."""
    kx, ky, dk = bz_grid(N, shift)
    em, ep = bands(kx, ky, **p)
    om_m, om_p = omega(kx, ky, **p)
    tot = np.sum(c2(bose(em, T)) * om_m + c2(bose(ep, T)) * om_p) * dk
    return -T / (2 * np.pi) ** 2 * tot


def kappa_inf(N=300, shift=0.5, **p):
    """Eq. (13), the T -> infinity limit of Eq. (12)."""
    kx, ky, dk = bz_grid(N, shift)
    em, ep = bands(kx, ky, **p)
    om_m, om_p = omega(kx, ky, **p)
    return np.sum(em * om_m + ep * om_p) * dk / (2 * np.pi) ** 2


def kappa_E_eq16(T, S=0.5, J=1.0, Jp=0.1, D=0.1, h=0.1):
    """Eq. (16) as published (the kappa_E part only; Li3(e^{-h/T}) by its series)."""
    vs, vt, phi, _ = couplings(S, J, Jp, D, h)
    z = np.exp(-h / T)
    li3 = sum(z ** n / n ** 3 for n in range(1, 4000)) if h > 0 else zeta(3)
    return (T / vs ** 2) ** 2 * vt * np.sin(phi) * (h + 3 * vs) ** 2 / (6 * S3 * np.pi) * li3


# ------------------------------------------------------------- low-T asymptote of Eq. (12) (derived here)
# Near k = 0:  eps_-(k) = h + c k^2,  c = (3/4) v_s + (9/2) v_s'   (the paper's Eq. 15 text keeps only 3 v_s/4)
# hy = (v_s/8) k^3 sin(3 theta) and hz = -(3 sqrt3/4) v_D k^3 cos(3 theta) are conjugate harmonics (Re, Im of k^3),
# so Omega_-(k) = beta k^4, isotropic (the C3-invariant quartic), with |beta| = 3 sqrt3 v_D / (64 v_s); the sign of
# beta is taken from omega() at small k (see beta()).  The paper's Eq. (15), Omega_- ~ alpha kx^2 ky^2, is not
# C3-invariant.  Inserting into Eq. (12) for h, T << J S (upper band negligible):
#   kappa_xy -> -(beta T/(4 pi)) (T/c)^3 I(h/T),   I(u) = int_0^inf x^2 c2(n_B(u + x)) dx     (T^4 at h << T)

def stiffness(S=0.5, J=1.0, Jp=0.1, D=0.1, h=0.1):
    return 0.75 * J * S + 4.5 * Jp * S


def beta(S=0.5, J=1.0, Jp=0.1, D=0.1, h=0.1, k=1e-2):
    """Omega_-(k)/k^4 at small k (along x and along y; equal if isotropic)."""
    p = dict(S=S, J=J, Jp=Jp, D=D, h=h)
    return omega(k, 0.0, **p)[0] / k ** 4, omega(0.0, k, **p)[0] / k ** 4


def beta_closed(S=0.5, J=1.0, Jp=0.1, D=0.1, h=0.1):
    return 3 * S3 * D * S / (64 * J * S)


def kappa_lowT(T, S=0.5, J=1.0, Jp=0.1, D=0.1, h=0.1):
    p = dict(S=S, J=J, Jp=Jp, D=D, h=h)
    b = beta(**p)[0]; c = stiffness(**p)
    u = h / T
    I = quad(lambda x: x ** 2 * c2(bose(u + x, 1.0)), 0, np.inf, limit=200)[0]
    return -(b * T / (4 * np.pi)) * (T / c) ** 3 * I
