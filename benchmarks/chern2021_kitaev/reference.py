"""
Reference of Chern, Zhang and Kim, PRL 126, 147201 (2021) [arXiv:2008.12788] and of the follow-up by Zhang, Chern
and Kim, PRB 103, 174402 (2021) [arXiv:2102.00014]: their linear spin-wave theory of the field-polarized K-Gamma-
Gamma' honeycomb magnet, implemented from their equations, independently of the package.

Model (main text):  H = sum_lambda sum_<ij> in lambda S_i^T H_lambda S_j - sum_i h . S_i ,
      H_x = [[K, G', G'], [G', 0, G], [G', G, 0]],  H_y = [[0, G', G], [G', K, G'], [G, G', 0]],
      H_z = [[0, G, G'], [G, 0, G'], [G', G', K]]          (cubic spin components; G = Gamma, G' = Gamma').
Crystallographic axes (Fig. 1), in the cubic basis:  a = [11-2]/sqrt6, b = [-110]/sqrt2, c = [111]/sqrt3.
Eq. (1): local frame R = [[cos t cos p, -sin p, sin t cos p], [cos t sin p, cos p, sin t sin p], [-sin t, 0, cos t]],
         spins S_i = S (sin t cos p, sin t sin p, cos t);  rotated couplings  H~_lambda = R^T H_lambda R.
         (+a: {t, p} = {arccos(-sqrt(2/3)), pi/4};  -a: {arccos(sqrt(2/3)), 5 pi/4};  b: {pi/2, 3 pi/4}.)
Eq. (S2): Holstein-Primakoff, S~z = S - n, S~x = sqrt(S/2)(b + b^+), S~y = sqrt(S/2)(b - b^+)/i.
Eq. (S3): H/S = sum_k Psi^+ D_k Psi,  Psi = (b_1k, b_2k, b^+_1-k, b^+_2-k),  D_k = [[A_k, B_k], [B*_-k, A^T_-k]],
      A_k = [[h, 0], [0, h]] + sum_lambda [[-h33, (h11 + h22)/2 e^{ik.d}], [(h11 + h22)/2 e^{-ik.d}, -h33]],
      B_k = sum_lambda (h11 + 2i h12 - h22)/2 [[0, e^{ik.d}], [e^{-ik.d}, 0]],
      with h_mn the entries of H~_lambda and d = d_lambda the cell displacement of the bond (S9).
      Two remarks on (S3), both checked against their Fig. 2 (README):
      (i) Zeeman entry.  Expanding -h S~z = h n - h S, the Holstein-Primakoff expansion in the normalization of
          (S3) (Ising entry -h33, hopping (h11 + h22)/2, i.e. the BdG matrix is S D_k) gives h/S, not h.  Written
          as printed, (S3) applies the field S h instead of h.  Here the physical expansion (h/S) is used; the
          literal reading is kappa2d(..., h_over_SK = S x, gauge = "cell").
      (ii) Phases.  (S3) carries e^{ik.d_lambda} with the cell displacements (both sites of a cell at the same
          point).  The spectrum does not depend on this, but the Berry curvature at a given k does, and so does
          kappa_xy (only the Chern numbers are invariant).  The physical Berry curvature keeps the positions:
          phases e^{ik.(d_lambda + r2 - r1)} (gauge = "bond").  "cell_x" groups the sites into another cell; that
          kappa_xy changes with it shows that the cell phases are a choice, not physics.
      In the bond gauge the bosonic BdG matrix is S D_k (H = (1/2) sum_k Psi^+ (S D_k) Psi + const), and the magnon
      energies are the positive eigenvalues of sigma3 S D_k.
      Cell displacements (S9): d_x = -a2, d_y = a1 - a2, d_z = 0 (site 2 sits a/sqrt3 above site 1 along b),
      a1 = a x, a2 = a (1/2, sqrt3/2), x along the crystallographic a direction, y along b.
Eq. (2): kappa_xy = -(k_B^2 T / hbar V) sum_n sum_k [c2(g(eps_nk)) - pi^2/3] Omega_nk,
      c2(x) = (1 + x) ln^2((1 + x)/x) - ln^2 x - 2 Li2(-x);   the pi^2/3 term drops (Chern numbers add to zero).
      Omega_n = i [sigma3 d_x T^+ sigma3 d_y T - (x <-> y)]_nn  (Eq. 4, 8).
      Per layer (kappa^2D = kappa_xy d):  kappa^2D = -T sum_n int d^2k/(2 pi)^2 c2(g(eps_nk)) Omega_nk.
Chern numbers (both papers): field along +-a: C_1 = -+1 (lower band), C_2 = +-1;  field along b: C = 0.
Theorems: kappa_xy(-a) = -kappa_xy(+a) (Theorem 1);  kappa_xy(b) = 0 (Theorem 2).
Fig. 2: S = 1/2, |K| = 80 K, d = 5.72 A;  h/S|K| = 0.2 (a, -a), 0.3 (b) for (K, G, G') = (-1, 0.2, -0.02);
      0.4 (a, -a), 0.6 (b) for (-1, 0.4, -0.04).  Text: "the maximum value of kappa^2D/T for (K, G, G') =
      (-1, 0.2, -0.02) is about 0.25 x (pi/6)(k_B^2/hbar)".
PRB 103, 174402, Table I / II: magnetization of the partially polarized phase for a field tilted by 60 degrees from
      c towards a, h = h (g_perp cos 60 [111] + g_par sin 60 [11-2]), (K, G, G') = (-1, 0.2, -0.02).

Units here: energies in |K|, lengths in the nearest-neighbour distance (lattice constant a = sqrt3).
"""
import numpy as np
from scipy.special import spence

SQ3 = np.sqrt(3.0)
A_LAT = SQ3                                                     # lattice constant in nearest-neighbour units
A1 = A_LAT * np.array([1.0, 0.0])
A2 = A_LAT * np.array([0.5, SQ3 / 2])
DELTA = {"x": -A2, "y": A1 - A2, "z": np.zeros(2)}              # Eq. (S9): cell displacement of each bond type
R21 = np.array([0.0, 1.0])                                     # position of site 2 relative to site 1 (along b)
PHASE = {"cell": DELTA,                                       # Eq. (S3) literally: cell displacements only
         "bond": {lam: d + R21 for lam, d in DELTA.items()},   # bond vectors d_lambda + r2 - r1 (positions kept)
         "cell_x": {lam: d + A2 for lam, d in DELTA.items()}}  # cell displacements, other cell (x bond inside)

# crystallographic directions in the cubic basis (Fig. 1)
AX_A = np.array([1.0, 1.0, -2.0]) / np.sqrt(6)
AX_B = np.array([-1.0, 1.0, 0.0]) / np.sqrt(2)
AX_C = np.array([1.0, 1.0, 1.0]) / SQ3

# their values (Fig. 2, text)
K_KELVIN = 80.0                  # |K|
D_INTERLAYER = 5.72e-10          # m
PAPER_SETS = {                   # (K, Gamma, Gamma'): (h/S|K| along +-a, h/S|K| along b)
    (-1.0, 0.2, -0.02): (0.2, 0.3),
    (-1.0, 0.4, -0.04): (0.4, 0.6),
}
KAPPA_PEAK_SET1 = 0.25           # max kappa^2D/T in units of (pi/6) k_B^2/hbar, set 1, field along a (text)

# Fig. 2(a) and 2(b), field along +a: markers digitized from the arXiv v1 PDF (page 2 rendered at 300 dpi; marker
# centroids from the colour mask; axes calibrated on the frame lines, left axis kappa_xy/T in mW/(K^2 m) converted
# with 0.827 mW/(K^2 m) = 0.5 (pi/6) k_B^2/hbar, their half-quantized line).  Reading error about 0.003 in these units
# and 0.1 K in T; the legend marker and the first point (merged with the axis) are left out.
FIG2A_T = np.array([2.58, 3.60, 4.62, 5.75, 6.77, 7.81, 8.82, 9.95, 10.97, 11.99, 13.12, 14.25, 15.49, 16.59,
                    17.73, 18.85])
FIG2A = np.array([0.0148, 0.0317, 0.0582, 0.1005, 0.1389, 0.1738, 0.2038, 0.2235, 0.2383, 0.2501, 0.2540, 0.2580,
                  0.2580, 0.2540, 0.2501, 0.2462])
FIG2B_T = np.array([2.64, 4.01, 5.03, 6.06, 6.98, 8.02, 9.45, 10.97, 11.99, 13.46, 14.96, 15.98, 17.46, 18.95])
FIG2B = np.array([0.0049, 0.0131, 0.0224, 0.0323, 0.0416, 0.0485, 0.0553, 0.0593, 0.0601, 0.0601, 0.0593, 0.0577,
                  0.0562, 0.0540])

# PRB 103, 174402: Table I (g = (1, 1)) and Table II (g_par, g_perp) = (2.3, 1.3): h/S|K|, S_a/S, S_b/S, S_c/S
TABLE_I = np.array([[0.10, 0.996103, 0, 0.088193], [0.12, 0.994717, 0, 0.102656], [0.14, 0.993218, 0, 0.116265],
                    [0.16, 0.991633, 0, 0.129088], [0.18, 0.989983, 0, 0.141185]])
TABLE_II = np.array([[0.05, 0.998427, 0, 0.056059], [0.07, 0.997302, 0, 0.073410], [0.09, 0.996064, 0, 0.088640],
                     [0.11, 0.994774, 0, 0.102106], [0.13, 0.993470, 0, 0.114090]])


def couplings(K, G, Gp):
    """H_lambda of the main text (cubic components)."""
    return {"x": np.array([[K, Gp, Gp], [Gp, 0, G], [Gp, G, 0]]),
            "y": np.array([[0, Gp, G], [Gp, K, Gp], [G, Gp, 0]]),
            "z": np.array([[0, G, Gp], [G, 0, Gp], [Gp, Gp, K]])}


def direction(phi):
    """Unit vector in the honeycomb plane at angle phi from a towards b (cubic components)."""
    return np.cos(phi) * AX_A + np.sin(phi) * AX_B


def rotation(n):
    """Eq. (1) for the spin direction n (cubic components)."""
    t = np.arccos(np.clip(n[2], -1, 1)); p = np.arctan2(n[1], n[0])
    return np.array([[np.cos(t) * np.cos(p), -np.sin(p), np.sin(t) * np.cos(p)],
                     [np.cos(t) * np.sin(p), np.cos(p), np.sin(t) * np.sin(p)],
                     [-np.sin(t), 0.0, np.cos(t)]])


def _blocks(k, K, G, Gp, h, R, S, gauge):
    """A_k and B_k of Eq. (S3) (Zeeman entry h/S)."""
    A = np.zeros(k.shape[:-1] + (2, 2), complex); B = np.zeros_like(A)
    A[..., 0, 0] = A[..., 1, 1] = h / S
    for lam, H in couplings(K, G, Gp).items():
        Ht = R.T @ H @ R
        e = np.exp(1j * (k @ PHASE[gauge][lam]))
        A[..., 0, 0] -= Ht[2, 2]; A[..., 1, 1] -= Ht[2, 2]
        A[..., 0, 1] += 0.5 * (Ht[0, 0] + Ht[1, 1]) * e
        A[..., 1, 0] += 0.5 * (Ht[0, 0] + Ht[1, 1]) * np.conj(e)
        c = 0.5 * (Ht[0, 0] + 2j * Ht[0, 1] - Ht[1, 1])
        B[..., 0, 1] += c * e; B[..., 1, 0] += c * np.conj(e)
    return A, B


def bdg_matrix(k, K, G, Gp, h_over_SK, phi, S=0.5, gauge="bond"):
    """S D_k of Eq. (S3) on an array of k (..., 2), polarized state along the in-plane field at angle phi:
    D_k = [[A_k, B_k], [B*_-k, A^T_-k]]."""
    R = rotation(direction(phi))
    h = h_over_SK * S * abs(K)
    k = np.asarray(k, float)
    A, B = _blocks(k, K, G, Gp, h, R, S, gauge)
    Am, Bm = _blocks(-k, K, G, Gp, h, R, S, gauge)
    D = np.zeros(k.shape[:-1] + (4, 4), complex)
    D[..., :2, :2] = A; D[..., :2, 2:] = B
    D[..., 2:, :2] = np.conj(Bm); D[..., 2:, 2:] = np.swapaxes(Am, -1, -2)
    return S * D


SIG3 = np.diag([1.0, 1.0, -1.0, -1.0])


def berry_kubo(k, K, G, Gp, h_over_SK, phi, S=0.5, gauge="bond", dk=1e-5):
    """Energies and Berry curvature of the two magnon bands (increasing energy) at the points k, from
    Omega_n = -2 s_n sum_{m != n} s_m Im[(u_n^+ d_x H u_m)(u_m^+ d_y H u_n)] / (l_n - l_m)^2,
    with sigma3 H u_m = l_m u_m, u_m^+ sigma3 u_n = s_m delta_mn (equivalent to Omega_n = i[sigma3 d_x T^+ sigma3 d_y T
    - (x <-> y)]_nn of Eq. (4)); d_a H by central differences of step dk."""
    args = (K, G, Gp, h_over_SK, phi)
    H = bdg_matrix(k, *args, S=S, gauge=gauge)
    w, v = np.linalg.eig(SIG3 @ H)
    w = w.real
    o = np.argsort(w, axis=-1)
    w = np.take_along_axis(w, o, -1); v = np.take_along_axis(v, o[..., None, :], -1)
    nrm = np.real(np.einsum("...in,ij,...jn->...n", np.conj(v), SIG3, v))
    v = v / np.sqrt(np.abs(nrm))[..., None, :]; s = np.sign(nrm)
    X = []
    for e in np.eye(2):
        dH = (bdg_matrix(k + dk * e, *args, S=S, gauge=gauge) - bdg_matrix(k - dk * e, *args, S=S, gauge=gauge)) / (2 * dk)
        X.append(np.einsum("...in,...ij,...jm->...nm", np.conj(v), dH, v))
    Om = np.zeros_like(w)
    for n in range(4):
        for m in range(4):
            if m != n:
                Om[..., n] += -2 * s[..., n] * s[..., m] * np.imag(X[0][..., n, m] * X[1][..., m, n]) \
                    / (w[..., n] - w[..., m]) ** 2
    return w[..., 2:], Om[..., 2:]                               # particle bands: l > 0, s = +1


def bands_vectors(k, *args, **kw):
    """Magnon energies (two particle bands, increasing) and para-unitary eigenvectors u (u^+ sigma3 u = 1)."""
    H = bdg_matrix(k, *args, **kw)
    w, v = np.linalg.eig(SIG3 @ H)
    w = w.real
    order = np.argsort(-w, axis=-1)[..., :2][..., ::-1]          # the two positive ones, increasing
    E = np.take_along_axis(w, order, -1)
    U = np.take_along_axis(v, order[..., None, :], -1)
    norm = np.real(np.einsum("...in,ij,...jn->...n", np.conj(U), SIG3, U))
    return E, U / np.sqrt(norm)[..., None, :]


def grid(N, shift=0.5):
    """k grid on the parallelogram of the reciprocal vectors (Eq. S4), in nearest-neighbour units."""
    B1 = 2 * np.pi / A_LAT * np.array([1.0, -1 / SQ3]); B2 = 2 * np.pi / A_LAT * np.array([0.0, 2 / SQ3])
    u = (np.arange(N + 1) + shift) / N
    U, V = np.meshgrid(u, u, indexing="ij")
    return U[..., None] * B1 + V[..., None] * B2, abs(B1[0] * B2[1] - B1[1] * B2[0]) / N ** 2


def plaquette_curvature(K, G, Gp, h_over_SK, phi, N=240, S=0.5, gauge="bond"):
    """Berry flux of each band through each plaquette of an N x N grid (Fukui-Hatsugai-Suzuki, sigma3 metric),
    Omega dA = -arg prod <u(k_i)|sigma3|u(k_i+1)> counterclockwise (A = i <u|sigma3|grad u>), and the energies
    at the plaquette centres."""
    k, dA = grid(N)
    E, U = bands_vectors(k, K, G, Gp, h_over_SK, phi, S=S, gauge=gauge)
    link = lambda X, Y: np.einsum("...in,ij,...jn->...n", np.conj(X), SIG3, Y)
    U00, U10, U11, U01 = U[:-1, :-1], U[1:, :-1], U[1:, 1:], U[:-1, 1:]
    F = -np.angle(link(U00, U10) * link(U10, U11) * link(U11, U01) * link(U01, U00))
    Ec = 0.25 * (E[:-1, :-1] + E[1:, :-1] + E[1:, 1:] + E[:-1, 1:])
    return F, Ec, dA, E


def chern(K, G, Gp, h_over_SK, phi, N=120, S=0.5, gauge="bond"):
    F, *_ = plaquette_curvature(K, G, Gp, h_over_SK, phi, N=N, S=S, gauge=gauge)
    return F.sum(axis=(0, 1)) / (2 * np.pi)


def c2(rho):
    """Matsumoto-Murakami c2 of the Bose occupation rho (set to 0 below rho = 1e-30, where it is < 1e-26)."""
    r = np.where(rho > 1e-30, rho, 1.0)
    out = (1 + r) * np.log((1 + r) / r) ** 2 - np.log(r) ** 2 - 2 * spence(1 + r)   # Li2(-x) = spence(1 + x)
    return np.where(rho > 1e-30, out, 0.0)


def kappa2d(T, K, G, Gp, h_over_SK, phi, N=240, S=0.5, gauge="bond"):
    """kappa^2D (units k_B^2 |K| / hbar; divide by T for kappa^2D/T in k_B^2/hbar), Eq. (2) per layer, with the
    plaquette fluxes and the energies at the plaquette centres."""
    F, Ec, dA, _ = plaquette_curvature(K, G, Gp, h_over_SK, phi, N=N, S=S, gauge=gauge)
    out = []
    for t in np.atleast_1d(T):
        rho = 1.0 / np.expm1(np.minimum(Ec / t, 600.0))
        out.append(-t * np.sum(c2(rho) * F) / (2 * np.pi) ** 2)
    return np.array(out)


def uniform_canting(h_over_SK, g_par, g_perp, K=-1.0, G=0.2, Gp=-0.02, tilt_deg=60.0):
    """Classical uniform ferromagnet (PRB 103, 174402, Sec. IV) in the field h (g_perp cos t [111] + g_par sin t
    [11-2]): minimizes E/(N S^2) = (1/2) n.(sum_lambda H_lambda).n - (h/S) . n over unit vectors n in the a-c plane.
    Returns (S_a/S, S_b/S, S_c/S)."""
    Hs = sum(couplings(K, G, Gp).values())
    t = np.radians(tilt_deg)
    hv = h_over_SK * abs(K) * (g_perp * np.cos(t) * AX_C + g_par * np.sin(t) * AX_A)
    al = np.linspace(-np.pi, np.pi, 200001)
    n = np.outer(np.sin(al), AX_A) + np.outer(np.cos(al), AX_C)
    E = 0.5 * np.einsum("ni,ij,nj->n", n, Hs, n) - n @ hv
    i = np.argmin(E)
    from scipy.optimize import minimize_scalar
    r = minimize_scalar(lambda x: 0.5 * (np.sin(x) * AX_A + np.cos(x) * AX_C) @ Hs @ (np.sin(x) * AX_A + np.cos(x) * AX_C)
                        - (np.sin(x) * AX_A + np.cos(x) * AX_C) @ hv, bracket=(al[i] - 1e-3, al[i], al[i] + 1e-3), tol=1e-14)
    return np.sin(r.x), 0.0, np.cos(r.x)


def to_SI_kappa_over_T(k2d_over_T):
    """kappa^2D/T in k_B^2/hbar -> kappa_xy/T = kappa^2D/(T d) in mW/(K^2 m) (their left axes)."""
    kB, hbar = 1.380649e-23, 1.054571817e-34
    return k2d_over_T * kB ** 2 / hbar / D_INTERLAYER * 1e3


def kappa2d_literal(T, K, G, Gp, x, phi, N=240, S=0.5):
    """Eq. (S3) exactly as printed: Zeeman entry h = x S|K| in D_k (physical field S h) and cell phases."""
    return kappa2d(T, K, G, Gp, x * S, phi, N=N, S=S, gauge="cell")
