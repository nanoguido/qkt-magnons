"""
Reference of D. Ghader, New J. Phys. 23, 053022 (2021), arXiv:2010.08621: the momentum-space Hamiltonians of the
Supplementary Notes 1 and 2 (AB-stacked honeycomb bilayers, FM and LAFM ground states), implemented independently of
the package, in the paper's own frame, and the Methods recipes (Fukui-Hatsugai-Suzuki Chern numbers, Eqs. 2-5; Hall
and Nernst conductivities, Eqs. 6-7).

Frame and units of the paper (kept here):
  lattice constant a = 1 (next-nearest-neighbour distance), nearest-neighbour links of an A site
      delta_1 = (0, 1/sqrt3),  delta_2 = (-1/2, -1/(2 sqrt3)),  delta_3 = (1/2, -1/(2 sqrt3));
  AB (Bernal) stacking: B1 below A2, one vertical bond (Supplementary Note 1);
  energies in units of J, S = 1 (the TPD axes are K/J and U/JS); easy-axis anisotropy A = 0.25 J (main text).

The 8 x 8 matrix of the paper acts on (A1, B1, A1*, B1*, A2, B2, A2*, B2*): it is the bosonic dynamical matrix
sigma_3 H_BdG(p) (checked below: it is sigma_3-pseudo-Hermitian), and its four positive eigenvalues are the magnon
bands eps_1 < ... < eps_4.

  f1 = exp(i p_y/sqrt3),  f2 = exp(-i p_y/(2 sqrt3)) cos(p_x/2),  f3 = exp(-i p_y/(2 sqrt3)) sin(p_x/2)
  f_D = 4 D S sin(p_x/2) cos(sqrt3 p_y/2) - 2 D S sin(p_x)
  c1 = (3J + 2A + K) S,  c2 = (K/3 + J) S,  c3 = K S/3

READING OF THE FM OFF-DIAGONAL BLOCKS.  As printed, F12^AB has entries (A1, B2) and (A1*, B2*), while the diagonal
puts the interlayer exchange field J_perp S on B1 and A2 (and the effective fields of Eqs. 2b, 2c couple B1 with A2).
The printed F12 and F21 are each other's transposes, so the printed blocks are swapped: we use the entries (B1, A2),
(B1*, A2*) in the upper block and (A2, B1), (A2*, B1*) in the lower one ("corrected").  The printed version is kept
(fm_ab(..., printed=True)) to show that it is not a spin-wave Hamiltonian (no Goldstone mode at A = U = K = D = 0).
The LAFM AB matrix is used exactly as printed (it is consistent).  The monoclinic and R-3 matrices of the
Supplementary Notes are not used: as printed they are not sigma_3-pseudo-Hermitian (R-3: F12 = F21 with complex
entries) and their interlayer entries do not match the interlayer exchange fields on their diagonals (see
pseudo_hermiticity_defect and README).
"""
import numpy as np

S3 = np.sqrt(3.0)
A1 = np.array([1.0, 0.0])                      # primitive vectors of the paper's frame (a = 1)
A2 = np.array([0.5, S3 / 2])
B1 = 2 * np.pi * np.array([1.0, -1 / S3])      # reciprocal vectors, a_i . b_j = 2 pi delta_ij
B2 = 2 * np.pi * np.array([0.0, 2 / S3])
KPT = np.array([4 * np.pi / 3, 0.0])           # +K valley (f_D = +3 sqrt3 D S there)
MPT = np.array([np.pi, np.pi / S3])            # M point
CELL_AREA = S3 / 2
SIGMA3 = np.diag([1, 1, -1, -1, 1, 1, -1, -1]).astype(float)


def _f(px, py):
    f1 = np.exp(1j * py / S3)
    e = np.exp(-1j * py / (2 * S3))
    return f1, e * np.cos(px / 2), e * np.sin(px / 2)


def _fD(px, py, D, S=1.0):
    return 4 * D * S * np.sin(px / 2) * np.cos(S3 * py / 2) - 2 * D * S * np.sin(px)


def _layer_block(p, J, K, D, A, S, d_A, d_B, u, kitaev_sign=1.0, dmi_sign=1.0):
    """4 x 4 intralayer block (X, Y, X*, Y*) of the paper's matrices.  d_A, d_B: the interlayer field added to the
    particle diagonal of A and B (subtracted on the hole diagonal); u: the layer potential (+U or -U);
    kitaev_sign = -1 for the sqrt3 f3 terms of the LAFM top layer (G22^AB); dmi_sign = -1 for the top LAFM layer."""
    px, py = p[..., 0], p[..., 1]
    f1, f2, f3 = _f(px, py)
    fD = dmi_sign * _fD(px, py, D, S)
    c1 = (3 * J + 2 * A + K) * S; c2 = (K / 3 + J) * S; c3 = K * S / 3
    g = f1 + 2 * f2
    s = kitaev_sign
    M = np.zeros(p.shape[:-1] + (4, 4), complex)
    M[..., 0, 0] = c1 + d_A + fD + u
    M[..., 1, 1] = c1 + d_B - fD + u
    M[..., 2, 2] = -c1 - d_A + fD - u
    M[..., 3, 3] = -c1 - d_B - fD - u
    M[..., 0, 1] = -c2 * g
    M[..., 1, 0] = -c2 * np.conj(g)
    M[..., 2, 3] = c2 * g
    M[..., 3, 2] = c2 * np.conj(g)
    M[..., 0, 3] = c3 * (s * S3 * f3 - f1 + f2)
    M[..., 1, 2] = c3 * (-s * S3 * np.conj(f3) - np.conj(f1) + np.conj(f2))
    M[..., 2, 1] = c3 * (s * S3 * f3 + f1 - f2)
    M[..., 3, 0] = c3 * (-s * S3 * np.conj(f3) + np.conj(f1) - np.conj(f2))
    return M


def fm_ab(p, J=1.0, K=0.0, D=0.0, U=0.0, Jp=0.0, A=0.25, S=1.0, printed=False):
    """H_FM^AB(p) of Supplementary Note 1 (8 x 8).  Layer potentials +U (layer 1) and -U (layer 2)."""
    p = np.asarray(p, float)
    H = np.zeros(p.shape[:-1] + (8, 8), complex)
    H[..., :4, :4] = _layer_block(p, J, K, D, A, S, 0.0, Jp * S, +U)        # F11: J_perp on B1
    H[..., 4:, 4:] = _layer_block(p, J, K, D, A, S, Jp * S, 0.0, -U)        # F22: J_perp on A2
    t = Jp * S
    if printed:                                   # as printed: (A1, B2) and (A1*, B2*)
        H[..., 0, 5] = -t; H[..., 2, 7] = t
        H[..., 5, 0] = -t; H[..., 7, 2] = t
    else:                                         # corrected: (B1, A2) and (B1*, A2*)
        H[..., 1, 4] = -t; H[..., 3, 6] = t
        H[..., 4, 1] = -t; H[..., 6, 3] = t
    return H


def lafm_ab(p, J=1.0, K=0.0, D=0.0, U=0.0, Jp=0.0, A=0.25, S=1.0):
    """H_AFM^AB(p) of Supplementary Note 2 (8 x 8), as printed.  U: external field along z (layer 1 up)."""
    p = np.asarray(p, float)
    H = np.zeros(p.shape[:-1] + (8, 8), complex)
    H[..., :4, :4] = _layer_block(p, J, K, D, A, S, 0.0, -Jp * S, +U)                       # G11
    H[..., 4:, 4:] = _layer_block(p, J, K, D, A, S, -Jp * S, 0.0, -U, kitaev_sign=-1.0,
                                  dmi_sign=-1.0)                                           # G22
    t = Jp * S
    H[..., 1, 6] = t; H[..., 3, 4] = -t           # G12: (B1, A2*) = J_perp S, (B1*, A2) = -J_perp S
    H[..., 4, 3] = t; H[..., 6, 1] = -t           # G21: (A2, B1*) = J_perp S, (A2*, B1) = -J_perp S
    return H


def pseudo_hermiticity_defect(H):
    """max |sigma3 H - (sigma3 H)^dagger|: zero for a dynamical matrix sigma3 H_BdG with Hermitian H_BdG."""
    X = SIGMA3 @ H
    return float(np.max(np.abs(X - np.conj(np.swapaxes(X, -1, -2)))))


def bands(H):
    """The four magnon bands: the positive eigenvalues of the paper's matrix, ascending (eps_1 ... eps_4)."""
    ev = np.sort(np.linalg.eigvals(H).real, axis=-1)
    return ev[..., 4:]


def grid(N, shift=0.0):
    u = (np.arange(N) + shift) / N
    U, V = np.meshgrid(u, u, indexing="ij")
    return U[..., None] * B1 + V[..., None] * B2


# positions of the eight components (A1, B1, A1*, B1*, A2, B2, A2*, B2*) in the paper's frame: the Bloch phases of
# the paper's matrices are exp(i p . delta) with the true link vectors (A2 above B1)
POS = np.array([[0, 0], [0, 1 / S3], [0, 0], [0, 1 / S3], [0, 1 / S3], [0, 2 / S3], [0, 1 / S3], [0, 2 / S3]])


def periodic(hfun):
    """The same matrix in the periodic gauge, H~(p) = U H(p) U^dagger, U = diag(exp(i p . r_s)): H~(p + G) = H~(p),
    as needed by the lattice (FHS) Chern number on a grid that wraps around the zone."""
    def f(p):
        U = np.exp(1j * np.asarray(p, float) @ POS.T)                 # (..., 8)
        return U[..., :, None] * hfun(p) * np.conj(U[..., None, :])
    return f


def _eig_physical(H, metric):
    """Eigenvectors of the physical bands (positive sigma3-norm), ascending energy, normalized with 'metric'
    ('euclid': <u|u> = 1, as written in the paper's Eq. 2; 'sigma3': <u|sigma3|u> = 1, the bosonic metric)."""
    ev, V = np.linalg.eig(H)
    n3 = np.einsum("...ia,ij,...ja->...a", np.conj(V), SIGMA3, V).real
    if np.any(np.sum(n3 > 0, axis=-1) != 4):
        raise ValueError("unstable or degenerate point: not four positive-norm modes")
    key = np.where(n3 > 0, ev.real, np.inf)
    o = np.argsort(key, axis=-1)[..., :4]
    e = np.take_along_axis(ev.real, o, -1)
    v = np.take_along_axis(V, o[..., None, :], -1)
    if metric == "sigma3":
        v = v / np.sqrt(np.take_along_axis(n3, o, -1))[..., None, :]
    else:
        v = v / np.linalg.norm(v, axis=-2, keepdims=True)
    return e, v


def fukui(hfun, N, metric="sigma3", shift=0.0, link="paper"):
    """Berry curvature on an N x N grid (Fukui-Hatsugai-Suzuki, Methods Eqs. 2-4) and Chern numbers (Eq. 5).
    link = 'paper': U_x(p) = <e(p + dp_x)|e(p)> as written in Eq. (2), which gives B = -2 Im <d_x e|d_y e> (the usual
    sign of the Berry curvature); 'fhs': its complex conjugate, the convention of Fukui et al. (opposite sign).
    The inner product uses 'metric'.  The matrix is taken to the periodic gauge first (the grid wraps around).
    Returns (eps (N, N, 4) at the plaquette centres, B (N, N, 4) per unit k-area (the flux of each plaquette over its
    area), C (4,)) for the bands eps_1 ... eps_4."""
    k = grid(N, shift)
    e, v = _eig_physical(periodic(hfun)(k), metric)
    G = SIGMA3 if metric == "sigma3" else np.eye(8)
    def ov(a, b):                                  # <a|G|b> band by band
        return np.einsum("...ia,ij,...ja->...a", np.conj(a), G, b)
    vx = np.roll(v, -1, axis=0); vy = np.roll(v, -1, axis=1); vxy = np.roll(vx, -1, axis=1)
    if link == "paper":
        Ux, Uy = ov(vx, v), ov(vy, v)                          # <e(p+dx)|e(p)>, <e(p+dy)|e(p)>
        Uy_x = ov(vxy, vx); Ux_y = ov(vxy, vy)                 # U_y(p+dx), U_x(p+dy)
    else:
        Ux, Uy = ov(v, vx), ov(v, vy)
        Uy_x = ov(vx, vxy); Ux_y = ov(vy, vxy)
    W = Ux * Uy_x * np.conj(Ux_y) * np.conj(Uy)                 # Eq. (3)
    F = np.angle(W)                                             # flux through one plaquette (grid steps along b1, b2)
    dA = abs(B1[0] * B2[1] - B1[1] * B2[0]) / N ** 2
    C = F.sum(axis=(0, 1)) / (2 * np.pi)
    e_center = bands(hfun(grid(N, shift + 0.5)))               # energies at the plaquette centres (for Eqs. 6, 7)
    return e_center, F / dA, C


def kubo_curvature(hfun, p, h=1e-5):
    """Berry curvature B_n = i sum_{m != n} [(K_x)_nm (K_y)_mn - (K_y)_nm (K_x)_mn] / (eps_n - eps_m)^2 of the four
    physical bands (ascending), K = the paper's dynamical matrix, (X)_nm = (T^-1 X T)_nm in its eigenbasis, K_a its
    derivative (central differences, step h).  Same gauge as the paper's matrix (Bloch phases with the link vectors)."""
    p = np.asarray(p, float)
    Hm = hfun(p)
    ev, T = np.linalg.eig(Hm)
    Ti = np.linalg.inv(T)
    dK = [(hfun(p + h * np.eye(2)[a]) - hfun(p - h * np.eye(2)[a])) / (2 * h) for a in (0, 1)]
    X = [Ti @ d @ T for d in dK]
    L = ev.real
    dL = L[..., :, None] - L[..., None, :]
    off = ~np.eye(8, dtype=bool)
    den = np.where(off, dL ** 2, 1.0)
    Om = np.real(1j * np.sum(np.where(off, X[0] * np.swapaxes(X[1], -1, -2) - X[1] * np.swapaxes(X[0], -1, -2), 0)
                             / den, axis=-1))
    n3 = np.einsum("...ia,ij,...ja->...a", np.conj(T), SIGMA3, T).real
    key = np.where(n3 > 0, L, np.inf)
    o = np.argsort(key, axis=-1)[..., :4]
    return np.take_along_axis(L, o, -1), np.take_along_axis(Om, o, -1)


def c1(x):
    return (1 + x) * np.log1p(x) - x * np.log(x)


def c2(x):
    from scipy.special import spence                            # spence(1 - z) = Li2(z)
    return (1 + x) * np.log((1 + x) / x) ** 2 - np.log(x) ** 2 - 2 * spence(1 + x)


def hall_nernst(e, B, T):
    """Eqs. (6) and (7) per unit area, hbar = k_B = 1, summed over the four physical bands:
       kappa_xy = -(T/V) sum c2(g) B,  alpha_xy = (1/V) sum c1(g) B,  g = 1/(e^{eps/T} - 1),
    with sum_p / V -> int d^2p / (2 pi)^2 over the zone (B per unit k-area, as returned by fukui)."""
    g = 1.0 / np.expm1(e / T)
    N = e.shape[0]
    meas = abs(B1[0] * B2[1] - B1[1] * B2[0]) / N ** 2 / (2 * np.pi) ** 2
    return -T * np.sum(c2(g) * B) * meas, np.sum(c1(g) * B) * meas
