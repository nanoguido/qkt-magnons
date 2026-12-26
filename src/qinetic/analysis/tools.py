"""
Analysis tools on top of the response coefficients, in the conventions of responses.py (per unit cell,
j_c = -sum_n tau^n kappa^(n)_{c;ab} d_aT d_bT, hbar = k_B = 1):

  * kappa0_sectors     : the intrinsic coefficient split by its origin in the kinetic equation
                         (sectors do, od, oo, M of the driven density matrix and the local-equilibrium current W),
                         and W split into dispersion, quantum metric and metric dipole;
  * second_order_exact : the second-order coefficient at a finite relaxation time, without the tau expansion;
  * physical_currents  : currents in W/m for a gradient in K/um and a relaxation time in ps;
  * orbital_moments, orbital_response : orbital angular momentum of the magnons (wave-packet self-rotation,
                         Go et al.), its Drude current and the branch-resolved polarization by a gradient;
  * ribbon_magnetization, plateau_profile, flake_cut_current : finite-sample diagnostics;
  * ribbon_edge_decomposition : net current of a strip = interior coefficient + d/dT of the edge currents of
                         the previous order (universal at first order, edge dependent at second order);
  * gradient_expansion : local current j = sigma T' + mu T'' + kappa T'^2 for any profile, exact in tau, in the
                         Weyl (midpoint) or site convention of the local density (the latter is what ribbons measure).
"""
import itertools
import numpy as np

from ..engines import responses as R
from ..geometries import realspace

XY = "xy"

# physical constants (SI)
from ..units import MEV, HBAR, KB  # noqa: E402  (one source for the constants)


# ------------------------------------------------------------------ intrinsic coefficient by sectors
def kappa0_sectors(g, T, comp=(0, 1, 1), observable="heat"):
    """
    Pieces of kappa^(0)_{c;ab} (statistical drive, transport) for comp = (c, a, b), per cell:
      dd    : the Drude coefficient kappa^(2) (for reference; multiplies tau^2)
      do, od, oo, M : driven density matrix at order tau^0 (sector names as in the paper)
      W     : current of the local equilibrium, and its split W_disp + W_metric + W_dipole (two-band formula)
      total : do + od + oo + M + W  (= kappa^(0))
    """
    c, a, b = comp
    sg = R._sign(observable); A = g.cell_area
    d1, d2 = g._dT_N0(T)

    def pieces(gv):
        S1p = g._drift(d2, gv)
        A1p, B1p, C1p = g.Pd(S1p), g.G(S1p), -g.G(S1p, 2)
        DA, DB, DC = g._drift(A1p, gv), g._drift(B1p, gv), g._drift(C1p, gv)
        M = g._moyal2(d2, gv)
        X = dict(dd=g.Pd(DA), do=g.Pd(DC), od=-g.G(DA, 2), oo=g.G(DB), M=g.G(M))
        return {k: g.current(v, c, observable) for k, v in X.items()}

    ea, eb = np.eye(2)[a], np.eye(2)[b]
    if a == b:
        P = pieces(ea)
    else:
        Pab, Pa, Pb = pieces(ea + eb), pieces(ea), pieces(eb)
        P = {k: 0.5 * (Pab[k] - Pa[k] - Pb[k]) for k in Pab}
    out = {k: -A * sg * v for k, v in P.items()}
    out["W"] = -A * sg * R.moyal_tensor(g, T, observable)[c, a, b]
    if observable == "heat":
        out.update(_moyal_split(g, T, comp))
    out["total"] = sum(out[k] for k in ("do", "od", "oo", "M", "W"))
    return out


def _moyal_split(g, T, comp):
    """W = -(1/16) sum_k sum_n d_T^2 N_n [D_a D_b D_c (K^2)]_nn, split for two bands into
    d_a d_b d_c eps_n^2 (dispersion), 6 S[G^{ab} d_c lambda_nm] (metric) and 3 S[lambda_nm d_c G^{ab}] (metric dipole),
    with lambda = eps^2 and S the normalized symmetrization over (a, b, c)."""
    c, a, b = comp
    A = g.cell_area
    off = g.offmask; ie = np.where(off, 1j * g.Lqp, 1.0)
    r = [np.where(off, g.to_qp(g.V[i]) / ie, 0) for i in (0, 1)]
    sw = lambda X: np.swapaxes(X, -1, -2)
    G = {(i, j): np.real(r[i] * sw(r[j])) for i in (0, 1) for j in (0, 1)}
    lam = g.L ** 2
    lnm = lam[..., :, None] - lam[..., None, :]
    _, d2 = g._dT_N0(T)
    d2n = np.real(np.diagonal(g.to_qp(d2), axis1=-2, axis2=-1))
    perms = [(a, b, c), (b, c, a), (c, a, b)]                       # S[X^{ij} Y^k] for X symmetric
    disp = g.dk(g.dk(g.dk(lam, a), b), c)
    met = -sum(6 * G[i, j] * g.dk(lnm, k) for i, j, k in perms) / 3
    dip = -sum(3 * lnm * g.dk(G[i, j], k) for i, j, k in perms) / 3
    pre = -g.meas * g.nambu / 16
    tot = lambda Xn: -A * pre * float(np.sum(d2n * Xn))
    return dict(W_disp=tot(disp), W_metric=tot(np.sum(np.where(off, met, 0), -1)),
                W_dipole=tot(np.sum(np.where(off, dip, 0), -1)))


def kappa0_geometry(g, T, comp=(0, 1, 1)):
    """
    Geometric decomposition of the transport kappa^(0)_{c;ab} of the heat current (statistical drive), per cell, as
    in Fig. 2(g) of the paper:  metric (terms with two interband connections, G = Re r r), metric dipole (their
    momentum derivatives, Christoffel symbol), dispersion (d^3 eps^2 of the local-equilibrium current) and a rest
    (genuine connection derivative, zero for two bands).  Each is the sum of the driven density matrix and of W:
        metric = driven_metric + W_metric,  dipole = driven_dipole + W_dipole,  dispersion = W_disp.
    The driven part: Pd(DC), G(DB), -G^2(DA) and the part of the Moyal source with the velocity are metric; the rest of
    the Moyal source, with the covariant derivative of the connection r^e_{mn;e}, splits by parts into
    (1/2) d_e Q_mn (metric dipole, Q_mn = r^c_nm r^e_mn) and (1/2)[r^c r^e_{;e} - r^c_{;e} r^e] (rest).
    """
    c, a, b = comp
    if a != b:
        ea, eb = np.eye(2)[a], np.eye(2)[b]
        P, Pa, Pb = (_geometry_dir(g, T, c, e) for e in (ea + eb, ea, eb))
        return {k: 0.5 * (P[k] - Pa[k] - Pb[k]) for k in P}
    return _geometry_dir(g, T, c, np.eye(2)[a])


def _geometry_dir(g, T, c, e):
    from ..engines.kinetic import _vertex_derivatives
    A = g.cell_area
    jc = 0.5 * (g.K @ g.V[c] + g.V[c] @ g.K)
    cur = lambda X: -A * float(np.real(np.sum(np.trace(jc @ X, axis1=-2, axis2=-1)))) * g.meas * g.nambu
    d1, d2 = g._dT_N0(T)
    S1p = g._drift(d2, e); A1p, B1p, C1p = g.Pd(S1p), g.G(S1p), -g.G(S1p, 2)
    DA, DB, DC = g._drift(A1p, e), g._drift(B1p, e), g._drift(C1p, e)
    W, _ = _vertex_derivatives(g)
    off = g.offmask; Lqp = g.Lqp; ie = np.where(off, 1j * Lqp, 1.0)
    We = sum(e[i] * e[j] * W[i][j] for i in (0, 1) for j in (0, 1))
    Wce = sum(e[j] * W[c][j] for j in (0, 1))
    Ve = e[0] * g.V[0] + e[1] * g.V[1]
    re = np.where(off, g.to_qp(Ve) / ie, 0); rc = np.where(off, g.to_qp(g.V[c]) / ie, 0)
    dee = e[0] * g.dk(g.L, 0) + e[1] * g.dk(g.L, 1); dce = g.dk(g.L, c)
    de_mn = dee[..., :, None] - dee[..., None, :]; dc_mn = dce[..., :, None] - dce[..., None, :]
    Wt = g.to_qp(We)
    Wmet = np.where(off, 2j * re * de_mn, 0); Wconn = np.where(off, Wt, 0) - Wmet
    d2t = np.real(np.diagonal(g.to_qp(d2), axis1=-2, axis2=-1))
    Mpart = lambda Wx: g.from_qp((1j / 8) * Wx * (d2t[..., None, :] - d2t[..., :, None]))
    driven_metric = cur(g.Pd(DC)) + cur(g.G(DB)) + cur(-g.G(DA, 2)) + cur(g.G(Mpart(Wmet)))
    connection = cur(g.G(Mpart(Wconn)))
    # split of the connection part: dipole of the metric (by parts) and the rest
    re_e = np.where(off, (Wt - 2j * re * de_mn) / ie, 0)                               # r^e_{mn;e}
    rc_e = np.where(off, (g.to_qp(Wce) - 1j * rc * de_mn - 1j * re * dc_mn) / ie, 0)  # r^c_{mn;e}
    L = g.L
    F = np.where(off, (L[..., :, None] + L[..., None, :]) * (-Lqp) * (d2t[..., None, :] - d2t[..., :, None]), 0)
    c0 = -A * g.meas * g.nambu * (-1.0 / 16)
    tr = lambda X: float(np.real(np.sum(X)))
    sw = lambda X: np.swapaxes(X, -1, -2)
    Q = sw(rc) * re
    dde = lambda X: e[0] * g.dk(X, 0) + e[1] * g.dk(X, 1)
    driven_dipole = c0 * 0.5 * tr(F * dde(Q))
    rest = c0 * 0.5 * tr(F * (sw(rc) * re_e - sw(rc_e) * re))
    Wsplit = _moyal_split_dir(g, T, c, e)
    out = dict(driven_metric=driven_metric, driven_dipole=driven_dipole, rest=rest,
               driven_connection_check=connection - driven_dipole - rest, **Wsplit)
    out["metric"] = driven_metric + Wsplit["W_metric"]
    out["dipole"] = driven_dipole + Wsplit["W_dipole"]
    out["dispersion"] = Wsplit["W_disp"]
    out["total"] = out["metric"] + out["dipole"] + out["dispersion"] + rest
    return out


def _moyal_split_dir(g, T, c, e):
    """_moyal_split for current c and a gradient along the unit vector e (component c;ee)."""
    A = g.cell_area
    off = g.offmask; ie = np.where(off, 1j * g.Lqp, 1.0)
    r = [np.where(off, g.to_qp(g.V[i]) / ie, 0) for i in (0, 1)]
    sw = lambda X: np.swapaxes(X, -1, -2)
    G = {(i, j): np.real(r[i] * sw(r[j])) for i in (0, 1) for j in (0, 1)}
    lam = g.L ** 2
    lnm = lam[..., :, None] - lam[..., None, :]
    _, d2 = g._dT_N0(T)
    d2n = np.real(np.diagonal(g.to_qp(d2), axis1=-2, axis2=-1))
    disp = met = dip = 0.0
    pre = -g.meas * g.nambu / 16
    for a, b in itertools.product((0, 1), repeat=2):
        w = e[a] * e[b]
        if w == 0:
            continue
        perms = [(a, b, c), (b, c, a), (c, a, b)]
        dsp = g.dk(g.dk(g.dk(lam, a), b), c)
        mt = -sum(6 * G[i, j] * g.dk(lnm, k) for i, j, k in perms) / 3
        dp = -sum(3 * lnm * g.dk(G[i, j], k) for i, j, k in perms) / 3
        disp += w * float(np.sum(d2n * dsp)); met += w * float(np.sum(d2n * np.sum(np.where(off, mt, 0), -1)))
        dip += w * float(np.sum(d2n * np.sum(np.where(off, dp, 0), -1)))
    return dict(W_disp=-A * pre * disp, W_metric=-A * pre * met, W_dipole=-A * pre * dip)


# ------------------------------------------------------------------ orbital angular momentum
def orbital_moments(g):
    """Orbital moment L^z of every band (wave-packet self-rotation, L = (r x v - v x r)/4; Go, An, Lee, Kim,
    Nano Lett. 24, 5968 (2024)), in the eigenbasis of K at every k (hbar = 1):
        L_mu = - sum_{m != mu} eta_m Im[conj(V^x_{m mu}) V^y_{m mu}] / (eps_mu - eps_m),
    with eta_m = sign of the signed energy.  For a hole band (eta = -1) this is the moment of the physical magnon
    it represents, so that with PT the two branches carry opposite moments.  Returns an array (N, N, d).

    Degenerate bands (|eps_mu - eps_m| < g.tol, e.g. a flat band touching a dispersive one in the kagome and Lieb
    lattices): the sum runs over the bands outside the multiplet, and every band of the multiplet gets the
    multiplet average, the only gauge-invariant part (the trace of the non-Abelian moment)."""
    L = g.L; eta = np.sign(L)
    Vx, Vy = g.to_qp(g.V[0]), g.to_qp(g.V[1])
    num = np.imag(np.conj(Vx) * Vy)                                   # [m, mu]
    den = L[..., None, :] - L[..., :, None]                           # eps_mu - eps_m
    off = g.offmask                                                   # pairs outside the same multiplet
    Lmu = -np.sum(np.where(off, eta[..., :, None] * num / np.where(off, den, 1.0), 0.0), -2)
    return multiplet_average(g, Lmu)


def valley_labels(g, valley):
    """+1 for the k points closer to the valley K than to -K (modulo reciprocal vectors), -1 otherwise."""
    K = np.asarray(valley, float)
    B = np.array([g.b1, g.b2])
    G = np.array([i * B[0] + j * B[1] for i in (-2, -1, 0, 1, 2) for j in (-2, -1, 0, 1, 2)])
    k = g.k[..., None, :]
    dp = np.min(np.linalg.norm(k - K - G, axis=-1), -1)
    dm = np.min(np.linalg.norm(k + K - G, axis=-1), -1)
    return np.where(dp < dm, 1.0, -1.0)


def valley_hall(g, T, valley, orbital=False):
    """
    Magnon valley Hall coefficient (Xiao, Yao and Niu, PRL 99, 236809 (2007), for magnons: Du et al., Appl. Phys.
    Lett. 128, 152901 (2026), Eq. (7)): the thermal Hall coefficient of the half of the zone around the valley K
    minus that around -K,
        kappa_v = -T sum_{n, k} s(k) c2(rho_n) Omega_n(k) / (N A),   s = +1 near K, -1 near -K,
    same sign and units as the thermal Hall kappa_xy (k_B = hbar = 1, per unit cell area: multiply by the cell area
    for the per-cell convention of the bulk tables).  With time reversal kappa_xy = 0 but kappa_v survives.
    orbital=True: the magnon orbital Hall coefficient, Omega_n -> Omega_n L_n (orbital moment, orbital_moments),
    Eq. (9); with time reversal it is even in k and needs no valley weight (s = 1).
    Returns dict(valley=..., total=...) (total: the ordinary kappa_xy, or the orbital Hall coefficient)."""
    from ..engines.kinetic import band_curvature, _c2
    from ..engines.statistics import bose
    Om = band_curvature(g)
    s, r = np.sign(g.L), bose(np.abs(g.L), T)
    w = -T * s * _c2(r) * Om
    if orbital:
        w = w * orbital_moments(g)
    lab = valley_labels(g, valley)[..., None]
    f = g.meas * g.nambu
    return dict(valley=float(np.sum(lab * w)) * f, total=float(np.sum(w)) * f)


def multiplet_average(g, X):
    """Replace a band-resolved quantity X[..., mu] by its average over each degenerate multiplet
    (bands with |eps_mu - eps_nu| < g.tol).  Leaves non-degenerate bands unchanged."""
    same = (~g.offmask).astype(float)                                 # [mu, nu] = 1 inside a multiplet
    return np.einsum("...mn,...n->...m", same, X) / np.sum(same, -1)


def berry_curvature(g):
    """Berry curvature Omega^xy of every band (eigenbasis of K, same convention as responses.geometry),
    multiplet-averaged where bands are degenerate.  Returns an array (N, N, d)."""
    _, Om, _ = R.geometry(g)
    return multiplet_average(g, np.sum(Om, -1))


def chern_numbers(g):
    """Chern number of every band, C_mu = (1/2 pi) int_BZ Omega_mu d^2k, in the band order of g.L: increasing
    energy for a ferromagnet (metric = identity); particles first, by decreasing signed energy, otherwise.  Integers only for bands isolated from the others on the whole zone; check
    g.n_degenerate_pairs == 0 (and a fine enough grid) before reading them as topological invariants."""
    Om = berry_curvature(g)
    return np.sum(Om, axis=(0, 1)) * g.dA / (2 * np.pi)


def chern_numbers_fhs(g):
    """Chern number of every band by the lattice (link-variable) method of Fukui, Hatsugai and Suzuki,
    J. Phys. Soc. Jpn. 74, 1674 (2005), with the metric eta in the overlaps (para-unitary eigenvectors).
    Integers on any grid that resolves the gaps (no convergence in N is needed); meaningful for bands isolated
    from the others.  Same band order as chern_numbers.  Needs a 2D grid (N1, N2 > 1)."""
    eta = np.diag(g.eta)
    u = g.T                                                       # (N1, N2, d, d): columns are the bands
    # lattice gauge, H(k) = sum_R H(R) e^{ik.R} is periodic: u(k + b) = u(k) up to a phase per band, which the
    # link variables absorb (no intracell-position factor here; it would add a spurious twist)
    u1 = np.roll(u, -1, axis=0)
    u2 = np.roll(u, -1, axis=1)
    link = lambda a, b: np.einsum("...in,i,...in->...n", np.conj(a), eta, b)
    U1, U2 = link(u, u1), link(u, u2)
    F = np.angle(U1 * np.roll(U2, -1, axis=0) * np.conj(np.roll(U1, -1, axis=1)) * np.conj(U2))
    return -np.sum(F, axis=(0, 1)) / (2 * np.pi)                # sign: that of the Kubo curvature (chern_numbers)


def _unit_columns(g, bands):
    """Eigenvectors of the selected bands in the lattice gauge (H(k) = sum_R H(R) e^{ik.R}, periodic in k), normalized
    with the metric: |u^dag eta u| = 1 (Colpa columns carry T^dag eta T = diag(1/L))."""
    u = g.T[..., :, list(bands)]
    nrm = np.abs(np.einsum("...in,i,...in->...n", np.conj(u), np.diag(g.eta), u))
    return u / np.sqrt(nrm)[..., None, :]


def occupied_bands(g, tol=0.0):
    """Indices of the bands that lie below the chemical potential on the whole grid (fermions: an insulator)."""
    below = np.all(g.L < -tol, axis=tuple(range(g.L.ndim - 1)))
    if np.any(np.any(g.L < -tol, axis=tuple(range(g.L.ndim - 1))) & ~below):
        raise ValueError("a band crosses the chemical potential: the occupied bands are not isolated (a metal)")
    return list(np.nonzero(below)[0])


def wilson_loop(g, bands, direction=0):
    """
    Wilson loop of a group of bands along the reciprocal vector b_direction, for every k on the other axis of the grid:
        W(k_perp) = prod_j  u(k_j)^dag eta e^{-i dk.r} u(k_{j+1}),   k_j = k_perp + (j / N) b_direction,
    with u in the lattice gauge (periodic, u(k + b) = u(k)) and the factor e^{-i dk.r} that turns it into the
    position-including gauge: the phases are the physical ones (intracell positions included).  Its eigenvalues
    e^{-i gamma_n} give the hybrid Wannier centres x_n = gamma_n / 2 pi (mod 1, units of the lattice vector a_direction;
    gamma_n are Berry phases, gamma = oint i<u|d_k u> dk).  The group must be separated by a gap from the other bands.
    Returns dict(k_perp: fractional coordinate along the other reciprocal vector, centres: (N_perp, n) sorted in [0, 1)).
    (Wilczek and Zee, PRL 52, 2111 (1984); Yu, Qi, Bernevig, Fang and Dai, PRB 84, 075119 (2011).)"""
    return _wilson(g, _unit_columns(g, list(bands)), direction)


def _wilson(g, u, direction):
    """Hybrid Wannier centres of the subspace spanned by the columns of u (..., d, n), metric-normalized."""
    nb = u.shape[-1]
    if direction == 1:
        u = np.swapaxes(u, 0, 1)
    Na, Np = u.shape[0], u.shape[1]
    b = g.b1 if direction == 0 else g.b2
    D = np.exp(-1j * (g.rhat @ b) / Na)                           # e^{-i dk.r}, dk = b / N
    eta = np.diag(g.eta) * D
    centres = np.zeros((Np, nb))
    for p in range(Np):
        W = np.eye(nb, dtype=complex)
        for j in range(Na):
            M = np.einsum("in,i,im->nm", np.conj(u[j, p]), eta, u[(j + 1) % Na, p])
            Uu, _, Vh = np.linalg.svd(M)                             # unitary part: removes the finite-step norm loss
            W = W @ (Uu @ Vh)
        gam = -np.angle(np.linalg.eigvals(W))                         # Berry phases
        centres[p] = np.sort(np.mod(gam / (2 * np.pi), 1.0))
    shift = g.shift if (g.N2 if direction == 0 else g.N1) > 1 else 0.0
    return dict(k_perp=(np.arange(Np) + shift) / Np, centres=centres)


def polarization_by_charge(g, charge, bands=None, direction=0, per_sector=None):
    """
    Polarization of the filled bands resolved by a conserved charge of the model (e.g. S^z), the spin-resolved Berry
    phases P_up, P_down of Saez, Castro, Allende and Nunez, PRL 131, 226801 (2023), Eq. (3):  the filled subspace is
    projected on each eigenvalue s of the (diagonal) charge, P_s is its polarization (mod 1), and
        P_charge = sum_s P_s,   P_charge-weighted = sum_s s P_s  (e.g. the spin dipole, units of the charge).
    Needs the charge to commute with H (sectors that do not mix); bands default to the filled ones (fermions).
    per_sector = n: instead, the n lowest bands of every sector (H diagonalized block by block), e.g. the lowest band
    of each spin when the two spin species overlap in energy (no common gap).
    Returns dict(sectors: {s: P_s}, total: sum_s P_s, weighted: sum_s s P_s, filled: {s: number of filled bands})."""
    Cm = np.asarray(g.model.species.charges[charge])
    if np.max(np.abs(Cm - np.diag(np.diag(Cm)))) > 1e-12:
        raise ValueError(f"polarization_by_charge: {charge!r} must be diagonal in the orbital basis")
    Cq = np.real(np.diag(Cm))
    if per_sector is None:
        u = _unit_columns(g, occupied_bands(g) if bands is None else list(bands))
    out = dict(sectors={}, filled={})
    for s in np.unique(np.round(Cq, 12)):
        Pr = np.abs(Cq - s) < 1e-9
        if per_sector is not None:
            if not g.herm:
                raise ValueError("polarization_by_charge: per_sector needs a Hermitian (fermion) model")
            Hs = g.K[..., Pr, :][..., :, Pr]
            if np.any(~Pr) and np.max(np.abs(g.K[..., Pr, :][..., :, ~Pr])) > 1e-9:
                raise ValueError(f"polarization_by_charge: {charge!r} is not conserved")
            n = int(per_sector)
            Uu = np.zeros(g.K.shape[:-1] + (n,), complex)
            E, V = np.linalg.eigh(Hs)
            if n < E.shape[-1] and np.min(E[..., n] - E[..., n - 1]) < 1e-6:
                raise ValueError(f"polarization_by_charge: the {n} lowest bands of sector {s:g} touch the next one")
            Uu[..., Pr, :] = V[..., :n]
        else:
            us = np.where(Pr[:, None], u, 0.0)
            Uu, sv, _ = np.linalg.svd(us, full_matrices=False)
            nk = np.rint(np.sum(sv ** 2, -1)).astype(int)      # filled bands in the sector, at every k
            if np.any(nk != nk.flat[0]) or np.max(np.abs(sv ** 2 - np.rint(sv ** 2))) > 1e-6:
                raise ValueError(f"polarization_by_charge: {charge!r} does not split the filled bands (not conserved)")
            n = int(nk.flat[0])
        if n == 0:
            out["sectors"][float(s)], out["filled"][float(s)] = 0.0, 0
            continue
        c = _wilson(g, Uu[..., :n], direction)["centres"]
        tot = np.mod(np.sum(c, axis=1), 1.0)
        P = float(np.mod(np.mean(np.unwrap(2 * np.pi * tot)) / (2 * np.pi), 1.0))
        out["sectors"][float(s)], out["filled"][float(s)] = (P if P <= 0.5 else P - 1.0), n
    out["total"] = float(sum(out["sectors"].values()))
    out["weighted"] = float(sum(s * P for s, P in out["sectors"].items()))
    return out


def zak_phase(g, bands, direction=0):
    """Total Berry (Zak) phase of a group of bands along b_direction, gamma(k_perp) in (-pi, pi], from the Wilson loop
    (the sum of the band phases is gauge invariant mod 2 pi).  1D models: use a grid (N, 1)."""
    c = wilson_loop(g, bands, direction)["centres"]
    tot = np.mod(np.sum(c, axis=1), 1.0)
    return np.where(tot > 0.5, tot - 1.0, tot) * 2 * np.pi


def polarization(g, bands, direction=0):
    """Polarization of a group of bands along a_direction (units of the charge per band times the lattice vector,
    defined mod 1): the k_perp average of the Zak phase / 2 pi, unwrapped along k_perp.  'winding' is the number of
    times the Zak phase winds across the zone (the Chern number of the group, up to sign): with winding != 0 the
    polarization is not defined.  Fukui-Hatsugai-type consistency: P is gauge independent."""
    gam = zak_phase(g, bands, direction)
    un = np.unwrap(gam)
    winding = int(np.round((un[-1] - un[0] + (np.angle(np.exp(1j * (gam[0] - gam[-1]))))) / (2 * np.pi))) \
        if len(gam) > 1 else 0
    P = np.mod(np.mean(un) / (2 * np.pi), 1.0)
    return dict(P=float(P if P <= 0.5 else P - 1.0), winding=winding, zak=gam)


def thouless_pump(grids, bands=None, direction=0):
    """
    Adiabatic (Thouless) pump: charge transported along a_direction in one slow cycle of the Hamiltonian,
        Q = P(end of the cycle) - P(start),   P(phi) followed continuously (Thouless, PRB 27, 6083 (1983)),
    in units of the charge of the band group (times the number of k_perp lines averaged: P is per cell).  Q is the
    Chern number of the group on the (phi, k) torus, an integer when the group stays gapped along the cycle.
    grids : QKTGrid for each step phi_j = 2 pi j / M of the cycle (j = 0 .. M-1; the cycle closes on grids[0])
    bands : band group (default: the filled bands of each grid, fermions)
    Returns dict(P: (M + 1,) polarization unwrapped along the cycle, Q: float)."""
    P = []
    for g in grids:
        b = occupied_bands(g) if bands is None else bands
        P.append(polarization(g, b, direction)["P"])
    P = np.asarray(P + [P[0]])
    steps = np.diff(P)
    steps = steps - np.round(steps)                     # P is defined mod 1: smallest step between neighbours
    Pu = P[0] + np.r_[0.0, np.cumsum(steps)]
    return dict(P=Pu, Q=float(Pu[-1] - Pu[0]))


def phonon_angular_momentum(g, T=None):
    """
    Phonon angular momentum (Zhang and Niu, PRL 112, 085503 (2014)), units of hbar:
        l_n(k) = eps_n^dag Lz eps_n,   Lz = sum_i (q_x pi_y - q_y pi_x)_i  (in-plane displacements of every site),
    with eps_n the para-unitary eigenvector of band n (eps^dag eta eps = 1), i.e. the angular momentum carried by one
    phonon of band n at k.  Time reversal gives l_n(-k) = -l_n(k).  With T: the equilibrium angular momentum per cell,
        J = (1/N) sum_{k n} l_n(k) [n_B(w_n(k)) + 1/2] = J_thermal + J_zero_point,
    nonzero only when time reversal is broken (e.g. the Raman term).
    Returns dict(l: (..., n_bands), and with T: J, J_thermal, J_zero_point)."""
    Lz = g.model.get("angular_momentum")
    if Lz is None:
        raise ValueError("phonon angular momentum: needs a phonon model with in-plane displacements ('xy' or 'xyz')")
    npart = g.d // 2
    u = _unit_columns(g, range(npart))
    l = np.real(np.einsum("...in,ij,...jn->...n", np.conj(u), Lz, u))
    out = dict(l=l)
    if T is not None:
        w = g.L[..., :npart]
        nb = 1.0 / np.expm1(w / T)
        out.update(J_thermal=float(np.mean(np.sum(l * nb, -1))),
                   J_zero_point=float(np.mean(np.sum(l, -1)) * 0.5))
        out["J"] = out["J_thermal"] + out["J_zero_point"]
    return out


def orbital_response(g, T, h=None):
    """
    Orbital angular momentum carried by the magnons (Boltzmann level: the occupations of each band, as the Drude
    terms of the heat and spin currents), per cell:
      drude2[c, a, b]  : Drude coefficient of the orbital current, j^L_c = -tau^2 drude2_{c;ab} d_aT d_bT
                         (same sign convention as kappa^(2));
      polarization[branch][a] : change of the orbital moment of each branch per tau d_aT,
                         dL_branch = polarization[branch][a] tau d_aT; branch 'eta+' (particle bands) and 'eta-'
                         (hole bands, i.e. the magnons of the other sublattice); their sum is the net moment.
    """
    from ..engines import kinetic as E
    h = 1e-3 * T if h is None else h
    Lmu = orbital_moments(g); L = g.L; A = g.cell_area
    v = [np.real(np.diagonal(g.to_qp(g.V[a]), axis1=-2, axis2=-1)) for a in (0, 1)]
    d1 = (E.w_occ(L, T + h) - E.w_occ(L, T - h)) / (2 * h)
    d2 = (E.w_occ(L, T + h) - 2 * E.w_occ(L, T) + E.w_occ(L, T - h)) / h ** 2
    S = lambda X: float(np.sum(X)) * g.meas * g.nambu * A
    drude2 = np.zeros((2, 2, 2))
    for c, a, b in itertools.product((0, 1), repeat=3):
        drude2[c, a, b] = -S(Lmu * v[c] * v[a] * v[b] * d2)
    eta = np.sign(L)
    pol = {br: [S(np.where(eta == sgn, -Lmu * v[a] * d1, 0.0)) for a in (0, 1)]
           for br, sgn in (("eta+", 1.0), ("eta-", -1.0))}
    return dict(drude2=drude2, polarization=pol)


# ------------------------------------------------------------------ finite relaxation time, no expansion
def second_order_exact(g, T, tau, observable="heat", transport=True):
    """Second-order coefficient kappa_{c;ab}(tau) of the statistical drive at finite tau (all powers of tau),
    per cell, as an array [c, a, b].  transport=True adds the current of the local equilibrium."""
    sg = R._sign(observable); A = g.cell_area
    out = np.zeros((2, 2, 2))
    dirs = {"x": (1.0, 0.0), "y": (0.0, 1.0), "s": (1.0, 1.0)}
    rho2 = {k: g.realgrad_exact(T, np.array(v), tau)[1] for k, v in dirs.items()}
    for c in (0, 1):
        cur = {k: g.current(rho2[k], c, observable) for k in dirs}
        xx, yy = cur["x"], cur["y"]; xy = 0.5 * (cur["s"] - xx - yy)
        out[c] = -A * sg * np.array([[xx, xy], [xy, yy]])
    if transport:
        out += -A * sg * R.moyal_tensor(g, T, observable)
    return out


# ------------------------------------------------------------------ gradient expansion of the local current
def _midpoint_weighted(g, X, a, power, intracell):
    """Bloch matrix with elements X_ij(R) multiplied by Delta_ij(R)^power, Delta = d_ij,a / 2 (+ dr_i,a if intracell),
    d_ij = R + r_j - r_i, dr_i = r_i - (cell centre): the displacement, along a, of the midpoint of the pair from the
    reference point of the cell (intracell = False: from the site i itself, the symmetric/Weyl density).
    X is given on the grid; its R components are obtained by FFT (exact for short-range operators)."""
    N, lat = g.N, g.lattice
    if g.N1 != g.N2:
        raise ValueError("gradient_expansion needs a square k grid")
    XR = np.fft.fft2(X, axes=(0, 1)) / N ** 2
    n = np.fft.fftfreq(N, 1.0 / N)
    n1, n2 = np.meshgrid(n, n, indexing="ij")
    Ra = n1 * lat.a1[a] + n2 * lat.a2[a]
    ra = g.rhat[:, a]
    D = 0.5 * (Ra[:, :, None, None] + ra[None, None, None, :] - ra[None, None, :, None])
    if intracell:
        nsite = g.d // 2 if g.model.get("bdg", False) else g.d
        D = D + (ra - ra[:nsite].mean())[None, None, :, None]
    # undo the phase convention of the grid (k = u b1 + v b2 with u = (m + shift)/N)
    if g.shift:
        raise ValueError("gradient_expansion needs an unshifted k grid")
    return np.fft.ifft2(XR * D ** power, axes=(0, 1)) * N ** 2


def gradient_expansion(g, T, tau, comp=(0, 1), observable="heat", convention="site"):
    """
    Local current along c for a temperature profile T(r) varying along a, to second order in gradients and exact in
    tau (comp = (c, a)):
        j_c = sigma T' + mu T'' + kappa T'^2,     T' = d_a T,  T'' = d_a^2 T     (per cell, sign of kappa^(n):
                                                                                   returned as -A x current coefficient)
    from the Wigner (Moyal) expansion of the kinetic equation with relaxation to the Weyl local equilibrium
    N0(k; T(r)):  N1 = L^-1[-(1/2){V_a, N0'}] T',  N2 = L^-1[-(1/2){V_a, d_r N1} + (i/8)[W_aa, d_r^2 N0]],  L = i[K, .] + 1/tau.
    The local current density depends on how the current of a pair of sites is assigned to a point:
      convention = "weyl": to the midpoint of the pair (symmetric density; second_order_exact uses this one);
      convention = "site": to the site of its first index, at its own temperature (the ribbons, tori and flakes of
                           realspace.py), which adds the intracell multipoles of the site-resolved currents.
    The two differ by total derivatives (curls): net currents through a cross-section and divergences agree.
    Returns dict(sigma, mu, kappa) and, for convention 'site', also the Weyl values ('weyl_*').
    """
    c, a = comp
    sg = R._sign(observable); A = g.cell_area
    e = np.eye(2)[a]
    d1, d2 = g._dT_N0(T)
    rho1 = g.solve_exact(g._drift(d1, e), 1, tau)                       # N1 per T'
    rho1p = g.solve_exact(g._drift(d2, e), 1, tau)                      # d_T N1 per T'
    _, rho2 = g.realgrad_exact(T, e, tau)                               # N2 per T'^2
    rho2pp = g.solve_exact(g._drift(rho1, e) + g._moyal2(d1, e), 1, tau)   # N2 per T''
    j = 0.5 * (g.K @ g.V[c] + g.V[c] @ g.K) if observable == "heat" else 0.5 * (g.Q @ g.V[c] + g.V[c] @ g.Q)
    tr = lambda X, Y: float(np.real(np.sum(np.trace(X @ Y, axis1=-2, axis2=-1)))) * g.meas * g.nambu
    out = {}
    for conv, intra in (("weyl", False), ("site", True)):
        if conv == "site" and convention == "weyl":
            continue
        j1 = _midpoint_weighted(g, j, a, 1, intra)
        j2 = _midpoint_weighted(g, j, a, 2, intra)
        sig = tr(j, rho1) + tr(j1, d1)
        kap = tr(j, rho2) + tr(j1, rho1p) + 0.5 * tr(j2, d2)
        mu = tr(j, rho2pp) + tr(j1, rho1) + 0.5 * tr(j2, d1)
        vals = dict(sigma=-A * sg * sig, mu=-A * sg * mu, kappa=-A * sg * kap)
        if conv == convention:
            out.update(vals)
        else:
            out.update({f"weyl_{k}": v for k, v in vals.items()})
    return out


# ------------------------------------------------------------------ net current of a strip: interior + edges
def ribbon_edge_decomposition(rib, T, tau, order=2, observable="heat", Nkx=60, h=1e-3):
    """
    Net current along x of a ribbon with the linear profile T = T0 + g y, at order g^n (n = order = 1 or 2), split
    into the interior and the edges, per cell and per g^n (sign of kappa^(n), as the ribbon centre):

        net       : (1/W) int j dy at this width
        interior  : value at y = 0 of the linear fit over the central half (the bulk coefficient, site convention)
        edge_top, edge_bottom : excess currents of the edge layers over that fit, integrated across them
        limit     : interior + (1/2) d/dT [J_{n-1}^top - J_{n-1}^bottom],  J_{n-1} = edge excess currents of order n-1

    'limit' is the net current per width for W -> infinity.  In a homogeneous medium the order-n current is a total
    derivative, j^(n) = d_y Pi^(n) with Pi local (Pi^(1) = S(T), Pi^(2) = mu(T) T'); integrating across the strip,
    the bulk gives the interior coefficient times W, and since the two edges sit at T0 +- g W/2, their order-(n-1)
    currents contribute at order g^n a term proportional to W.  For n = 1 these are equilibrium currents, -M(T) for
    any edge (Qin-Niu-Shi); for n = 2 they are the non-equilibrium response of the edges to grad T, which depends
    on the edge structure.
    """
    if order not in (1, 2):
        raise ValueError("order must be 1 or 2")
    sg = R._sign(observable); A = rib.lat.cell_area; a2y = rib.lat.a2[1]

    def prof(TT):
        y, rows, _ = realspace.ribbon_profile(rib, TT, tau, Nkx=Nkx, kind=observable)
        return y, -A * sg * rows

    y, rows = prof(T)
    sel = np.abs(y) < 0.25 * y.max()

    def split(r):
        b, a = np.polyfit(y[sel], r[sel], 1)
        ex = (r - (a + b * y)) * a2y
        return a, ex[y > 0].sum(), ex[y < 0].sum()

    interior, top, bottom = split(rows[order])
    (_, tp, bp), (_, tm, bm) = (split(prof(TT)[1][order - 1]) for TT in (T + h, T - h))
    limit = interior + 0.5 * ((tp - tm) - (bp - bm)) / (2 * h)
    return dict(net=float((rows[order] * a2y).sum() / rib.W), interior=float(interior), edge_top=float(top),
                edge_bottom=float(bottom), limit=float(limit))


def edge_coefficient_finite_q(rib, T, tau, k, cut, mu, Nkx=160):
    """
    Edge coefficient eps of the top edge (excess current along the edge per unit normal gradient, per area units as
    the bulk coefficients) from the heat deposited near that edge by the modulated profile T = T0 + g y e^{ikx}
    (realspace.ribbon_finite_q): above a cut at distance `cut` from the edge,
        Im Q / k = -(2 mu + eps) + mu k^2 (y_edge^2 - y_cut^2) / 2 + O(k^2 xi^2),
    with mu = mu_{x;xx} of the bulk (current density per area; the trigonal current -2 mu d_x d_y T of the bulk ends at
    the edge).  This is what a thermal grating with lines perpendicular to the edge measures next to it.
    Returns dict(eps, ImQ_over_k, Q).
    """
    y, q = realspace.ribbon_finite_q(rib, T, tau, k, Nkx=Nkx)
    a2y = rib.lat.a2[1]; ytop = y.max()
    sel = y > ytop - cut
    Q = q[sel].sum()
    ycut, yed = y[sel].min() - a2y / 2, ytop + a2y / 2
    eps = -Q.imag / k - 2 * mu + mu * k * k * (yed ** 2 - ycut ** 2) / 2
    return dict(eps=float(eps), ImQ_over_k=float(Q.imag / k), Q=complex(Q))


# ------------------------------------------------------------------ physical units
def physical_currents(kappa2, kappa1, kappa0, kappa_lin, T, cell_area, energy_meV, length_A, tau_ps, gradT_K_per_um,
                      phonon_sheet_conductance=None, observable="heat"):
    """
    Currents per unit width for a gradient |grad T| (K/um) along the drive direction and a relaxation time (ps):
    heat in W/m; spin (observable='spin', counted in units of hbar) in J/m, i.e. hbar times magnons per s and m.
      kappa2, kappa1, kappa0 : second-order coefficients (per cell, code units) of the chosen component
      kappa_lin              : linear longitudinal coefficient per tau (kappa_xx / tau, per cell, code units)
      energy_meV             : the code's energy unit in meV;  length_A : the code's length unit in Angstrom
    Returns dict with j2 (total), j2_drude, j2_intrinsic, j1 (linear), ratio j2/j1, and, if a phonon sheet
    conductance (W/K) is given, c = |j2| / (|grad T|^2 (K_mag + K_ph)) in m/K (transverse temperature difference
    |dT_perp| = c (dT_par)^2 W / L^2).
    """
    E0 = energy_meV * MEV; a = length_A * 1e-10
    t = tau_ps * 1e-12 * E0 / HBAR                     # tau in code units
    dT = KB * gradT_K_per_um * 1e6 * a / E0            # gradient in code units (energy / length)
    jW = E0 ** 2 / (HBAR * a) if observable == "heat" else E0 / a   # code current density unit -> W/m or J/m
    dens = lambda k: k / cell_area                     # per cell -> density
    j2d = -dens(kappa2) * t ** 2 * dT ** 2 * jW
    j2i = -dens(kappa0) * dT ** 2 * jW
    j2 = -dens(t ** 2 * kappa2 + t * kappa1 + kappa0) * dT ** 2 * jW
    j1 = -dens(kappa_lin) * t * dT * jW
    out = dict(j2=j2, j2_drude=j2d, j2_intrinsic=j2i, j1=j1, ratio=abs(j2 / j1) if j1 else float("nan"))
    if phonon_sheet_conductance is not None and observable == "heat":
        g_SI = gradT_K_per_um * 1e6
        K_mag = abs(j1) / g_SI                          # magnon sheet conductance, W/K
        out["c_m_per_K"] = abs(j2) / (g_SI ** 2 * (K_mag + phonon_sheet_conductance))
    return out


def temperature_to_code(T_K, energy_meV):
    """Temperature in kelvin -> code energy units."""
    return T_K * KB / (energy_meV * MEV)          # (also qinetic.units.temperature_to_code)


# ------------------------------------------------------------------ finite samples
def ribbon_magnetization(yrow, equilibrium_rows, cell_area, a2y, observable="heat"):
    """Equilibrium magnetization profile across a ribbon from its equilibrium current, M(y) = int^y j_x dy'
    (j_x = d_y M), per cell and in the sign convention of responses.magnetization.  Returns M(y) and the
    value at the centre (the bulk magnetization when the ribbon is wide)."""
    sg = R._sign(observable)
    M = sg * cell_area * np.cumsum(equilibrium_rows) * a2y
    mid = len(M) // 2
    return M, float(M[mid])


def torus_coefficients(y, rows2, q, cell_area, observable="heat"):
    """
    From the second-order current of a closed ribbon with T = T0 + (g/q) sin(q y) (realspace.torus_profile):
    j = a (d_yT)^2 + b' dT d_y^2T has mean (a - b')/2 and cos(2 q y) harmonic (a + b')/2.
    Returns dict mean (the net current, per g^2) and local (a, the local coefficient), per cell in the sign convention
    of responses.py: compare 'local' with sum_n tau^n kappa^(n)_{x;yy}; 'mean' vanishes (a total derivative).
    """
    sg = R._sign(observable)
    M = np.stack([np.ones_like(y), np.cos(2 * q * y), np.sin(2 * q * y)], 1)
    m, h, _ = np.linalg.lstsq(M, rows2, rcond=None)[0]
    conv = lambda v: -cell_area * sg * v
    return dict(mean=conv(m), local=conv(m + h))


def plateau_profile(y, width, fade=0.25):
    """Temperature profile s(y) whose slope is 1 in the central (1 - 2 fade) of the sample and fades smoothly
    (cos^2) to 0 at the edges: T = T0 + g s(y).  y measured from the centre, width = full width."""
    half = 0.5 * width; core = half * (1 - 2 * fade)
    yy = np.linspace(-half, half, 4001)
    slope = np.where(np.abs(yy) <= core, 1.0,
                     np.where(np.abs(yy) < half, np.cos(0.5 * np.pi * (np.abs(yy) - core) / (half - core)) ** 2, 0.0))
    s = np.concatenate([[0.0], np.cumsum(0.5 * (slope[1:] + slope[:-1]) * np.diff(yy))])
    s -= np.interp(0.0, yy, s)
    return np.interp(y, yy, s)


def flake_cut_current(fl, steady, axis=0, position=None):
    """Net spin (magnon-number) current through a straight cut of a flake, per order in g: the sum of the bond
    currents that cross the line r_axis = position (default: the centre).  Returns a list (orders 0, 1, 2)."""
    a, b = steady["bonds"][:, 0], steady["bonds"][:, 1]
    x0 = (fl.x0, fl.y0)[axis] if position is None else position
    ra, rb = fl.r[a, axis], fl.r[b, axis]
    cross = (ra < x0) & (rb >= x0)                      # bond from a (left) to b (right); J is b -> a
    return [float(-np.sum(J[cross])) for J in steady["J"]]


# ------------------------------------------------------------------ local heater
def heat_harmonics(kappa):
    """
    Harmonics of the heat deposited by a second-order coefficient kappa[c, a, b] (or mu) around a circular spot.
    Only the part S symmetric in all three indices deposits heat, -div j = -S_cab d_c d_a d_b Phi; in two dimensions it
    has four components, returned as dict:
        c3 = (S_xxx - 3 S_xyy)/4,  s3 = (3 S_xxy - S_yyy)/4      cos 3phi and sin 3phi (the trefoil and its rotation)
        c1 = 3 (S_xxx + S_xyy)/4,  s1 = 3 (S_xxy + S_yyy)/4      the dipolar d_x lap and d_y lap (open without C3)
    With C3 and the mirror M_y only c3 survives; a uniaxial strain opens c1 or s1."""
    import itertools
    k = np.asarray(kappa, float)
    S = np.zeros((2, 2, 2))
    for c, a, b in itertools.product(range(2), repeat=3):
        S[c, a, b] = np.mean([k[p] for p in set(itertools.permutations((c, a, b)))])
    xxx, xxy, xyy, yyy = S[0, 0, 0], S[0, 0, 1], S[0, 1, 1], S[1, 1, 1]
    return dict(c3=(xxx - 3 * xyy) / 4, s3=(3 * xxy - yyy) / 4, c1=3 * (xxx + xyy) / 4, s1=3 * (xxy + yyy) / 4)


def heater_radial(m, K, sigma, R, P=None, dT_peak=None, mprime=None, N=200001):
    """
    Three-fold temperature pattern of a membrane heated by a Gaussian spot (continuum, C3 and M_y):
        -K lap T + D3[Phi(T)] = p,   D3 = d_x^3 - 3 d_x d_y^2,   Phi' = m   (m = mu_{x;xx}, kappa = m'),
    with the rim r = R held at T0.  Order P:  K lap dT3 = m D3[dT1], solved for the cos 3phi harmonic with
    dT3(R) = 0 by the radial Green function; order P^2 (read at 2 Omega): source (1/2) m' D3[dT1^2].
    On a radial function D3 f(r) = cos 3phi (f''' - 3 f''/r + 3 f'/r^2).
    Give the absorbed power P or the peak heating dT_peak (any consistent units: K sheet conductance, m per sheet).
    Returns dict(r, dT1, dT3, dT3_2w (or None), P): dT3 is the amplitude of cos 3phi."""
    from scipy.special import exp1
    f0 = np.log(R ** 2 / (2 * sigma ** 2)) + np.euler_gamma + exp1(R ** 2 / (2 * sigma ** 2))
    if P is None:
        if dT_peak is None:
            raise ValueError("give P or dT_peak")
        P = dT_peak * 4 * np.pi * K / f0
    r = np.linspace(1e-4 * sigma, R, N); h = r[1] - r[0]
    dT1 = P / (4 * np.pi * K) * (np.log(R ** 2 / r ** 2) + exp1(R ** 2 / (2 * sigma ** 2)) - exp1(r ** 2 / (2 * sigma ** 2)))

    def m3(F, coef):
        f1 = np.gradient(F, h); f2 = np.gradient(f1, h); f3 = np.gradient(f2, h)
        src = coef / K * (f3 - 3 * f2 / r + 3 * f1 / r ** 2)
        I1 = np.cumsum(r ** 4 * src) * h; I2 = (np.cumsum((r ** -2 * src)[::-1]) * h)[::-1]
        g = -(1 / 6) * (r ** -3 * I1 + r ** 3 * I2)
        return g - g[-1] * (r / R) ** 3                       # dT3(R) = 0
    return dict(r=r, dT1=dT1, dT3=m3(dT1, m), dT3_2w=None if mprime is None else m3(dT1 ** 2, 0.5 * mprime), P=P)


# ------------------------------------------------------------------ superconductors: Majorana invariant
def pfaffian(A):
    """Pfaffian of an antisymmetric matrix (Parlett-Reid elimination with pivoting; Wimmer, ACM TOMS 38, 30 (2012))."""
    A = np.array(A, complex)
    n = A.shape[0]
    if n % 2:
        return 0.0
    pf = 1.0 + 0j
    for k in range(0, n - 1, 2):
        kp = k + 1 + int(np.argmax(np.abs(A[k + 1:, k])))
        if kp != k + 1:                                   # swap rows and columns k+1 <-> kp
            A[[k + 1, kp], :] = A[[kp, k + 1], :]
            A[:, [k + 1, kp]] = A[:, [kp, k + 1]]
            pf = -pf
        if A[k + 1, k] == 0:
            return 0.0
        pf *= A[k, k + 1]
        if k + 2 < n:
            tau = A[k, k + 2:] / A[k, k + 1]
            A[k + 2:, k + 2:] += np.outer(tau, A[k + 2:, k + 1]) - np.outer(A[k + 2:, k + 1], tau)
    return pf


def majorana_number(model, k_perp=0.0):
    """
    Kitaev's Z2 invariant of a superconducting wire along a1 (Kitaev, Phys. Usp. 44, 131 (2001)):
        M = sign( Pf A(0) Pf A(pi) ),   H_BdG(k) written in Majoranas, H = (i/4) gamma^T A(k) gamma,
    A real antisymmetric at the two particle-hole-invariant momenta k = 0 and k = b1/2 (k_perp: the fraction of b2,
    0 or 1/2, for a 2D model seen as a wire).  M = -1: topological, one Majorana zero mode at each end.
    Returns dict(M, pf=(Pf A(0), Pf A(pi)))."""
    if not model.extra.get("superconductor"):
        raise ValueError("majorana_number needs a superconductor (fermions with pairing)")
    lat = model.lattice
    n = model.dim // 2
    I = np.eye(n)
    V = 0.5 * np.block([[I, 1j * I], [I, -1j * I]])         # (c, c^dag) = V (gamma_1, gamma_2), c = (g1 + i g2)/2
    pf = []
    for f in (0.0, 0.5):
        k = f * lat.b1 + k_perp * lat.b2
        A = -2j * V.conj().T @ model.H(k) @ V
        if np.abs(A.imag).max() > 1e-9 or np.abs(A + A.T).max() > 1e-9:
            raise RuntimeError("the Majorana form at a particle-hole invariant momentum is not real antisymmetric")
        pf.append(float(np.real(pfaffian(A.real))))
    if min(abs(p) for p in pf) < 1e-12:
        raise ValueError("the gap closes at k = 0 or pi: the invariant is undefined")
    return dict(M=int(np.sign(pf[0] * pf[1])), pf=tuple(pf))
