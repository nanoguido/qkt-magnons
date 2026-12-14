"""
Finite geometries for BdG magnon models (metric eta): ribbons (periodic along a1, N_y cells along a2) and
rectangular flakes, solved without any gradient expansion.

Adapted from the research code of G. Saez and R. E. Troncoso (bdg_realspace.py) to a general lattice.
Requirement: a1 must point along x (ribbons and flakes are cut along x).

Collinear (reduced basis, nambu = 1) and non-collinear (full BdG, nambu = 1/2) models are treated alike: the Bloch
blocks H(R) of the model act between cells R apart in both cases, because both components of Psi_k = (a_k, a^dag_-k)
carry the same phase e^{i k.R} (so the pairing between k_x and -k_x is already inside the blocks).  In a BdG model
every site has a particle and a hole component at the same position; flake outputs are summed per physical site.

Dynamical object (as in the bulk engine):  N = <Psi Psi^dag> eta,  i dN/dt = [K, N],  K = eta H,
relaxing to the LOCAL equilibrium N_loc at rate 1/tau:
    N_qp = (N_loc)_qp / (1 + i tau (L_q - L_p))      in the eigenbasis of K  (para-unitary, Colpa).
Local equilibrium for T(r) = T0 + g s(r) (midpoint rule):
    N_loc = F0 + g F1 + g^2 F2,  F0 = diag w,  F1 = (1/2){P, X1},  F2 = (1/8)(P^2 X2 + 2 P X2 P + X2 P^2),
    P = T^-1 s T,  X_n = d_T^n w(L).
"""
import warnings
import numpy as np

from . import engine as E


def _warn_edges(model, cells, what):
    """Non-collinear models: warn when the bulk order is not a classical stationary point at the edges."""
    if not model.get("bdg", False) or "classical" not in model:
        return 0.0
    from .noncollinear import edge_torque
    t = edge_torque(model, cells)
    if t > 1e-6:
        warnings.warn(f"{what}: the bulk spin directions are not a classical stationary point at the edges (relative "
                      f"torque {t:.2g}); the edge region is only approximate (linear terms dropped), the interior is "
                      "unaffected", stacklevel=3)
    return t


# ------------------------------------------------------------------ para-unitary diagonalisation
def colpa(H, eta):
    """K = eta H = T diag(L) T^-1 with H > 0 (stable magnet).  Returns L, T, Ti."""
    Lc = np.linalg.cholesky(0.5 * (H + H.conj().T))
    C = Lc.conj().T
    Wm = (C * eta[None, :]) @ C.conj().T
    L, U = np.linalg.eigh(0.5 * (Wm + Wm.conj().T))
    T = np.linalg.solve(C, U)
    Ti = U.conj().T @ C
    return L, T, Ti


def occupations(L, T, h=None):
    """w, d_T w, d_T^2 w (analytic unless a finite-difference step h is given)."""
    if h is None:
        X1, X2 = E.w_occ_dT(L, T)
        return E.w_occ(L, T), X1, X2
    w0 = E.w_occ(L, T)
    X1 = (E.w_occ(L, T + h) - E.w_occ(L, T - h)) / (2 * h)
    X2 = (E.w_occ(L, T + h) - 2 * w0 + E.w_occ(L, T - h)) / h ** 2
    return w0, X1, X2


def local_eq(P, w0, X1, X2):
    P2 = P @ P
    return [np.diag(w0).astype(complex),
            0.5 * (P * X1[None, :] + X1[:, None] * P),
            0.125 * (P2 * X2[None, :] + 2 * (P * X2[None, :]) @ P + X2[:, None] * P2)]


def _check_collinear(model, what="this calculation"):
    if model.get("bdg", False):
        raise NotImplementedError(f"{what} is not available yet for non-collinear (BdG) models")


def _check_a1(lat):
    if abs(lat.a1[1]) > 1e-12 or lat.a1[0] <= 0:
        raise ValueError("finite geometries need a1 along +x; rotate the lattice vectors in the input file")


# ------------------------------------------------------------------ ribbon
class Ribbon:
    """Ribbon periodic along a1 (= x), N_y cells along a2.  periodic=True closes it along a2 as well (a torus,
    no edges); then the temperature profile must be periodic too (see torus_profile).
    edge_onsite = (delta, which): an extra on-site energy delta (added to H) on the edge rows (which = 'row') or on
    the outermost site of each edge ('atom'), to test how results depend on the edge structure."""

    def __init__(self, model, Ny, periodic=False, edge_onsite=None):
        lat = model["lattice"]; _check_a1(lat)
        self.lat, self.Ny, self.periodic = lat, Ny, periodic
        self.pos = np.asarray(model["pos"], float)
        self.d = np.asarray(model["metric"]).shape[0]
        self.eta1 = np.diag(np.asarray(model["metric"], float))
        self.t = model["hoppings"]
        pos = np.asarray(model["pos"])
        self.r = np.array([n2 * lat.a2 + pos[s] for n2 in range(Ny) for s in range(self.d)])
        self.M = len(self.r)
        self.eta = np.tile(self.eta1, Ny)
        self.W = Ny * lat.a2[1]
        self.y0 = 0.5 * (self.r[:, 1].max() + self.r[:, 1].min())
        self.nambu = model.get("nambu", 1.0)
        self.Q1 = np.diag(np.asarray(model["metric"], float) @ np.asarray(model["Sz"], float))
        if not periodic:                                     # a few cells along x suffice (bonds are short)
            self.edge_torque = _warn_edges(model, {(n1, n2) for n2 in range(Ny) for n1 in range(-3, 4)}, "ribbon")
        self.edge_sites, self.edge_delta = np.zeros(0, int), 0.0
        if edge_onsite is not None:
            delta, which = edge_onsite
            nsite = self.d // 2 if model.get("bdg", False) else self.d
            if which == "row":
                cells = [0, Ny - 1]
                idx = [c * self.d + s for c in cells for s in range(self.d)]
            elif which == "atom":
                lo, hi = int(np.argmin(self.r[:, 1])) % nsite, int(np.argmax(self.r[:, 1])) % nsite
                idx = [lo, (Ny - 1) * self.d + hi]
                if model.get("bdg", False):                  # the hole component of the same sites
                    idx += [lo + nsite, (Ny - 1) * self.d + hi + nsite]
            else:
                raise ValueError("edge_onsite: which must be 'row' or 'atom'")
            self.edge_sites, self.edge_delta = np.array(idx), float(delta)

    def H(self, kx):
        M, d = self.M, self.d
        H = np.zeros((M, M), complex); dH = np.zeros((M, M), complex)
        a1x = self.lat.a1[0]
        for (n1, n2), tt in self.t.items():
            for i2 in range(self.Ny):
                j2 = i2 + n2
                if self.periodic:
                    j2 %= self.Ny
                elif j2 < 0 or j2 >= self.Ny:
                    continue
                for s in range(d):
                    for sp in range(d):
                        if tt[s, sp] == 0:
                            continue
                        a, b = i2 * d + s, j2 * d + sp
                        dx = self.r[b, 0] + n1 * a1x - self.r[a, 0]          # to the image site (torus: R ~ R + Ny a2)
                        dxb = self.pos[sp, 0] - self.pos[s, 0] + n1 * a1x + n2 * self.lat.a2[0]   # the bond itself
                        ph = np.exp(1j * kx * dx)
                        H[a, b] += tt[s, sp] * ph
                        dH[a, b] += 1j * dxb * tt[s, sp] * ph                 # velocity: physical bond vector
        if self.edge_delta:
            H[self.edge_sites, self.edge_sites] += self.edge_delta
        return H, dH


def ribbon_profile(rib, T, tau, Nkx=160, s=None, kind="heat"):
    """
    Current j_x per row at orders 0, 1, 2 in g for the REAL temperature profile T = T0 + g y, or T0 + g s(y).
    s: None (linear), a function of y measured from the centre (curved profiles: the local equilibrium is the Weyl
    one, [N0(T(y_ij))]_ij at the midpoint of each pair), or an array per site (symmetric operator ordering, exact
    only for a linear profile).
    Returns yrow (Ny,), rows (3, Ny) [current density per order], I (3,) [total current through the cut / width].
    """
    smid = None
    if callable(s):
        yc = rib.r[:, 1] - rib.y0
        smid = s(0.5 * (yc[:, None] + yc[None, :]))
        y = None
    else:
        y = rib.r[:, 1] - rib.y0 if s is None else s
    Lx = rib.lat.a1[0]; d = rib.d; eta = rib.eta
    j = np.zeros((3, rib.M)); I = np.zeros(3)
    for kx in (np.arange(Nkx) + 0.5) / Nkx * 2 * np.pi / Lx:
        H, dH = rib.H(kx)
        L, Tm, Ti = colpa(H, eta)
        if smid is None:
            P = Ti @ (y[:, None] * Tm)
            F = local_eq(P, *occupations(L, T))
        else:
            w0, X1, X2 = occupations(L, T)
            site = lambda w: Tm @ (w[:, None] * Ti)
            F = [np.diag(w0).astype(complex), Ti @ (smid * site(X1)) @ Tm, 0.5 * (Ti @ (smid ** 2 * site(X2)) @ Tm)]
        den = 1.0 + 1j * tau * (L[:, None] - L[None, :])
        K = eta[:, None] * H; dK = eta[:, None] * dH
        if kind == "heat":
            J0 = 0.5 * (K @ dK + dK @ K)
        else:
            Q = np.tile(rib.Q1, rib.Ny)
            J0 = 0.5 * (Q[:, None] * dK + dK * Q[None, :])
        for n in range(3):
            Ns = Tm @ (F[n] / den) @ Ti
            loc = np.real(np.einsum("ij,ji->i", J0, Ns))
            j[n] += loc; I[n] += loc.sum()
    j *= rib.nambu / (Nkx * Lx * rib.lat.a2[1]); I *= rib.nambu / (Nkx * Lx * rib.W)
    rows = j.reshape(3, rib.Ny, d).sum(-1)
    yrow = rib.r[:, 1].reshape(rib.Ny, d).mean(-1) - rib.y0
    return yrow, rows, I


def torus_profile(model, Ny, T, tau, Nkx=120, kind="heat"):
    """
    Closed ribbon (torus, no edges): periodic along a1 and along Ny a2 (the closure shifts x by Ny a2_x), with the
    periodic temperature T(y) = T0 + g s(y), s = sin(q y)/q, q = 2 pi / (Ny a2_y), so that d_yT = g cos(q y).
    The local equilibrium is the Weyl one, rho_loc,ij = [N0(T(y_ij))]_ij with y_ij the midpoint (minimum image) of
    sites i and j; for a linear profile it equals the symmetric ordering used in ribbon_profile, for a curved one not.
    Steady state: relaxation to rho_loc at rate 1/tau, as in the ribbon.  Returns yrow (Ny,), rows (3, Ny) per
    order in g, and q; the second-order current is j = a (d_yT)^2 + b' dT d_y^2T (see analysis.torus_coefficients).
    """
    rib = Ribbon(model, Ny, periodic=True)
    d, M, eta, Lx = rib.d, rib.M, rib.eta, rib.lat.a1[0]
    a2 = np.asarray(rib.lat.a2, float); Ly = Ny * a2[1]; q = 2 * np.pi / Ly
    y = rib.r[:, 1]
    dy = y[None, :] - y[:, None]; dy -= Ly * np.round(dy / Ly)
    smid = np.sin(q * (y[:, None] + 0.5 * dy)) / q                         # s at the midpoint of each pair
    J = np.zeros((3, M))
    Qv = None if kind == "heat" else np.tile(rib.Q1, Ny)
    for kx in (np.arange(Nkx) + 0.5) / Nkx * 2 * np.pi / Lx:
        H = np.zeros((M, M), complex); dH = np.zeros((M, M), complex)
        for (n1, n2), tt in rib.t.items():
            for i2 in range(Ny):
                j2 = i2 + n2; j2w = j2 % Ny; wrap = (j2 - j2w) // Ny
                for s_ in range(d):
                    for sp in range(d):
                        if tt[s_, sp] == 0:
                            continue
                        a, b = i2 * d + s_, j2w * d + sp
                        dx = rib.r[b, 0] + wrap * Ny * a2[0] + n1 * Lx - rib.r[a, 0]     # physical bond, x
                        ph = np.exp(1j * kx * dx)
                        H[a, b] += tt[s_, sp] * ph; dH[a, b] += 1j * dx * tt[s_, sp] * ph
        L, Tm, Ti = colpa(H, eta)
        w0, X1, X2 = occupations(L, T)
        site = lambda w: Tm @ (w[:, None] * Ti)                            # diag(w) in the site basis
        F = [np.diag(w0).astype(complex), Ti @ (smid * site(X1)) @ Tm, 0.5 * (Ti @ (smid ** 2 * site(X2)) @ Tm)]
        den = 1.0 + 1j * tau * (L[:, None] - L[None, :])
        K = eta[:, None] * H; dK = eta[:, None] * dH
        J0 = 0.5 * (K @ dK + dK @ K) if Qv is None else 0.5 * (Qv[:, None] * dK + dK * Qv[None, :])
        for n in range(3):
            Ns = Tm @ (F[n] / den) @ Ti
            J[n] += np.real(np.einsum("ij,ji->i", J0, Ns))
    J *= rib.nambu / (Nkx * Lx * a2[1])
    rows = J.reshape(3, Ny, d).sum(-1)
    yrow = y.reshape(Ny, d).mean(-1)
    return yrow, rows, q


def ribbon_cross_profile(rib, T, tau, Nkx=160, s=None, kind="heat", cut_fluxes=False):
    """
    Current ACROSS the ribbon (along y, the finite direction), orders 0, 1, 2 in g, for T = T0 + g s(y)
    (s: None for linear, or a function of y from the centre; Weyl local equilibrium at pair midpoints).
    Local current density per row with the symmetrized vertex (1/2){K, D_yK}, D_yK = eta i[H, y] built from the real
    positions: the same definition as the bulk and as the current along the ribbon (ribbon_profile).
    Returns yrow (Ny,), rows (3, Ny) in engine units per g^n.  With cut_fluxes=True also the pair-current fluxes
    through the horizontal cuts between rows and their continuity errors (spin i(K_ir N_ri - N_ir K_ri), energy
    Im[(H eta H)_ir (N eta)_ri]): a check of the conservation laws; the energy flux through a cut follows a
    different, two-site definition of the energy density and differs from the local current at order tau^0.
    """
    yc = rib.r[:, 1] - rib.y0
    sf = (lambda yy: yy) if s is None else s
    smid = sf(0.5 * (yc[:, None] + yc[None, :]))
    Lx = rib.lat.a1[0]; d, Ny, eta = rib.d, rib.Ny, rib.eta
    dy = rib.r[None, :, 1] - rib.r[:, None, 1]                       # y_b - y_a
    Qv = None if kind == "heat" else np.tile(rib.Q1, Ny)
    j = np.zeros((3, rib.M))
    row = np.repeat(np.arange(Ny), d)
    below = [row <= c for c in range(Ny - 1)]
    flux = np.zeros((3, Ny - 1)); cont = np.zeros(3)
    for kx in (np.arange(Nkx) + 0.5) / Nkx * 2 * np.pi / Lx:
        H, _ = rib.H(kx)
        L, Tm, Ti = colpa(H, eta)
        w0, X1, X2 = occupations(L, T)
        site = lambda w: Tm @ (w[:, None] * Ti)
        F = [np.diag(w0).astype(complex), Ti @ (smid * site(X1)) @ Tm, 0.5 * (Ti @ (smid ** 2 * site(X2)) @ Tm)]
        den = 1.0 + 1j * tau * (L[:, None] - L[None, :])
        K = eta[:, None] * H; dKy = eta[:, None] * (1j * dy * H)
        J0 = 0.5 * (K @ dKy + dKy @ K) if Qv is None else 0.5 * (Qv[:, None] * dKy + dKy * Qv[None, :])
        HeH = H @ (eta[:, None] * H)
        for n in range(3):
            Ns = Tm @ (F[n] / den) @ Ti
            j[n] += np.real(np.einsum("ij,ji->i", J0, Ns))
            if cut_fluxes:
                if kind == "heat":
                    Jm = np.imag(HeH * (Ns * eta[None, :]).T)
                    acc = np.real(np.einsum("ij,ji->i", H, (Tm @ (F[n] * (1.0 / den - 1.0)) @ Ti) * eta[None, :]))
                else:
                    Jm = np.real(1j * (K * Ns.T - Ns * K.T))
                    acc = -np.real(np.diag(Tm @ (F[n] * (1.0 / den - 1.0)) @ Ti))
                if tau > 0:
                    cont[n] = max(cont[n], float(np.abs(Jm.sum(1) - acc / tau).max()))
                for c in range(Ny - 1):
                    flux[n, c] += -np.sum(Jm[np.ix_(below[c], ~below[c])])
    j *= rib.nambu / (Nkx * Lx * rib.lat.a2[1])
    rows = j.reshape(3, Ny, d).sum(-1)
    yrow = yc.reshape(Ny, d).mean(-1)
    if not cut_fluxes:
        return yrow, rows
    flux *= rib.nambu / (Nkx * Lx)
    ycut = 0.5 * (yrow[1:] + yrow[:-1])
    return yrow, rows, dict(ycut=ycut, flux=flux, continuity=cont)


def ribbon_force_profile(rib, T, tau, Nkx=160, s=None, relaxation="same", kind="heat"):
    """
    Heat current per row for the FORCE drive (uniform T, Luttinger potential psi = -E_T y).  relaxation 'same':
    every order relaxes at 1/tau; 'adiabatic': order n at n/tau (Varshney et al.).  Orders 1 and 2 per E_T.
    kind 'heat': current (1/2){K_psi, V_psi} with K_psi = K + (1/2){K, psi}; 'spin': (1/2){Q, V_psi}.
    Returns yrow, rows (3, Ny).
    """
    m2 = E.relaxation_rate(relaxation, 2)
    y = rib.r[:, 1] - rib.y0 if s is None else s; psi = -y
    Lx = rib.lat.a1[0]; d = rib.d; eta = rib.eta; ieta = 1.0 / tau
    j = np.zeros((3, rib.M))
    anti = lambda X, Y: 0.5 * (X @ Y + Y @ X)
    loc = lambda Jm, Nm: np.real(np.einsum("ij,ji->i", Jm, Nm))
    for kx in (np.arange(Nkx) + 0.5) / Nkx * 2 * np.pi / Lx:
        H, dH = rib.H(kx)
        L, Tm, Ti = colpa(H, eta)
        K = eta[:, None] * H; dK = eta[:, None] * dH
        KT = 0.5 * (K * psi[None, :] + psi[:, None] * K); dKT = 0.5 * (dK * psi[None, :] + psi[:, None] * dK)
        KTq = Ti @ KT @ Tm
        w0 = E.w_occ(L, T); dL = L[:, None] - L[None, :]
        N0q = np.diag(w0).astype(complex)
        N1q = (KTq @ N0q - N0q @ KTq) / (1j * ieta - dL)
        N2q = (KTq @ N1q - N1q @ KTq) / (m2 * 1j * ieta - dL)
        N0s, N1s, N2s = (Tm @ X @ Ti for X in (N0q, N1q, N2q))
        if kind == "heat":
            J0 = anti(K, dK); J1 = anti(KT, dK) + anti(K, dKT); J2 = anti(KT, dKT)
        else:
            Q = np.diag(np.tile(rib.Q1, rib.Ny)).astype(complex)
            J0 = anti(Q, dK); J1 = anti(Q, dKT); J2 = np.zeros_like(J0)
        j[1] += loc(J0, N1s) + loc(J1, N0s)
        j[2] += loc(J0, N2s) + loc(J1, N1s) + loc(J2, N0s)
    j *= rib.nambu / (Nkx * Lx * rib.lat.a2[1])
    rows = j.reshape(3, rib.Ny, d).sum(-1)
    yrow = rib.r[:, 1].reshape(rib.Ny, d).mean(-1) - rib.y0
    return yrow, rows


def _finite_q_amplitude(rib, T, tau, k, Nkx, smid):
    """Complex-linear part L_k of the response: sum over kx of the energy deposited per site, block kx -> kx + k."""
    eta, Lx = rib.eta, rib.lat.a1[0]
    de = np.zeros(rib.M, complex)
    for kx in (np.arange(Nkx) + 0.5) / Nkx * 2 * np.pi / Lx:
        H0, _ = rib.H(kx); H1, _ = rib.H(kx + k); Hm, _ = rib.H(kx + 0.5 * k)
        L0, T0m, T0i = colpa(H0, eta); L1, T1m, T1i = colpa(H1, eta); Lm, Tmm, Tmi = colpa(Hm, eta)
        X1, _ = E.w_occ_dT(Lm, T)
        F = smid * (Tmm @ (X1[:, None] * Tmi))                       # block kx -> kx + k of the local equilibrium
        Ft = T1i @ F @ T0m
        den = 1.0 + 1j * tau * (L1[:, None] - L0[None, :])
        dN = T1m @ (Ft * (1.0 / den - 1.0)) @ T0i                    # deviation from the local equilibrium
        de += np.einsum("ij,ji->i", H1, dN * eta[None, :])
    return de * rib.nambu / (Nkx * Lx) / tau


def ribbon_finite_q(rib, T, tau, k, Nkx=160, s=None):
    """
    First-order response of a ribbon to the profile T = T0 + g s(y) e^{i k x} (modulated along the ribbon).
    The perturbation couples Bloch momenta kx -> kx + k only, so every kx needs three ribbon-size diagonalizations
    (no supercell), for any k.  The local equilibrium is the Weyl one: s at the pair midpoint, d_T N0 at kx + k/2.
    The deposited energy Re[(H dN eta)_ii] is real-linear, not complex-linear, in the profile: the physical amplitude
    of e^{ikx} for a real profile is (L_k + conj(L_{-k})) / 2, which is what is returned (with complex hoppings, e.g.
    DMI, L_{-k} != conj(L_k)).
    Returns yrow (Ny,) and q (Ny,): complex amplitude (of e^{ikx}) of the heat delivered to the lattice per unit
    length along x by each row of cells, per g (energy per site, site convention).  As k -> 0 the heat deposited
    near an edge in quadrature with the profile measures the edge coefficient (analysis.edge_coefficient_finite_q).
    """
    yc = rib.r[:, 1] - rib.y0
    sf = (lambda yy: yy) if s is None else s
    smid = sf(0.5 * (yc[:, None] + yc[None, :]))
    de = 0.5 * (_finite_q_amplitude(rib, T, tau, k, Nkx, smid) + np.conj(_finite_q_amplitude(rib, T, tau, -k, Nkx, smid)))
    yrow = rib.r[:, 1].reshape(rib.Ny, rib.d).mean(-1) - rib.y0
    return yrow, de.reshape(rib.Ny, rib.d).sum(-1)


# ------------------------------------------------------------------ flake
class Flake:
    """Rectangular flake of Nx x Ny cells (straight edges along x), real-space H and metric."""

    def __init__(self, model, Nx, Ny):
        lat = model["lattice"]; _check_a1(lat)
        self.d = np.asarray(model["metric"]).shape[0]
        eta1 = np.diag(np.asarray(model["metric"], float))
        t = model["hoppings"]
        pos = np.asarray(model["pos"])
        shear = lat.a2[0] / lat.a1[0]
        cells = [(n1 - int(np.floor(n2 * shear)), n2) for n2 in range(Ny) for n1 in range(Nx)]
        idx = {c: i for i, c in enumerate(cells)}
        self.edge_torque = _warn_edges(model, set(cells), "flake")
        self.r = np.array([lat.R(*c) + pos[s] for c in cells for s in range(self.d)])
        self.eta = np.tile(eta1, len(cells))
        self.M = len(self.r); self.Nx, self.Ny = Nx, Ny
        self.nambu = model.get("nambu", 1.0)
        self.q = np.tile(np.diag(np.asarray(model["metric"], float) @ np.asarray(model["Sz"], float)), len(cells))
        # physical site of every component (BdG: particle and hole of a site share it)
        nsite = self.d // 2 if model.get("bdg", False) else self.d
        self.site = np.array([c * nsite + (s % nsite) for c in range(len(cells)) for s in range(self.d)])
        self.r_sites = np.array([lat.R(*c) + pos[s] for c in cells for s in range(nsite)])
        self.x0 = 0.5 * (self.r[:, 0].max() + self.r[:, 0].min())
        self.y0 = 0.5 * (self.r[:, 1].max() + self.r[:, 1].min())
        d = self.d

        def place(table):
            X = np.zeros((self.M, self.M), complex)
            for (n1, n2), c in idx.items():
                for (m1, m2), tt in table.items():
                    cp = (n1 + m1, n2 + m2)
                    if cp in idx:
                        X[c * d:c * d + d, idx[cp] * d:idx[cp] * d + d] += tt
            return X
        H = place(t)
        if np.abs(H - H.conj().T).max() > 1e-10:
            raise RuntimeError("flake Hamiltonian is not Hermitian")
        self.H = 0.5 * (H + H.conj().T)
        lt = model.get("light")                              # Aharonov-Casher (Meier-Loss) vertices, BdG models
        self.H1 = None if lt is None else [place(lt["H1_hop"][b]) for b in (0, 1)]
        self.H2 = None if lt is None else [[place(lt["H2_hop"][b][c]) for c in (0, 1)] for b in (0, 1)]


def flake_steady(fl, T, tau, axis=1, h=None, cut_axis=None, profile=None):
    """
    Steady state at orders 0, 1, 2 in g for T = T0 + g (r_axis - r0), or T = T0 + g s(r) with profile = s, a function
    of the positions (array (..., 2), measured from the flake centre), e.g. a local heater.  For a profile the local
    equilibrium is the Weyl one, [N0(T(r_ij))]_ij at the midpoint r_ij of each pair (as for the torus).
    In the steady state the energy delivered to the bath at site i per unit time is de_i / tau (= the net energy
    current flowing into i): with a profile, de / tau of order 2 is the map of heat sources of the nonlinear current.
    Returns spin accumulation ds and energy accumulation de per physical site (positions fl.r_sites), bond spin
    currents J (b -> a, between components, positions fl.r), coarse spin-current density j per site and the
    continuity errors (spin: cont_err, energy: cont_err_energy).
    cut_axis = 0 or 1: also the net spin and energy (heat) currents through the straight line through the centre
    perpendicular to that axis, from the side r_cut < centre to the other ('cut_spin', 'cut_heat', per order).
    The energy current between sites i and r is J^E_{r->i} = Im[(H eta H)_{ir} (N eta)_{ri}] (it joins sites up to
    two bonds apart).  Spin: every component carries the charge -q_a, q = diag(eta S^z) (q = -1 in the reduced basis).
    For a non-collinear order the spin accumulation ds = delta <S_i . spin_axis> = -(n_i . axis) delta <a^dag_i a_i>
    is still defined, but S^z is not conserved: the spin bond currents (J, j, cut_spin, cont_err) are nan.
    """
    L, Tm, Ti = colpa(fl.H, fl.eta)
    if profile is None:
        P = Ti @ ((fl.r[:, axis] - (fl.x0, fl.y0)[axis])[:, None] * Tm)
        F = local_eq(P, *occupations(L, T, h)); del P
    else:
        rc = fl.r - np.array([fl.x0, fl.y0])
        smid = profile(0.5 * (rc[:, None, :] + rc[None, :, :]))           # s at the midpoint of every pair
        w0, X1, X2 = occupations(L, T, h)
        site = lambda w: Tm @ (w[:, None] * Ti)                            # diag(w) in the site basis
        F = [np.diag(w0).astype(complex), Ti @ (smid * site(X1)) @ Tm, 0.5 * (Ti @ (smid ** 2 * site(X2)) @ Tm)]
        del smid
    den = 1.0 + 1j * tau * (L[:, None] - L[None, :])
    K = fl.eta[:, None] * fl.H
    nb = fl.nambu
    Qd = fl.q
    conserved = np.abs(Qd[:, None] * K - K * Qd[None, :]).max() < 1e-10 * max(1.0, np.abs(K).max())
    nz = np.argwhere(np.abs(fl.H) > 1e-12); nz = nz[nz[:, 0] != nz[:, 1]]
    a, b = nz[:, 0], nz[:, 1]; dr = fl.r[b] - fl.r[a]
    out = dict(ds=[], de=[], J=[], j=[], cont_err=[], cont_err_energy=[], bonds=nz, cut_spin=[], cut_heat=[])
    HeH = fl.H @ (fl.eta[:, None] * fl.H)
    nsite = len(fl.r_sites)
    per_site = lambda v: np.bincount(fl.site, weights=v, minlength=nsite)
    if cut_axis is not None:
        left = fl.r[:, cut_axis] < (fl.x0, fl.y0)[cut_axis]
    nan = float("nan")
    for n in range(3):
        Ns = Tm @ (F[n] / den) @ Ti
        dN = Tm @ (F[n] * (1.0 / den - 1.0)) @ Ti
        de = nb * np.real(np.einsum("ij,ji->i", fl.H, dN * fl.eta[None, :]))
        JE = nb * np.imag(HeH * (Ns * fl.eta[None, :]).T)           # JE[i, r]: energy flowing r -> i
        out["de"].append(per_site(de))
        out["cont_err_energy"].append(float(np.abs(JE.sum(1) - de / tau).max()))
        ds = Qd * nb * np.real(np.diag(dN))                         # delta <S_i . spin_axis>, always defined
        out["ds"].append(per_site(ds))
        if conserved:
            Jab = -Qd[a] * nb * np.real(1j * (K[a, b] * Ns[b, a] - Ns[a, b] * K[b, a]))
            jvec = np.zeros((fl.M, 2)); np.add.at(jvec, a, -0.5 * Jab[:, None] * dr)
            cont = np.zeros(fl.M); np.add.at(cont, a, Jab)
            out["cont_err"].append(float(np.abs(cont - ds / tau).max()))
            out["J"].append(Jab)
            out["j"].append(np.stack([per_site(jvec[:, 0]), per_site(jvec[:, 1])], -1))
        else:
            out["cont_err"].append(nan); out["J"].append(np.full(len(a), nan))
            out["j"].append(np.full((nsite, 2), nan))
        if cut_axis is not None:
            out["cut_heat"].append(float(-np.sum(JE[np.ix_(left, ~left)])))
            if conserved:
                Jsp = -Qd[:, None] * nb * np.real(1j * (K * Ns.T - Ns * K.T))   # Jsp[i, r]: spin flowing r -> i
                out["cut_spin"].append(float(-np.sum(Jsp[np.ix_(left, ~left)])))
            else:
                out["cut_spin"].append(nan)
    return out


def flake_light(fl, omega, pol, T, gamma=0.05, tol=1e-9, envelope=None):
    """
    DC second-order response to light in the flake (uniform T); same equations as engine.photocurrent in real space.
    Coupling: Aharonov-Casher phase on every bond.  Collinear (reduced) models: K_ij -> K_ij e^{i A.d_ij}.  BdG models:
    the Meier-Loss rotation of the bond exchange (noncollinear.py), K(A) = K + A_b K1_b + (1/2) A_b A_c K2_bc.
    Returns spin accumulation ds (per physical site), bond spin currents J, coarse density j, bonds and the continuity
    error (spin currents nan when S^z is not conserved).
    envelope: optional function a(r) for non-uniform illumination (evaluated at bond midpoints).
    """
    pol = np.asarray(pol, complex); pol = pol / np.linalg.norm(pol)
    L, Tm, Ti = colpa(fl.H, fl.eta)
    K = fl.eta[:, None] * fl.H
    nz = np.argwhere(np.abs(fl.H) > 1e-12); nz = nz[nz[:, 0] != nz[:, 1]]
    a, b = nz[:, 0], nz[:, 1]; d = fl.r[b] - fl.r[a]
    if fl.H1 is None:
        amp = np.ones(len(a)) if envelope is None else envelope(0.5 * (fl.r[a] + fl.r[b]))
        Ad, Acd = amp * (d @ pol), amp * (d @ np.conj(pol))
        K1m = np.zeros_like(K); K1p = np.zeros_like(K); K2 = np.zeros_like(K)
        K1m[a, b] = 1j * Ad * K[a, b]; K1p[a, b] = 1j * Acd * K[a, b]; K2[a, b] = -np.abs(Ad) ** 2 * K[a, b]
    else:
        amp = np.ones((fl.M, fl.M)) if envelope is None else envelope(0.5 * (fl.r[:, None, :] + fl.r[None, :, :]))
        e = lambda X: fl.eta[:, None] * (amp * X)
        H1 = [e(fl.H1[c]) for c in (0, 1)]
        K1m = pol[0] * H1[0] + pol[1] * H1[1]
        K1p = np.conj(pol[0]) * H1[0] + np.conj(pol[1]) * H1[1]
        R = np.real(np.outer(pol, np.conj(pol)))
        K2 = sum(R[p, q] * fl.eta[:, None] * (amp ** 2 * fl.H2[p][q]) for p in (0, 1) for q in (0, 1))
    qp = lambda X: Ti @ X @ Tm
    st = lambda X: Tm @ X @ Ti
    W = E.bose(L, T)
    dW = W[None, :] - W[:, None]
    Lqp = L[:, None] - L[None, :]
    deg = np.abs(Lqp) < tol
    N1m = st(-1j * qp(K1m) * dW / (1j * (Lqp - omega) + gamma))
    N1p = st(-1j * qp(K1p) * dW / (1j * (Lqp + omega) + gamma))
    N0 = st(np.diag(W).astype(complex))
    com = lambda X, Y: X @ Y - Y @ X
    S2t = qp(-1j * (com(K1m, N1p) + com(K1p, N1m) + com(K2, N0)))
    N2 = st(np.where(deg, S2t / gamma, S2t / (1j * Lqp + gamma)))
    nb, Qd = fl.nambu, fl.q
    nsite = len(fl.r_sites)
    ds = np.bincount(fl.site, weights=Qd * nb * np.real(np.diag(N2)), minlength=nsite)
    conserved = all(np.abs(Qd[:, None] * X - X * Qd[None, :]).max() < 1e-10 * max(1.0, np.abs(X).max())
                    for X in (K, K1m, K2))
    if not conserved:
        return dict(ds=ds, J=np.full(len(a), np.nan), j=np.full((nsite, 2), np.nan), bonds=nz, cont_err=np.nan)
    bond = lambda X, Y: 1j * (X[a, b] * Y[b, a] - Y[a, b] * X[b, a])
    Jab = -Qd[a] * nb * np.real(bond(K, N2) + bond(K1m, N1p) + bond(K1p, N1m) + bond(K2, N0))
    jvec = np.zeros((fl.M, 2)); np.add.at(jvec, a, -0.5 * Jab[:, None] * d)
    cont = np.zeros(fl.M); np.add.at(cont, a, Jab)
    dsc = Qd * nb * np.real(np.diag(N2))
    j = np.stack([np.bincount(fl.site, weights=jvec[:, c], minlength=nsite) for c in (0, 1)], -1)
    return dict(ds=ds, J=Jab, j=j, bonds=nz, cont_err=float(np.abs(cont - gamma * dsc).max()))
