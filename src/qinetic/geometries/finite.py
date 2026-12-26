"""
Spectra of finite systems for Hermitian quadratic models (fermions, or bosons without pairing): a rectangular flake
(Nx x Ny cells) and a ribbon (periodic along a1, Ny cells along a2).  Every eigenstate is characterized by where it
lives (corner, edge or bulk weight) and by the expectation value of a charge of the model (e.g. the spin):
edge and corner states of topological phases, and their spin polarization.
"""
import numpy as np

from .realspace import Flake, Ribbon


def _hermitian(model, what):
    if not np.allclose(np.asarray(model.species.metric), np.eye(np.asarray(model.species.metric).shape[0])):
        raise NotImplementedError(f"{what}: spectra of finite systems need a Hermitian model (fermions, or bosons "
                                  "without pairing); para-unitary (BdG) flakes are not available yet")


def _charge_diag(model, charge, n_rep):
    if charge is None:
        return None
    ch = model.species.charges
    if charge not in ch:
        raise ValueError(f"charge {charge!r}: the model has no such charge (available: {sorted(ch)})")
    C = np.asarray(ch[charge])
    if np.max(np.abs(C - np.diag(np.diag(C)))) > 1e-12:
        raise ValueError(f"charge {charge!r} must be diagonal in the orbital basis")
    return np.tile(np.real(np.diag(C)), n_rep)


def flake_spectrum(model, Nx, Ny, charge=None, corner_radius=None, edge_width=None):
    """
    Eigenstates of an Nx x Ny flake.  For every state n:
      E[n]            energy (fermions: measured from mu)
      corner[n, c]    weight within corner_radius of the corners c = (bottom left, bottom right, top left, top right)
                      of the flake (default radius: the largest lattice vector)
      edge[n]         weight within edge_width of the boundary (default: half the largest lattice vector),
                      corners included;  bulk = 1 - edge
      q[n]            <charge> (with charge, e.g. "sz")
    plus r (sites), the positions of the orbitals, and density(n) -> |psi_n|^2 per orbital.
    The corners are those of the bounding box of the sites (rectangular cells; for sheared cells the flake is a
    parallelogram and its acute corners are used)."""
    _hermitian(model, "flake_spectrum")
    fl = Flake(model, Nx, Ny, need_spin=False)
    E, U = np.linalg.eigh(fl.H)
    lat = model.lattice
    a = max(np.linalg.norm(lat.a1), np.linalg.norm(lat.a2))
    rc = a if corner_radius is None else corner_radius
    ew = 0.5 * a if edge_width is None else edge_width
    r = fl.r
    # corners of the flake: extreme sites along (-x-y), (x-y), (-x+y), (x+y)
    dirs = np.array([[-1, -1], [1, -1], [-1, 1], [1, 1]], float)
    corners = np.array([r[np.argmax(r @ d)] for d in dirs])
    near = np.array([np.linalg.norm(r - c, axis=1) <= rc + 1e-9 for c in corners])     # (4, M)
    # boundary: distance to the convex outline, measured along the two cut directions (rows of a2 and columns of a1)
    lo_y, hi_y = r[:, 1].min(), r[:, 1].max()
    n1 = np.array([lat.a2[1], -lat.a2[0]]) / np.linalg.norm(lat.a2)      # normal to the a2 edges
    s1 = r @ n1
    on_edge = (r[:, 1] - lo_y <= ew + 1e-9) | (hi_y - r[:, 1] <= ew + 1e-9) | \
        (s1 - s1.min() <= ew + 1e-9) | (s1.max() - s1 <= ew + 1e-9)
    P = np.abs(U) ** 2                                                     # (M, n)
    out = dict(E=E, corner=(near.astype(float) @ P).T, edge=on_edge.astype(float) @ P, r=r, corners=corners,
               U=U, Nx=Nx, Ny=Ny)
    q = _charge_diag(model, charge, len(fl.cells))
    if q is not None:
        out["q"] = q @ P
    return out


def ribbon_spectrum(model, Ny, Nkx=200, charge=None, edge_width=None):
    """
    Bands of a ribbon periodic along a1 (= x), Ny cells along a2, on Nkx points kx in [-pi/a, pi/a).
    For every band and kx: the weight on the bottom and on the top edge rows (within edge_width of the outermost
    sites, default half |a2|), and <charge>.  Edge states of a topological phase have weight on one edge only.
    Returns dict(kx, E (Nkx, M), bottom, top, q)."""
    _hermitian(model, "ribbon_spectrum")
    rib = Ribbon(model, Ny, need_spin=False)
    a1 = model.lattice.a1[0]
    kx = -np.pi / a1 + 2 * np.pi / a1 * np.arange(Nkx) / Nkx
    ew = 0.5 * np.linalg.norm(model.lattice.a2) if edge_width is None else edge_width
    y = rib.r[:, 1]
    bot, top = (y - y.min() <= ew + 1e-9).astype(float), (y.max() - y <= ew + 1e-9).astype(float)
    q = _charge_diag(model, charge, Ny)
    E = np.zeros((Nkx, rib.M)); B = np.zeros_like(E); Tp = np.zeros_like(E); Q = np.zeros_like(E)
    for i, k in enumerate(kx):
        e, U = np.linalg.eigh(rib.H(k)[0])
        P = np.abs(U) ** 2
        E[i], B[i], Tp[i] = e, bot @ P, top @ P
        if q is not None:
            Q[i] = q @ P
    out = dict(kx=kx, E=E, bottom=B, top=Tp)
    if q is not None:
        out["q"] = Q
    return out


def majorana_modes(model, Nx, Ny=1):
    """
    The two Bogoliubov states closest to zero energy (+-E0) of an Nx x Ny superconducting flake, rewritten as two
    Majorana states.  In the Majorana basis w = V^dag psi, V = [[1, i], [1, -i]] / sqrt2 per orbital, particle-hole
    conjugation C = tau_x K becomes plain complex conjugation, so self-conjugate states (C chi = chi) are the real
    vectors of the two-state subspace; of those, the pair that diagonalizes the position x is the most separated.
    A topological wire has E0 ~ e^{-L/xi} and the two Majoranas at opposite ends.
    Returns dict(E0, x (sites), density (2, sites), left (weight of each in the left half),
    separation (|<x>_1 - <x>_2| / length))."""
    if not model.extra.get("superconductor"):
        raise ValueError("majorana_modes needs a superconductor (fermions with pairing)")
    fl = Flake(model, Nx, Ny, need_spin=False)
    E, U = np.linalg.eigh(fl.H)
    two = np.argsort(np.abs(E))[:2]
    n, d = model.dim // 2, model.dim
    I = np.eye(n)
    V = np.block([[I, 1j * I], [I, -1j * I]]) / np.sqrt(2)
    Vall = np.kron(np.eye(fl.M // d), V)                       # every cell
    W = Vall.conj().T @ U[:, two]                              # Majorana basis: C = complex conjugation
    Q = np.linalg.svd(np.hstack([W.real, W.imag]), full_matrices=False)[0][:, :2]   # real basis of the subspace
    x = fl.r[:, 0]
    _, R = np.linalg.eigh(Q.T @ (x[:, None] * Q))              # diagonalize x within it
    chi = Vall @ (Q @ R)                                       # back to the BdG basis
    rho = np.abs(chi.T) ** 2
    xs = rho @ x
    L = x.max() - x.min()
    left = [float(np.sum(r[x < x.min() + L / 2])) for r in rho]
    dens = np.array([np.bincount(fl.site, weights=r) for r in rho])
    return dict(E0=float(np.max(np.abs(E[two]))), x=fl.r_sites[:, 0], density=dens, left=left,
                separation=float(abs(xs[0] - xs[1]) / L) if L > 0 else 0.0)
