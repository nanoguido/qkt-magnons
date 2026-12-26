"""
Ghader (2021): AB-stacked honeycomb bilayers (FM and LAFM), Qinetic against the paper (reference.py).

Models (package side):
  * [layers] (model.toml): the bilayer of the package, with the interlayer coupling selected by a cutoff that keeps
    only the vertical B1-A2 bond.  Used for the LAFM (uniform field U) and for the FM without U.
  * explicit: the same bilayer written as a 4-site monolayer with explicit bond lists, needed for the FM with the
    layer-dependent potential +U / -U (the per-site field of [layers] is copied to every layer, so it cannot be
    layer dependent).  Cross-checked against [layers] where both apply.

Calculations (all parameters from the paper; no fitting):
  1. Hamiltonians: the four bands of the package against the paper's 8 x 8 matrices at random p (9 parameter sets),
     the pointwise Berry curvature against the Kubo formula on the paper's matrix, band energies read from
     Figs. 2a and 3a;
  2. Chern numbers [C4, C3, C2, C1] at the parameters stated in the text and at points inside the labelled regions of
     Figs. 2b, 3c, 4a, 4b (read from the label positions): package (analysis.chern_numbers, a Kubo sum), lattice
     (FHS) Chern numbers from the package eigenvectors, and the reference (FHS on the paper's matrix); the phase
     boundaries and the phase sequence along the path of Fig. 2b against the dotted lines of Figs. 2e, 2f;
  3. gap closings of the LAFM: the eps2 = eps3 crossings of the U model (Fig. 3a), the end of the gapped region in
     Fig. 3b, the +-K manifolds of Figs. 3c and 4a;
  4. thermal Hall kappa_xy(T) in the trivial phase VI (Figs. 2c, 2d parameters) and in phase I, package against
     Eq. (6) evaluated with the reference curvature;
  5. scans of the (U, K) planes of Figs. 2b, 4a, 4b: the Chern vectors found on a 20 x 30 grid.
Cost: about 30 min on one node (12 cores), memory below 6 GB.
"""
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
import common  # noqa: E402
import reference as REF  # noqa: E402
from qinetic import config as C, QKTGrid, responses as R  # noqa: E402
from qinetic.analysis import chern_numbers  # noqa: E402
from qinetic.engines.kinetic import band_curvature  # noqa: E402
from qinetic.models.spins.collinear import kane_mele_nu  # noqa: E402
from qinetic.engines.diagonalize import colpa_grid  # noqa: E402

A_ANISO = 0.25          # easy-axis anisotropy A/J of the paper
D_SIGN = -1.0           # D_pkg = D_SIGN * D_paper (fixed by the spectra with D and U, see README)
S3 = np.sqrt(3.0)


def _base():
    return C.load(os.path.join(HERE, "model.toml"))


def model_layers(order, K=0.0, D=0.0, U=0.0, Jp=0.0):
    """Bilayer through [layers] (order 'FM' or 'LAFM'; U is a uniform field, i.e. the LAFM Zeeman term)."""
    c = _base()
    c["layers"]["spins"] = [[1, 1], [1, 1]] if order == "FM" else [[1, 1], [-1, -1]]
    ints = [c["interaction"][0]]
    if K:
        ints.append(dict(type="exchange", frame="kitaev", shell=1, K=-K))
    if D:
        ints.append(dict(type="dmi", D=D_SIGN * D, shell=2))
    ints.append({**c["interaction"][1], "J": -Jp})
    c["interaction"] = ints
    c["anisotropy"] = {"K": -A_ANISO}
    c["field"] = {"Bz": U}
    c["model"]["bdg"] = True
    return C.model_from_config(c), c


def _mono_lattice():
    c = _base()
    return C.lattice_from_config(c["lattice"])


def explicit_bonds():
    """Bond lists of the 4-site cell (A1, B1, A2, B2), A2 above B1.  Returns (nn, nnn_with_nu, inter)."""
    mono = _mono_lattice()
    nn1 = [(0, 1, 0, 0), (0, 1, 0, -1), (0, 1, 1, -1)]                 # delta_1, delta_2, delta_3 of the paper
    nnn1 = [(s, s, n1, n2) for s in (0, 1) for (n1, n2) in ((1, 0), (0, 1), (-1, 1))]
    nn, nnn, = [], []
    for l in (0, 1):
        o = 2 * l
        nn += [[i + o, j + o, a, b] for (i, j, a, b) in nn1]
        nnn += [[i + o, j + o, a, b, kane_mele_nu(mono, i, j, a, b)] for (i, j, a, b) in nnn1]
    inter = [[1, 2, 0, 0]]
    return nn, nnn, inter


def model_explicit(order, K=0.0, D=0.0, U=0.0, Jp=0.0, layer_potential=None):
    """The bilayer as a 4-site monolayer with explicit bonds.  FM: layer potentials +U, -U (the paper's ED term);
    LAFM: uniform field U.  layer_potential overrides with (U1, U2)."""
    nn, nnn, inter = explicit_bonds()
    spins = [1, 1, 1, 1] if order == "FM" else [1, 1, -1, -1]
    if layer_potential is None:
        layer_potential = (U, -U) if order == "FM" else (U, U)
    u1, u2 = layer_potential
    c = dict(model=dict(name="Ghader 2021 AB bilayer, explicit bonds", S=1.0, quantum_anisotropy=False, bdg=True),
             lattice=dict(a1=[1.0, 0.0], a2=[0.5, S3 / 2],
                          sites=[[0.0, 0.0], [0.0, 1 / S3], [0.0, 1 / S3], [0.0, 2 / S3]],
                          names=["A1", "B1", "A2", "B2"], spins=spins),
             interaction=[dict(type="heisenberg", J=-1.0, bonds=nn)],
             anisotropy=dict(K=-A_ANISO), field=dict(Bz=[u1, u1, u2, u2]))
    if K:
        c["interaction"].append(dict(type="exchange", frame="kitaev", K=-K, bonds=nn))
    if D:
        c["interaction"].append(dict(type="dmi", D=D_SIGN * D, bonds=nnn))
    if Jp:
        c["interaction"].append(dict(type="heisenberg", J=-Jp, bonds=inter))
    return C.model_from_config(c), c


def package_eig(m, p):
    """Para-unitary diagonalization of the package's H(k) (periodic gauge) at momenta p (..., 2):
    returns (bands ascending (..., 4), eigenvectors of the physical bands (..., 8, 4) in the same order)."""
    eta = np.diag(np.asarray(m["metric"], float))
    L, T, _ = colpa_grid(m["H"](np.asarray(p, float)), eta)       # particles first, descending energy
    return L[..., :4][..., ::-1], T[..., :, :4][..., ::-1], eta


def package_bands(m, p):
    """Four magnon bands of a package model at momenta p (..., 2), ascending."""
    return package_eig(m, p)[0]


def package_fhs(m, N, shift=0.5):
    """Lattice (FHS) Chern numbers [C4, C3, C2, C1] from the package's own eigenvectors (sigma3 metric), with the
    link convention of the paper's Eq. (2) (B = -2 Im <d_x u|d_y u>)."""
    u = (np.arange(N) + shift) / N
    U, V = np.meshgrid(u, u, indexing="ij")
    lat = m["lattice"]
    k = U[..., None] * lat.b1 + V[..., None] * lat.b2
    e, v, eta = package_eig(m, k)
    ov = lambda a, b: np.einsum("...ia,i,...ia->...a", np.conj(a), eta, b)
    vx = np.roll(v, -1, axis=0); vy = np.roll(v, -1, axis=1); vxy = np.roll(vx, -1, axis=1)
    W = ov(vx, v) * ov(vxy, vx) * np.conj(ov(vxy, vy)) * np.conj(ov(vy, v))
    C = np.angle(W).sum(axis=(0, 1)) / (2 * np.pi)
    gaps = np.min(np.diff(e, axis=-1), axis=(0, 1))
    return C[::-1], gaps


# ----------------------------------------------------------------------------------------------------- cases
SPECTRUM_CASES = [            # (order, K, D, U, Jp)
    ("FM", 2.0, 0.0, 0.0, 0.3),        # K model, Fig. 2a
    ("FM", 0.0, 0.1, 0.0, 0.3),        # D model
    ("FM", 0.58, 0.0, 0.25, 0.2),      # K + U, Fig. 2c
    ("FM", 1.3, 0.07, 0.2, 0.3),       # K + U + D
    ("FM", 0.0, 0.1, 0.3, 0.2),        # D + U (fixes the sign of D)
    ("LAFM", 0.0, 0.0, 0.35, -0.1),    # U model, Fig. 3a
    ("LAFM", 0.0, 0.1, 0.3, -0.5),     # D + U, Fig. 3c
    ("LAFM", 2.0, 0.0, 0.3, -0.3),     # K + U, Fig. 4a
    ("LAFM", 1.0, 0.05, 0.3, -0.2),    # K + U + D, Fig. 4b
]


def ref_matrix(order, K, D, U, Jp):
    f = REF.fm_ab if order == "FM" else REF.lafm_ab
    return lambda p: f(p, K=K, D=D, U=U, Jp=Jp, A=A_ANISO)


def spectrum_errors(npts=400, seed=1):
    """max |eps_pkg - eps_paper| over random momenta, for each case; for the FM with U = 0 also [layers] vs explicit."""
    rng = np.random.default_rng(seed)
    p = rng.uniform(-2 * np.pi, 2 * np.pi, (npts, 2))
    out = []
    for (order, K, D, U, Jp) in SPECTRUM_CASES:
        e_ref = REF.bands(ref_matrix(order, K, D, U, Jp)(p))
        if order == "LAFM" or U == 0.0:
            m, _ = model_layers(order, K, D, U, Jp)
        else:
            m, _ = model_explicit(order, K, D, U, Jp)
        e_pkg = package_bands(m, p)
        me, _ = model_explicit(order, K, D, U, Jp)
        e_exp = package_bands(me, p)
        out.append((np.abs(e_pkg - e_ref).max(), np.abs(e_exp - e_ref).max()))
    return np.array(out)


def chern_package(m, N):
    """Package Chern numbers [C4, C3, C2, C1] (analysis.chern_numbers: Kubo curvature summed on the grid; package band
    order is particles first by decreasing energy, i.e. already eps_4 ... eps_1) and the minimal gaps."""
    g = QKTGrid(m, N=N, shift=0.5)
    Cn = np.real(chern_numbers(g))[:4]
    gaps = np.min(np.diff(np.sort(g.L[..., :4], axis=-1), axis=-1), axis=(0, 1))
    return Cn, gaps


def model_for(order, K, D, U, Jp):
    if order == "FM" and U != 0.0:
        return model_explicit(order, K, D, U, Jp)[0]
    return model_layers(order, K, D, U, Jp)[0]


# Points inside the labelled regions, read from the positions of the region labels in the figures (away from the
# boundaries), with the Chern vectors [C4, C3, C2, C1] the text gives for them.
FIG2B = dict(order="FM", D=0.0, Jp=0.2, points={            # (U, K): label
    (0.02, 2.5): ("I", [0, -2, 0, 2]), (0.11, 2.5): ("II", [0, -2, 1, 1]), (0.22, 2.9): ("III", [-1, -1, 1, 1]),
    (0.40, 2.4): ("IV", [-1, 1, -1, 1]), (0.20, 1.6): ("V", [0, 0, -1, 1]), (0.30, 0.6): ("VI", [0, 0, 0, 0]),
    (0.25, 0.58): ("VI (Fig. 2c)", [0, 0, 0, 0]), (0.25, 0.20): ("VI (Fig. 2d)", [0, 0, 0, 0])})
FIG4A = dict(order="LAFM", D=0.0, Jp=-0.3, points={
    (0.03, 2.8): ("I", [-1, 1, 1, -1]), (0.30, 2.9): ("II", [-1, 2, 0, -1]), (0.42, 2.3): ("III", [-1, -1, 3, -1]),
    (0.40, 1.2): ("V", [0, -2, 2, 0]), (0.22, 0.6): ("VI", [0, 1, -1, 0]), (0.04, 0.35): ("VII", [0, 0, 0, 0])})
FIG4A_IV = (0.45, [0, -2, 3, -1])   # region IV: the thin strip between the green and pink +K manifolds (see below)
FIG4B = dict(order="LAFM", D=0.05, Jp=-0.2, points={
    (0.10, 2.0): ("I", [-1, 1, 1, -1]), (0.35, 1.0): ("II", [-1, 2, 0, -1])})
FIG3C = dict(order="LAFM", K=0.0, Jp=-0.5, points={          # (U, D)
    (0.45, 0.27): ("I", [-1, 1, 1, -1]), (0.05, 0.015): ("III", [0, 0, 0, 0])})
TEXT = [  # (label, order, K, D, U, Jp, expected [C4, C3, C2, C1])
    ("FM K model, K = 2J, Jp = 0.3J (Fig. 2a)", "FM", 2.0, 0.0, 0.0, 0.3, [0, -2, 0, 2]),
    ("FM D model, D = 0.1J, Jp = 0.3J", "FM", 0.0, 0.1, 0.0, 0.3, [0, -2, 0, 2]),
    ("FM K + D model, K = 2J, D = 0.1J, Jp = 0.3J", "FM", 2.0, 0.1, 0.0, 0.3, [0, -2, 0, 2]),
]


def valley_closing(f, xs, i, j, valley):
    """Parameter value in xs where the gap eps_{j+1} - eps_{i+1} at valley (+1: p = (4 pi/3, 0), -1: its opposite) of
    the paper's matrix f(x, p) is smallest (refined by a bounded minimization).  Returns (x, gap)."""
    from scipy.optimize import minimize_scalar
    P = valley * REF.KPT[None]
    gap = lambda x: float(np.diff(REF.bands(f(x, P))[0][[i, j]])[0])
    v = np.array([gap(x) for x in xs]); a = int(np.argmin(v))
    lo, hi = xs[max(a - 1, 0)], xs[min(a + 1, len(xs) - 1)]
    r = minimize_scalar(gap, bounds=(lo, hi), method="bounded", options=dict(xatol=1e-10))
    return r.x, r.fun


def fig4a_iv_point():
    """K in the middle of region IV at U = 0.45: between the green (eps1 = eps2) and pink (eps3 = eps4) +K manifolds
    of the paper's matrix (Fig. 4a, J_perp = -0.3 J)."""
    U = FIG4A_IV[0]
    f = lambda K, p: REF.lafm_ab(p, K=K, U=U, Jp=-0.3, A=A_ANISO)
    Ks = np.linspace(1.2, 2.4, 241)
    kg, _ = valley_closing(f, Ks, 0, 1, +1); kp, _ = valley_closing(f, Ks, 2, 3, +1)
    return 0.5 * (kg + kp), kg, kp


def stated_points():
    rows = [(lab, o, K, D, U, Jp, exp) for (lab, o, K, D, U, Jp, exp) in TEXT]
    for fig, F in (("Fig. 2b", FIG2B), ("Fig. 4a", FIG4A), ("Fig. 4b", FIG4B)):
        for (U, K), (lab, exp) in F["points"].items():
            rows.append((f"{fig} {lab}: U = {U}, K = {K}", F["order"], K, F["D"], U, F["Jp"], exp))
    Kiv = fig4a_iv_point()[0]
    rows.append((f"Fig. 4a IV: U = {FIG4A_IV[0]}, K = {Kiv:.3f} (between green and pink)", "LAFM", Kiv, 0.0,
                 FIG4A_IV[0], -0.3, FIG4A_IV[1]))
    for (U, D), (lab, exp) in FIG3C["points"].items():
        rows.append((f"Fig. 3c {lab}: U = {U}, D = {D}", "LAFM", 0.0, D, U, FIG3C["Jp"], exp))
    return rows


# --------------------------------------------------------------------------- figure values read from the plots
# Band energies (units of JS) read from Fig. 2a (FM K model, K = 2J, Jp = 0.3J) and Fig. 3a (LAFM U model,
# Jp = -0.1J, U = 0.35JS) at Gamma, K and M (read on the vertical axis; reading uncertainty about 0.1).
FIG_BANDS = {
    "Fig. 2a": dict(order="FM", K=2.0, D=0.0, U=0.0, Jp=0.3,
                    Gamma=[0.5, 0.8, 10.5, 10.8], K_pt=[5.2, 5.3, 5.5, 6.0], M=[3.6, 3.85, 7.05, 7.4]),
    "Fig. 3a": dict(order="LAFM", K=0.0, D=0.0, U=0.35, Jp=-0.1,
                    Gamma=[0.2, 0.9, 6.2, 6.85], K_pt=[3.15, 3.2, 3.85, 3.9], M=[2.2, 2.9, 4.2, 4.9])}
# Fig. 2e/2f: u of the dotted phase boundaries along the path U = 0.4 sqrt(cos u), K = 2.8 sin u (Jp = 0.2J), read
# from the pixel positions of the dotted lines in both panels (they agree to 0.01).
FIG2E_U = [0.41, 0.686, 1.115, 1.43, 1.535]
FIG2E_PHASES = ["VI", "V", "IV", "III", "II", "I"]
# Fig. 3b: the gapped region of the LAFM U model ends on the straight line from (|Jp|, U) = (0.03, 0) to (0.5, 0.225)
FIG3B_UC = 0.177        # U at |Jp| = 0.4 on that line
# Fig. 3c (J_perp = -0.5J): D of the +-K manifolds at U = 0.5 (green = pink, red, orange) and of the lower red line at
# U = 0.1 (read from the plot).
FIG3C_LINES = {"green/pink (eps1=eps2 and eps3=eps4 at +K), U=0.5": (0.5, 0.045),
               "red (eps2=eps3 at +K), U=0.5": (0.5, 0.14), "orange (eps2=eps3 at -K), U=0.5": (0.5, 0.05),
               "lower red (eps2=eps3 at +K), U=0.1": (0.1, 0.027)}
# Fig. 4a: K of the pink (eps3=eps4 at +K) and green (eps1=eps2 at +K) lines at U = 0 and 0.45 (read from the plot)
FIG4A_LINES = {"pink, U=0.01": (0.01, 1.86), "pink, U=0.45": (0.45, 1.93),
               "green, U=0.01": (0.01, 1.84), "green, U=0.45": (0.45, 1.76)}


def figure_bands():
    out = {}
    for fig, F in FIG_BANDS.items():
        m = model_for(F["order"], F["K"], F["D"], F["U"], F["Jp"])
        pts = np.array([np.zeros(2), REF.KPT, REF.MPT])
        out[fig] = (package_bands(m, pts), np.array([F["Gamma"], F["K_pt"], F["M"]]))
    return out


def path_closings(n=6001):
    """u of the +-K gap closings along the path of Fig. 2b (paper's matrix; FM closings occur only at +-K)."""
    us = np.linspace(1e-6, np.pi / 2 - 1e-6, n)
    P = np.array([REF.KPT, -REF.KPT])
    G = np.array([np.diff(REF.bands(REF.fm_ab(P, K=2.8 * np.sin(u), U=0.4 * np.sqrt(np.cos(u)), Jp=0.2,
                                               A=A_ANISO)), axis=-1).ravel() for u in us])
    found = []
    for c in range(6):
        g = G[:, c]
        found += [(us[i], g[i], c) for i in range(1, n - 1) if g[i] < g[i - 1] and g[i] < g[i + 1] and g[i] < 1e-2]
    found.sort()
    return np.array([f[0] for f in found]), np.array([f[1] for f in found]), np.array([f[2] for f in found])


def path_chern(u_closings, N):
    """Chern vectors (package eigenvectors, FHS) at the midpoints between consecutive closings along the path."""
    edges = np.concatenate([[0.0], u_closings, [np.pi / 2]])
    mids = 0.5 * (edges[1:] + edges[:-1])
    rows = []
    for u in mids:
        m = model_for("FM", 2.8 * np.sin(u), 0.0, 0.4 * np.sqrt(np.cos(u)), 0.2)
        rows.append(package_fhs(m, N)[0])
    return mids, np.array(rows)


def lines_fig3c():
    out = {}
    for name, (U, Dfig) in FIG3C_LINES.items():
        f = lambda D, p: REF.lafm_ab(p, D=D, U=U, Jp=-0.5, A=A_ANISO)
        (i, j, val) = {"green": (0, 1, +1), "red (": (1, 2, +1), "orang": (1, 2, -1), "lower": (1, 2, +1)}[name[:5]]
        Ds = np.linspace(0.0, 0.3, 601) if name[:5] != "lower" else np.linspace(0.0, 0.04, 401)
        if name[:5] == "red (":
            Ds = np.linspace(0.06, 0.3, 481)
        out[name] = valley_closing(f, Ds, i, j, val)[0], Dfig
    return out


def lines_fig4a():
    out = {}
    for name, (U, Kfig) in FIG4A_LINES.items():
        f = lambda K, p: REF.lafm_ab(p, K=K, U=U, Jp=-0.3, A=A_ANISO)
        i, j = (2, 3) if name.startswith("pink") else (0, 1)
        out[name] = valley_closing(f, np.linspace(1.2, 2.4, 241), i, j, +1)[0], Kfig
    return out


# ------------------------------------------------------------------------------------------- gap closings (UNPs)
def line(a, b, n):
    t = np.linspace(0, 1, n)[:, None]
    return a + t * (b - a)


def unp_loop(Jp=-0.1, U=0.35, K=0.0, nphi=72):
    """Gap eps3 - eps2 of the LAFM U model (package) minimized along rays from +K (|p - K| in [0.25, 0.55]) for nphi
    directions: a closed nodal loop if the minimum is zero in every direction.  Also the minima on K-Gamma and M-K,
    the gap at +-K, and the S^z sectors of eps2 and eps3 inside the loop."""
    from scipy.optimize import minimize_scalar
    m = model_for("LAFM", K, 0.0, U, Jp)
    gap = lambda p: float(np.diff(package_bands(m, np.atleast_2d(p))[0][[1, 2]])[0])
    phis = np.linspace(0, 2 * np.pi, nphi, endpoint=False)
    rmin, gmin = [], []
    for ph in phis:
        d = np.array([np.cos(ph), np.sin(ph)])
        r = minimize_scalar(lambda r: gap(REF.KPT + r * d), bounds=(0.25, 0.55), method="bounded",
                            options=dict(xatol=1e-12))
        rmin.append(r.x); gmin.append(r.fun)
    out = dict(phi=phis, r=np.array(rmin), gap=np.array(gmin), gap_K=gap(REF.KPT), gap_mK=gap(-REF.KPT))
    for name, (a, b) in dict(KG=(REF.KPT, np.zeros(2)), MK=(REF.KPT, REF.MPT)).items():
        d = (b - a) / np.linalg.norm(b - a)
        r = minimize_scalar(lambda r: gap(a + r * d), bounds=(0.25, 0.55), method="bounded", options=dict(xatol=1e-12))
        out[f"r_{name}"] = r.x; out[f"gap_{name}"] = r.fun
    # sectors (weight on the components of the layer-1-up sector: A1, B1 particles and A2*, B2* holes)
    p = (REF.KPT + 0.8 * out["r_KG"] * np.array([-1.0, 0.0]))[None]
    _, v = REF._eig_physical(REF.lafm_ab(p, U=U, Jp=Jp, K=K, A=A_ANISO), "sigma3")
    w = np.abs(v[0]) ** 2
    out["sector_up_weight_eps2_eps3"] = (w[[0, 1, 6, 7]].sum(0) / w.sum(0))[1:3]
    return out


def gap_boundary_fig3b(Jp=-0.4, Us=np.linspace(0.0, 0.4, 161), N=96):
    """Minimal eps3 - eps2 gap of the LAFM U model over the zone (grid N plus the K-Gamma and M-K lines) vs U."""
    k = REF.grid(N, 0.0).reshape(-1, 2)
    p = np.concatenate([k, line(REF.KPT, np.zeros(2), 1601), line(REF.MPT, REF.KPT, 1601)])
    res = []
    for U in Us:
        e = package_bands(model_for("LAFM", 0.0, 0.0, U, Jp), p)
        res.append((e[:, 2] - e[:, 1]).min())
    return Us, np.array(res)


# ----------------------------------------------------------------------------------------------- conductivities
KAPPA_POINTS = {"Fig2c": (0.25, 0.58), "Fig2d": (0.25, 0.20), "phaseI_u=pi/2": (0.0, 2.8)}   # (U, K), Jp = 0.2


def kappa_points(TS, N_pkg, N_ref):
    """kappa_xy(T) per unit area (FM K + U model, Jp = 0.2): package (responses.linear, transport coefficient) and
    Eq. (6) with the reference FHS curvature (sigma3 metric; and the Euclidean metric, as Eq. 2 is written)."""
    out = {}
    for tag, (U, K) in KAPPA_POINTS.items():
        m = model_for("FM", K, 0.0, U, 0.2)
        for N in N_pkg:
            g = QKTGrid(m, N=N, shift=0.5)
            out[f"kxy_pkg_N{N}_{tag}"] = np.array([R.linear(g, T, "heat", "gradient")["hall"] / g.cell_area
                                                   for T in TS])
            del g
        for N in N_ref:
            for metric in ("sigma3", "euclid"):
                e, B, Cn = REF.fukui(ref_matrix("FM", K, 0.0, U, 0.2), N, metric=metric, shift=0.5)
                kx, ax = zip(*[REF.hall_nernst(e, B, T) for T in TS])
                out[f"kxy_ref_{metric}_N{N}_{tag}"] = np.array(kx); out[f"axy_ref_{metric}_N{N}_{tag}"] = np.array(ax)
                out[f"chern_ref_{metric}_N{N}_{tag}"] = Cn[::-1]
                del e, B
        # Berry curvature of eps_4 at +-K (the peaks of Figs. 2c, 2d), exact (Kubo) from the paper's matrix
        out[f"curv4_pmK_{tag}"] = REF.kubo_curvature(ref_matrix("FM", K, 0.0, U, 0.2),
                                                     np.array([REF.KPT, -REF.KPT]))[1][:, 3]
    return out


# ----------------------------------------------------------------------------------------------------- scans
def scan(order, D, Jp, Us, Ks, N, gap_min=1e-3):
    """Chern vectors [C4..C1] (package eigenvectors, FHS) on a (U, K) grid; nan where the minimal gap on the grid is
    below gap_min or the numbers are not within 0.05 of integers."""
    out = np.full((len(Us), len(Ks), 4), np.nan); gmin = np.zeros((len(Us), len(Ks)))
    for a, U in enumerate(Us):
        for b, K in enumerate(Ks):
            Cn, gaps = package_fhs(model_for(order, K, D, U, Jp), N)
            gmin[a, b] = gaps.min()
            if gaps.min() > gap_min and np.all(np.abs(Cn - np.round(Cn)) < 0.05):
                out[a, b] = np.round(Cn)
    return out, gmin


def curvature_errors(N=24):
    """Pointwise Berry curvature of the package (band_curvature) against the Kubo formula on the paper's matrix."""
    errs = []
    for case in SPECTRUM_CASES:
        g = QKTGrid(model_for(*case), N=N, shift=0.37)
        Om = band_curvature(g)[..., :4][..., ::-1]
        _, OR = REF.kubo_curvature(ref_matrix(*case), g.k)
        errs.append(np.abs(Om - OR).max() / max(1.0, np.abs(OR).max()))
    return np.array(errs)


def main():
    t0 = time.time(); out = {}
    # 1. spectra and curvature
    out["spectrum_err"] = spectrum_errors()
    D_flip = globals()["D_SIGN"]
    globals()["D_SIGN"] = -D_flip
    out["spectrum_err_other_D_sign"] = spectrum_errors()[:, 0]
    globals()["D_SIGN"] = D_flip
    out["curvature_err"] = curvature_errors()
    G0 = np.zeros((1, 2))
    out["goldstone_corrected"] = REF.bands(REF.fm_ab(G0, Jp=0.3, A=0.0))[0, 0]
    out["goldstone_printed"] = REF.bands(REF.fm_ab(G0, Jp=0.3, A=0.0, printed=True))[0, 0]
    pts = np.random.default_rng(3).uniform(-6, 6, (50, 2))
    out["pseudo_herm_fm"] = REF.pseudo_hermiticity_defect(REF.fm_ab(pts, K=1.3, D=0.1, U=0.2, Jp=0.3))
    out["pseudo_herm_lafm"] = REF.pseudo_hermiticity_defect(REF.lafm_ab(pts, K=1.3, D=0.1, U=0.2, Jp=-0.3))
    print("spectrum errors:\n", out["spectrum_err"], "\ncurvature errors:", out["curvature_err"], flush=True)
    fb = figure_bands()
    for fig, (ours, theirs) in fb.items():
        out[f"bands_{fig}_ours"] = ours; out[f"bands_{fig}_fig"] = theirs
    # 2. Chern numbers at the stated points
    rows = stated_points()
    cp = {N: [] for N in N_KUBO}; cf, cr, ex, gp = [], [], [], []
    for (lab, o, K, D, U, Jp, exp) in rows:
        m = model_for(o, K, D, U, Jp)
        for N in N_KUBO:
            Cn, gaps = chern_package(m, N); cp[N].append(Cn)
        Cf, _ = package_fhs(m, N_FHS)
        _, _, Cr = REF.fukui(ref_matrix(o, K, D, U, Jp), N_FHS, metric="sigma3", shift=0.5)
        cf.append(Cf); cr.append(Cr[::-1]); ex.append(exp); gp.append(gaps)
        print(f"{lab}: kubo {np.round(Cn, 3)}  fhs {np.round(Cf, 3)}  ref {np.round(Cr[::-1], 3)}  paper {exp}"
              f"  gaps {np.round(gaps, 4)}  ({time.time()-t0:.0f} s)", flush=True)
    out["chern_labels"] = np.array([r[0] for r in rows])
    for N in N_KUBO:
        out[f"chern_kubo_N{N}"] = np.array(cp[N])
    out["chern_fhs_pkg"] = np.array(cf); out["chern_ref"] = np.array(cr)
    out["chern_paper"] = np.array(ex); out["chern_gaps"] = np.array(gp)
    # path of Fig. 2b / 2e
    uc, gc, cc = path_closings()
    out["path_u_closings"] = uc; out["path_gap_at_closings"] = gc; out["path_closing_kind"] = cc
    out["path_mid_u"], out["path_chern"] = path_chern(uc, N_FHS)
    print("path closings", uc, "\n", out["path_chern"], flush=True)
    # 3. UNPs and gap boundaries
    for k_, v in unp_loop().items():
        out[f"unp_{k_}"] = np.asarray(v)
    for k_, v in unp_loop(K=0.3).items():
        out[f"unpK03_{k_}"] = np.asarray(v)
    out["fig3b_U"], out["fig3b_gap"] = gap_boundary_fig3b()
    for name, (ours, fig) in lines_fig3c().items():
        out[f"fig3c_line_{name}"] = np.array([ours, fig])
    for name, (ours, fig) in lines_fig4a().items():
        out[f"fig4a_line_{name}"] = np.array([ours, fig])
    print("UNP loop: max gap", out["unp_gap"].max(), "r range", out["unp_r"].min(), out["unp_r"].max(), flush=True)
    # 4. kappa_xy
    TS = np.array([0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0])
    out["T"] = TS
    out.update(kappa_points(TS, N_pkg=N_KAPPA, N_ref=N_KAPPA_REF))
    print("kappa:", {k_: out[k_] for k_ in out if k_.startswith("kxy")}, f"({time.time()-t0:.0f} s)", flush=True)
    # 5. scans of the (U, K) planes
    Us_ = np.linspace(0.0125, 0.4875, 20); Ks_ = np.linspace(0.05, 2.95, 30)
    for name, F in (("fig2b", FIG2B), ("fig4a", FIG4A), ("fig4b", FIG4B)):
        ch, gmin = scan(F["order"], F["D"], F["Jp"], Us_, Ks_, N=N_SCAN)
        out[f"scan_{name}_U"] = Us_; out[f"scan_{name}_K"] = Ks_
        out[f"scan_{name}_chern"] = ch; out[f"scan_{name}_gap"] = gmin
        print(f"scan {name} done ({time.time()-t0:.0f} s)", flush=True)
    _, cfg = model_layers("LAFM", 0.0, 0.0, 0.35, -0.1)
    common.save(__file__, out, dict(model=cfg, A=A_ANISO, D_sign=D_SIGN, N_kubo=list(N_KUBO), N_fhs=N_FHS,
                                     N_kappa=list(N_KAPPA), N_kappa_ref=list(N_KAPPA_REF), N_scan=N_SCAN, T=TS.tolist(),
                                     frame="paper frame: a = 1, A->B link (0, 1/sqrt3); no k map needed"))
    print(f"done in {time.time()-t0:.0f} s")


N_KUBO = (200, 400)       # package Chern numbers (Kubo sum); memory ~ 2 GB at N = 400
N_FHS = 360               # lattice Chern numbers (package eigenvectors and reference)
N_KAPPA = (200, 400)      # package kappa_xy
N_KAPPA_REF = (400, 800)  # reference Eq. (6) with FHS curvature (memory ~ 4 GB at N = 800)
N_SCAN = 150

if __name__ == "__main__":
    main()
