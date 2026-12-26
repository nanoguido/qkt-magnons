"""
Neumann, Mook, Henk and Mertig (arXiv:2109.00278): magnetic and topological phase transitions of a honeycomb
antiferromagnet (MnPS3) in an out-of-plane field, and the thermal Hall conductivity across them.

  1. classical critical fields B1 (AFM -> spin flop) and B2 (spin flop -> polarized), by bisection on the relaxed
     classical state of the package, for A = 0 and 0.1 meV  (reference: Eqs. 5, 6 and Table I);
  2. field scan 0 < B < 25 meV (A = 0 and 0.1): Chern number of the lower magnon band, smallest gap between the two
     bands, and kappa_xy at T = 1, 4.2, 15, 30 K (their Fig. 2b), in W/(K m) per interlayer distance;
  3. topological transitions B2^(t), B3^(t): gap closings and Chern changes, refined by bisection (Table I).
"""
import copy
import os
import sys
import time
import warnings

import numpy as np

warnings.simplefilter("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
import common  # noqa: E402
import reference as REF  # noqa: E402
from qinetic import config as C, QKTGrid, responses as R  # noqa: E402
from qinetic.models.spins import noncollinear as NC  # noqa: E402

# Classical ground state: the package's global search with fixed seeds only (Neel, a spin-flop guess and the
# uniform states), no random starts: deterministic, and much faster near the transitions.
_ground_state = NC.ground_state


def _seeded_ground_state(lat, bonds, S, K=None, axes=None, B=None, seeds=(), nrandom=6, tol=1e-11):
    flop = np.array([[1.0, 0.0, -0.2], [-1.0, 0.0, -0.2]]); flop /= np.linalg.norm(flop, axis=1)[:, None]
    return _ground_state(lat, bonds, S, K, axes, B, seeds=list(seeds) + [flop], nrandom=0, tol=tol)


NC.ground_state = _seeded_ground_state

QUICK = bool(os.environ.get("BENCH_QUICK"))
BASE = C.load(os.path.join(HERE, "model.toml"))
TK = (1.0, 4.2, 15.0, 30.0)
N = 60 if QUICK else 240


def cfg(B, A=0.0):
    c = copy.deepcopy(BASE)
    c["field"] = {"Bz": -float(B)}                 # the paper's field favours S^z < 0
    c["anisotropy"] = {"K": [-float(A), 0.0]}
    return c


def phase(B, A=0.0):
    """'AFM', 'SF' or 'FP' from the relaxed classical state."""
    n = np.asarray(C.model_from_config(cfg(B, A))["directions"], float)
    inplane = np.hypot(n[:, 0], n[:, 1]).max()
    if inplane > 1e-4:
        return "SF"
    return "FP" if np.all(n[:, 2] < 0) else "AFM"


def bisect(f, lo, hi, tol=1e-3):
    flo = f(lo)
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if f(mid) == flo:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def chern_fhs(g, band):
    """Lattice Chern number (Fukui, Hatsugai and Suzuki) of one particle band with the bosonic inner product
    <u|eta|v>.  The Bloch table uses site positions, so u(k + G) = diag(exp(i G.r)) u(k) closes the links across
    the zone boundary.  Integer as long as the band stays isolated and the grid resolves the smallest gap."""
    eta = np.diag(g.eta) if np.ndim(g.eta) == 2 else g.eta
    u = g.T[..., :, band]
    ph1 = np.exp(1j * (g.rhat @ g.b1)); ph2 = np.exp(1j * (g.rhat @ g.b2))
    u1 = np.roll(u, -1, axis=0); u1[-1] = u[0] * ph1          # u(k + b1/N)
    u2 = np.roll(u, -1, axis=1); u2[:, -1] = u[:, 0] * ph2    # u(k + b2/N)
    link = lambda a, b: np.einsum("...i,i,...i->...", np.conj(a), eta, b)
    U1 = link(u, u1); U2 = link(u, u2)
    U2s = np.roll(U2, -1, axis=0); U1s = np.roll(U1, -1, axis=1)          # U2(k + b1/N), U1(k + b2/N)
    F = np.angle(U1 * U2s * np.conj(U1s) * np.conj(U2))
    return float(np.sum(F) / (2 * np.pi))


PHI = 0.0     # in-plane angle of the spin-flop moments (radians from x): not fixed by the classical energy


def model_at(B, A=0.0):
    """Spin-wave model at field B.  In the spin-flop phase the classical energy does not fix the in-plane angle of
    the moments (the Ja terms of the three bonds add up to sum cos(theta + 2 phi) = 0), but the magnon bands and
    their Chern numbers depend on it; the paper's transitions (Table I) are reproduced with the moments along x
    (PHI = 0), so the state is relaxed from a spin flop at that angle."""
    m0 = C.model_from_config(cfg(B, A))                      # global classical state
    n = np.asarray(m0["directions"], float)
    if np.hypot(n[:, 0], n[:, 1]).max() <= 1e-4:              # AFM or polarized: no in-plane angle
        return m0
    rot = PHI - np.arctan2(n[0, 1], n[0, 0])                    # rotate the moments about z to phi_A = PHI:
    c_, s_ = np.cos(rot), np.sin(rot)                           # degenerate in energy, so still stationary
    n = n @ np.array([[c_, -s_, 0.0], [s_, c_, 0.0], [0.0, 0.0, 1.0]]).T
    c = cfg(B, A)
    c["lattice"] = dict(c["lattice"]); c["lattice"].pop("spins", None)
    c["lattice"]["directions"] = n.tolist(); c["lattice"]["relax"] = False      # stationary (build_model checks)
    return C.model_from_config(c)


def bands(B, A=0.0, n=N):
    m = model_at(B, A)
    g = QKTGrid(m, N=n, shift=0.5)
    L = g.L                                          # particles first, decreasing: index 0 upper, 1 lower band
    gap = float(np.min(L[..., 0] - L[..., 1]))
    return g, gap, chern_fhs(g, 1)


def main():
    t0 = time.time(); out = {}
    for A in (0.0, 0.1):                                                    # 1. critical fields
        b1 = bisect(lambda b: phase(b, A), 0.05, 4.0)
        b2 = bisect(lambda b: phase(b, A), 20.0, 24.0)
        out[f"B1m_A{A}"], out[f"B2m_A{A}"] = b1, b2
        print(f"A={A}: B1 = {b1:.4f} (Eq. 5: {REF.B1(A):.4f}),  B2 = {b2:.4f} (Eq. 6: {REF.B2(A):.4f})  "
              f"({time.time()-t0:.0f} s)", flush=True)
    Bs = np.unique(np.round(np.concatenate([np.geomspace(0.02, 25, 30 if QUICK else 120),
                                            np.linspace(0.3, 3.0, 0 if QUICK else 28)]), 5))
    out["B"] = Bs
    for A in (0.0, 0.1):                                                    # 2. field scan
        C1, gap, kap = [], [], []
        for B in Bs:
            try:
                g, gp, c1 = bands(B, A)
                k = [R.linear(g, T / REF.KELVIN_PER_MEV, "heat", "gradient")["hall"] / g.cell_area for T in TK]
            except np.linalg.LinAlgError:                                   # unstable at a grid point
                gp, c1, k = np.nan, np.nan, [np.nan] * len(TK)
            C1.append(c1); gap.append(gp)
            kap.append(np.array(k) * REF.KB_MEV_OVER_HBAR_W_PER_K / REF.INTERLAYER_M)    # W/(K m)
            print(f"A={A} B={B:8.4f}: C1 = {c1:+.3f}, gap = {gp:.2e}, kappa(1, 4.2, 15, 30 K) = "
                  f"{np.array2string(kap[-1], precision=3)} W/Km  ({time.time()-t0:.0f} s)", flush=True)
        out[f"C1_A{A}"], out[f"gap_A{A}"], out[f"kappa_A{A}"] = np.array(C1), np.array(gap), np.array(kap)
    # 3. topological transitions (A = 0): changes of the rounded Chern number between scan points, refined
    C1 = np.round(out["C1_A0.0"]); trans = []
    for i in range(len(Bs) - 1):
        if np.isfinite(C1[i]) and np.isfinite(C1[i + 1]) and C1[i] != C1[i + 1]:
            f = lambda b: int(np.round(bands(b, 0.0, N)[2]))
            trans.append(bisect(f, Bs[i], Bs[i + 1], tol=2e-3))
            print(f"topological transition near B = {trans[-1]:.4f} ({C1[i]:+.0f} -> {C1[i+1]:+.0f})", flush=True)
    out["B_t"] = np.array(trans)
    common.save(__file__, out, dict(model=BASE, TK=list(TK), N=N, field_convention="Bz_package = -g muB B (paper)"))
    print(f"done in {time.time()-t0:.0f} s")


if __name__ == "__main__":
    main()
