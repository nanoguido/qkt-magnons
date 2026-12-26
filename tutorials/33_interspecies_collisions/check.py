"""Tutorial 33: collisions between species (engines/interspecies.py, models/vertices.py), through the Python API.

The magnet of input.toml (square ferromagnet, D = |J| S = 0.2, gap 0.02) scatters
  (1) electrons, by the s-d exchange -J_sd S.s (one-magnon spin flips: an up electron absorbs a magnon);
  (2) phonons, by the exchange striction J(r) = J + J' (r - a) (one-phonon, magnon-number-conserving vertex).
Every number is compared with an exact identity, a closed form, or an independent quadrature of the same
golden-rule integral (exact delta function: the energy shell is found by root finding in polar coordinates around
the scattered mode, with dispersions and vertices written here from scratch, not from the package):

  * electron-magnon rate of an up electron on the Fermi surface, 1/tau(T): vs the quadrature, and vs the
    quasi-elastic closed form (Fermi velocity v_F, delta(v_F . q) -> 2/(v_F q), |g|^2 = J_sd^2 S/2, A_c = 1):
        1/tau = (J_sd^2 S / (2 pi v_F)) int_0^inf dq [N(w_q) + f(w_q)],   N + f = 1/sinh(w/T),  w = Delta + D q^2
              = (J_sd^2 S / (2 pi v_F)) sqrt(pi T / D) sum_{j>=0} e^{-(2j+1) Delta/T} / sqrt(2j+1)
    activated, sqrt(T) e^{-Delta/T}, for T << Delta;  linear, (pi/2) T / sqrt(D Delta), for Delta << T.
  * magnon-phonon rate of a magnon at k = (0.8, 0) (faster than sound: Cherenkov emission allowed): vs the
    quadrature at T -> 0 (spontaneous emission) and finite T; equipartition 1/tau ~ T for T >> the energies involved;
    a magnon slower than the transverse sound (k = 0.2) cannot emit: 1/tau(T -> 0) = 0 (kinematics).
  * the linearized collision operator on a common grid: symmetric, positive semidefinite (H theorem); conserves
    electron number, total S^z and crystal momentum (normal processes) exactly, the energy as sigma -> 0;
    single-mode rates = C_ii / w_i; detailed balance of the Bose/Fermi factors on shell.
  * magnon drag: Onsager reciprocity drag thermopower <-> drag Peltier (L^{e, Q_m} = L^{Q_m, e}), the weak-coupling
    closed form -tau_e tau_m V_e.C_em.V_m / (N A_c T), and drag -> 0 with the magnon relaxation time.

Writes docs/images/tutorial_33_interspecies.png."""
import os
import sys
import time
import warnings

import numpy as np
from scipy.integrate import IntegrationWarning, quad

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from checks import Report, results_folder, inputs, ROOT  # noqa: E402

# the shell integrand has integrable 1/sqrt edges where the shell is tangent to a circle |q| = const; quad reaches
# its relative tolerance only to ~1e-6 there, far below the 1 % comparisons below
warnings.simplefilter("ignore", IntegrationWarning)
out = results_folder("tutorial_33")
HERE = os.path.dirname(os.path.abspath(__file__))
cfg = inputs(out if os.path.isfile(os.path.join(out, "input.toml")) else HERE)

from qinetic.inputs import config as C                         # noqa: E402
from qinetic.models.lattice import Lattice                     # noqa: E402
from qinetic.models.quadratic import build_quadratic           # noqa: E402
from qinetic.models.phonons import build_phonons, spring_block  # noqa: E402
from qinetic.models import vertices as V                       # noqa: E402
from qinetic.engines import interspecies as IS                 # noqa: E402
from qinetic.engines.statistics import bose, fermi             # noqa: E402

# ------------------------------------------------------------------ partners and couplings (not TOML tables yet)
T_HOP, MU, J_SD = 1.0, -3.0, 0.05                 # electrons: hopping, chemical potential, s-d exchange
K_L, K_T, MASS, DJ = 0.04, 0.01, 1.0, 0.5         # phonons: springs, mass; exchange striction dJ/dr
N_RATE, A_SMEAR = 1000, 0.5                       # boson grid of the single-mode rates; adaptive width factor
N_GRID, T_GRID = 32, 0.1                          # common grid of the collision operator and the drag

mag = C.model_from_config(cfg)
S = cfg["model"]["S"]; J = -cfg["interaction"][0]["J"]; GAP = cfg["field"]["Bz"]
D = J * S
D_SD = J_SD * S                                   # mean-field splitting of the electron bands
lat2 = Lattice(np.array([1.0, 0.0]), np.array([0.0, 1.0]), np.array([[0.0, 0.0], [0.0, 0.0]]))
el = build_quadratic(lat2, onsite=[(0, -D_SD / 2), (1, D_SD / 2)],
                     hoppings=[(o, o, a, b, -T_HOP) for o in (0, 1) for a, b in ((1, 0), (0, 1))],
                     charges={"charge": [-1, -1], "sz": [0.5, -0.5]}, statistics="fermi", mu=MU)
SZ = np.diag([0.5, -0.5])                         # resolves the spin-degenerate bands (band 0 = up, 1 = down)
ph = build_phonons(mag.lattice, [MASS], [(0, 0, a, b, spring_block([a, b], kL=K_L, kT=K_T))
                                         for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1))], directions="xy")
v_em = V.sd_exchange(el, mag, J_SD, S)
v_mp = V.exchange_striction(mag, ph, DJ, S, [(0, 0, 1, 0), (0, 0, 0, 1)])


# ------------------------------------------------------------------ independent quadrature of a golden-rule shell
def shell_integral(F, h, qmax, points=(), nth=4000):
    """(1/(2 pi)^2) int d^2q h(q, th) delta(F(q, th)) = (1/(2 pi)^2) int q dq sum_{roots th} h / |d_th F|.
    F, h vectorized in th; roots bracketed on nth angles and bisected."""
    th = np.linspace(0.0, 2 * np.pi, nth + 1)

    def inner(q):
        f = F(q, th)
        i = np.nonzero(np.sign(f[:-1]) * np.sign(f[1:]) < 0)[0]
        if len(i) == 0:
            return 0.0
        a, b, fa = th[i], th[i + 1], f[i]
        for _ in range(55):
            c = 0.5 * (a + b); fc = F(q, c); left = np.sign(fc) == np.sign(fa)
            a, fa, b = np.where(left, c, a), np.where(left, fc, fa), np.where(left, b, c)
        t = 0.5 * (a + b); e = 1e-7
        return q * np.sum(h(q, t) / np.abs((F(q, t + e) - F(q, t - e)) / (2 * e)))
    pts = sorted(p for p in points if 0 < p < qmax)
    edges = [1e-9] + pts + [qmax]
    return sum(quad(inner, x0, x1, limit=400, epsrel=1e-8)[0] for x0, x1 in zip(edges[:-1], edges[1:])) \
        / (2 * np.pi) ** 2


# ------------------------------------------------------------------ (1) electron-magnon
eps = lambda kx, ky: -2 * T_HOP * (np.cos(kx) + np.cos(ky)) - MU          # spinless band, from mu
w_m = lambda qx, qy: 2 * D * (2 - np.cos(qx) - np.cos(qy)) + GAP           # magnons (the input's Heisenberg FM)
kF = np.arccos((-MU - D_SD / 2 - 2 * T_HOP) / (2 * T_HOP))                  # up Fermi point along x
vF = 2 * T_HOP * np.sin(kF)


def em_quadrature(T):
    """Up electron at (kF, 0) absorbs a magnon q and flips down: delta(eps(k+q) + D_SD/2 - w(q)), |g|^2 = J^2 S/2,
    factor N(w) + f(w) on shell (eps_up(k) = 0)."""
    F = lambda q, t: eps(kF + q * np.cos(t), q * np.sin(t)) + D_SD / 2 - w_m(q * np.cos(t), q * np.sin(t))
    hfun = lambda q, t: (2 * np.pi * J_SD ** 2 * S / 2) * (bose(w_m(q * np.cos(t), q * np.sin(t)), T)
                                                            + fermi(w_m(q * np.cos(t), q * np.sin(t)), T))
    return shell_integral(F, hfun, min(2 * kF, 14 * np.sqrt(T / D) + 0.2), points=[abs(D_SD - GAP) / vF])


def em_closed(T):
    j = np.arange(400)
    return J_SD ** 2 * S / (2 * np.pi * vF) * np.sqrt(np.pi * T / D) * np.sum(np.exp(-(2 * j + 1) * GAP / T)
                                                                               / np.sqrt(2 * j + 1))


r = Report("Tutorial 33: collisions between species (electron-magnon, magnon-phonon, magnon drag)")
t0 = time.time()
Bm = IS.Bands(mag, N_RATE)
T_EM = np.array([0.004, 0.006, 0.01, 0.02, 0.04])
em = {}
for T in T_EM:
    eng = IS.carrier_rate_at(el, [kF, 0.0], 0, Bm, v_em, T, sigma=1e-4, resolve=SZ, adaptive=A_SMEAR)["total"]
    em[T] = (eng, em_quadrature(T), em_closed(T))
    r.close(f"e-m: 1/tau of an up electron at k_F, T = {T:g}", eng, em[T][1], rtol=0.01,
            source="quadrature, exact delta")
for T in (0.004, 0.04):
    r.close(f"e-m: quadrature vs quasi-elastic closed form, T = {T:g}", em[T][1], em[T][2], rtol=0.03,
            source="sqrt(pi T/D) sum e^{-(2j+1)Delta/T}/sqrt(2j+1)")
s_act = -np.log(em[0.006][0] * np.sqrt(0.004) / (em[0.004][0] * np.sqrt(0.006))) / (1 / 0.006 - 1 / 0.004)
r.close("e-m: activation energy d ln(tau^-1 T^-1/2) / d(-1/T), T << gap", s_act, GAP, rtol=0.03,
        source="magnon gap Bz (activated law)")
print(f"electron-magnon rates: {time.time() - t0:.1f} s")

# ------------------------------------------------------------------ (2) magnon-phonon
t0 = time.time()


def phonon(qx, qy, mode):
    """Square lattice, nearest-neighbour springs: the dynamical matrix is diagonal, polarizations x (mode 0) and y."""
    sx, sy = 2 * np.sin(qx / 2) ** 2, 2 * np.sin(qy / 2) ** 2
    w2 = 2 * (K_L * sx + K_T * sy) / MASS if mode == 0 else 2 * (K_T * sx + K_L * sy) / MASS
    return np.sqrt(w2)


def g2_mp(kx, ky, qx, qy, mode):
    """|g|^2 = |S J' sum_d (e^{i q.d} - 1)(1 - e^{i k.d})(1 - e^{-i (k+q).d}) (d . e_mode) / sqrt(2 m w)|^2."""
    d, qd, kd = (1.0, 0.0) if mode == 0 else (0.0, 1.0), qx if mode == 0 else qy, kx if mode == 0 else ky
    g = S * DJ * (np.exp(1j * qd) - 1) * (1 - np.exp(1j * kd)) * (1 - np.exp(-1j * (kd + qd)))
    return np.abs(g) ** 2 / (2 * MASS * phonon(qx, qy, mode))


def mp_quadrature(k, T):
    """Absorption k + q -> k + q (factor N - n(E + w)) and emission k -> k - q + q (factor 1 + N + n(E - w))."""
    kx, ky = k; Ek = w_m(kx, ky); tot = 0.0
    for mode in (0, 1):
        for sgn in (1, -1):
            def F(q, t, sgn=sgn, mode=mode):
                qx, qy = q * np.cos(t), q * np.sin(t)
                return (w_m(kx + qx, ky + qy) - Ek if sgn > 0 else Ek - w_m(kx - qx, ky - qy)) - phonon(qx, qy, mode)

            def hfun(q, t, sgn=sgn, mode=mode):
                qx, qy = q * np.cos(t), q * np.sin(t); w = phonon(qx, qy, mode)
                if sgn > 0:
                    return 2 * np.pi * g2_mp(kx, ky, qx, qy, mode) * (bose(w, T) - bose(Ek + w, T))
                return 2 * np.pi * g2_mp(kx - qx, ky - qy, qx, qy, mode) * (1 + bose(w, T) + bose(Ek - w, T))
            tot += shell_integral(F, hfun, np.pi)
    return tot


def mp_classical_slope(k):
    """lim T -> inf of (1/tau)/T: every Bose factor N(x) -> T/x."""
    kx, ky = k; Ek = w_m(kx, ky); tot = 0.0
    for mode in (0, 1):
        for sgn in (1, -1):
            def F(q, t, sgn=sgn, mode=mode):
                qx, qy = q * np.cos(t), q * np.sin(t)
                return (w_m(kx + qx, ky + qy) - Ek if sgn > 0 else Ek - w_m(kx - qx, ky - qy)) - phonon(qx, qy, mode)

            def hfun(q, t, sgn=sgn, mode=mode):
                qx, qy = q * np.cos(t), q * np.sin(t); w = phonon(qx, qy, mode)
                if sgn > 0:
                    return 2 * np.pi * g2_mp(kx, ky, qx, qy, mode) * (1 / w - 1 / (Ek + w))
                return 2 * np.pi * g2_mp(kx - qx, ky - qy, qx, qy, mode) * (1 / w + 1 / (Ek - w))
            tot += shell_integral(F, hfun, np.pi)
    return tot


Bp = IS.Bands(ph, N_RATE)
K_FAST, K_SLOW = (0.8, 0.0), (0.2, 0.0)
T_MP = np.array([1e-4, 0.02, 0.05, 0.1, 0.2])
mp = {}
for T in T_MP:
    eng = IS.carrier_rate_at(mag, K_FAST, 0, Bp, v_mp, T, sigma=1e-4, adaptive=A_SMEAR)["total"]
    mp[T] = (eng, mp_quadrature(K_FAST, T))
    r.close(f"m-p: 1/tau of the magnon k = 0.8, T = {T:g}", eng, mp[T][1], rtol=0.01,
            source="quadrature, exact delta" + (" (Cherenkov emission)" if T < 1e-3 else ""))
T_HI = 2.0
hi = IS.carrier_rate_at(mag, K_FAST, 0, Bp, v_mp, T_HI, sigma=1e-4, adaptive=A_SMEAR)["total"]
slope = mp_classical_slope(K_FAST)
r.close(f"m-p: (1/tau)/T at T = {T_HI:g} (equipartition)", hi / T_HI, slope, rtol=0.03,
        source="classical limit N -> T/w, quadrature")
# below the Cherenkov threshold the shell shrinks to the cone apex q = 0: what remains is the smearing of the first
# grid points around q = 0, which vanishes as (grid step)^2
slow = IS.carrier_rate_at(mag, K_SLOW, 0, Bp, v_mp, 1e-4, sigma=1e-4, adaptive=A_SMEAR)["total"]
slow2 = IS.carrier_rate_at(mag, K_SLOW, 0, IS.Bands(ph, N_RATE // 2), v_mp, 1e-4, sigma=1e-4,
                           adaptive=A_SMEAR)["total"]
r.true("m-p: magnon slower than sound (2 D k < c_T): 1/tau(T -> 0) = 0", slow < 1e-6 * mp[1e-4][0],
       f"{slow / mp[1e-4][0]:.1e} of k = 0.8", source="Cherenkov threshold")
r.close("m-p: that residue, grid N vs N/2 (a grid artifact ~ dq^2)", slow / slow2, 0.25, rtol=0.1,
        source="(1/2)^2")
print(f"magnon-phonon rates: {time.time() - t0:.1f} s")

# ------------------------------------------------------------------ (3) the collision operator on a common grid
t0 = time.time()
A = IS.Bands(el, N_GRID, shift=0.5, resolve=SZ)
B = IS.Bands(mag, N_GRID)
coll = IS.Interspecies(A, B, v_em, sigma=0.02, adaptive=A_SMEAR, normal_only=True)
Cop = coll.operator(T_GRID).toarray()
scale = np.abs(Cop).max()
r.close("operator: max |C - C^T| / max |C|", np.abs(Cop - Cop.T).max() / scale, 0.0, atol=1e-15,
        source="symmetric")
r.true("operator: positive semidefinite (H theorem)", np.linalg.eigvalsh(Cop).min() > -1e-12 * scale,
       f"min eigenvalue {np.linalg.eigvalsh(Cop).min() / scale:.1e}", source="C = sum P e e^T")
p = coll.momenta()
for name, x in (("electron number", coll.stack(1.0, None)),
                ("total S^z", coll.stack(A.charge(SZ), B.charge(mag.species.charges["spin"]))),
                ("crystal momentum x", p[:, 0]), ("crystal momentum y", p[:, 1])):
    r.close(f"operator: |C x| / (|C| |x|), x = {name}", np.abs(Cop @ x).max() / (scale * np.abs(x).max()), 0.0,
            atol=1e-14, source="conserved per process")
def energy_residual(c):
    """||C E|| / (||C||_F ||E||): the energy is conserved on shell; the mismatch E_f - E_i - w within the delta width
    leaves a residual of order (width)^2 (first moment of a symmetric Gaussian over a smooth shell)."""
    Cx = c.operator(T_GRID); E = c.energies()
    return np.linalg.norm(Cx @ E) / (np.sqrt(Cx.multiply(Cx).sum()) * np.linalg.norm(E))


res_E = energy_residual(coll)
A2, B2 = IS.Bands(el, 2 * N_GRID, shift=0.5, resolve=SZ), IS.Bands(mag, 2 * N_GRID)
res_E2 = energy_residual(IS.Interspecies(A2, B2, v_em, sigma=0.01, adaptive=A_SMEAR, normal_only=True))
r.close(f"operator: energy residual ({res_E:.1e} on {N_GRID}^2), ratio grid {2 * N_GRID} / {N_GRID} (width / 2)",
        res_E2 / res_E, 0.25, rtol=0.2, source="exact on shell; ~ width^2")
GA, GB = coll.rates(T_GRID); w = coll.weights(T_GRID); dg = np.diag(Cop)
up = np.zeros_like(A.E, bool); up[:, 0] = True; up = up.ravel()
r.close("single-mode rates = C_ii / w_i (up electrons, magnons)",
        max(np.abs(dg[:coll.nA][up] - (GA.ravel() * w[:coll.nA])[up]).max(),
            np.abs(dg[coll.nA:] - GB.ravel() * w[coll.nA:]).max()) / dg.max(), 0.0, atol=1e-14,
        source="linearized golden rule")
# energies within a few T of mu (Fermi) so that 1 - f is not lost to round-off (it enters relative to f_i N (1 - f_f))
db = max(np.abs(IS.flux_imbalance(Ei, 0.05, Ei + 0.05, 0.03, s)).max()
         for s, Ei in ((1, np.linspace(0.01, 0.3, 7)), (-1, np.linspace(-0.1, 0.1, 7))))
r.close("detailed balance f_i N (1+s f_f) = f_f (1+s f_i)(1+N) on shell", db, 0.0, atol=1e-13,
        source="Bose and Fermi")

# ------------------------------------------------------------------ (4) magnon drag
TAU_E, TAU_M = 10.0, 5.0
ch = {"charge": coll.stack(-1.0, None), "heat_e": coll.stack(A.E, None), "heat_m": coll.stack(None, B.E)}
names, L = IS.coupled_response(coll, T_GRID, TAU_E, TAU_M, ch)
iC, iM = names.index("charge"), names.index("heat_m")
r.close("drag Onsager: L^{e,Q_m}_xx = L^{Q_m,e}_xx", L[iC, 0, iM, 0], L[iM, 0, iC, 0], rtol=1e-10,
        source="drag thermopower = drag Peltier / T")
r.close("drag Onsager: full 6 x 6 matrix, max |L - L^T| / max |L|",
        np.abs(L.reshape(6, 6) - L.reshape(6, 6).T).max() / np.abs(L).max(), 0.0, atol=1e-12, source="")
lo = IS.drag_leading_order(coll, T_GRID, TAU_E, TAU_M, -np.ones_like(A.E), B.E)
r.close("drag vs weak-coupling closed form", L[iC, 0, iM, 0], lo, rtol=0.01,
        source="-tau_e tau_m V_e.C_em.V_m/(N A_c T)")
_, L0 = IS.coupled_response(coll, T_GRID, TAU_E, 0.0, ch)
_, Ls = IS.coupled_response(coll, T_GRID, TAU_E, TAU_M / 10, ch)
r.close("drag with magnons in equilibrium (tau_m = 0)", L0[iC, 0, iM, 0], 0.0, atol=1e-300, source="exact")
r.close("drag(tau_m / 10) / drag(tau_m)", Ls[iC, 0, iM, 0] / L[iC, 0, iM, 0], 0.1, rtol=0.01,
        source="linear in the magnon lifetime")
S_drag = L[iC, 0, iM, 0] / (T_GRID * L[iC, 0, iC, 0])
print(f"magnon-drag thermopower S_drag = {S_drag:.3e} k_B/e (grid {N_GRID}^2, T = {T_GRID}); "
      f"operator and drag: {time.time() - t0:.1f} s")

# ------------------------------------------------------------------ figure
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from qinetic.exporters.figures import COLOR
    GRAY = "#8a8880"
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.0))
    a = ax[0]
    Tf = np.geomspace(0.003, 0.06, 80)
    a.plot(Tf, [em_closed(t) for t in Tf], "-", color=GRAY, lw=1.2, label="closed form (quasi-elastic)")
    a.plot(Tf, J_SD ** 2 * S / (2 * np.pi * vF) * np.sqrt(np.pi * Tf / D) * np.exp(-GAP / Tf), ":", color=GRAY,
           lw=1, label=r"$\sqrt{T}\,e^{-\Delta/T}$")
    a.plot(Tf, J_SD ** 2 * S * Tf / (4 * vF * np.sqrt(D * GAP)), "--", color=GRAY, lw=1, label=r"$\propto T$")
    a.plot(T_EM, [em[t][1] for t in T_EM], "s", mfc="none", color="#222222", ms=6,
           label="quadrature")
    a.plot(T_EM, [em[t][0] for t in T_EM], "o", color=COLOR["spin"], ms=3.5, label="Qinetic")
    a.set_xscale("log"); a.set_yscale("log"); a.set_ylim(1e-8, 3e-4)
    a.set_xlabel(r"$k_BT/t$"); a.set_ylabel(r"$\hbar/\tau$ (up electron at $k_F$)")
    a.set_title("electron-magnon (s-d)", fontsize=9); a.legend(fontsize=7)
    a = ax[1]
    Tq = np.geomspace(5e-5, 3.0, 50)
    a.plot(Tq, np.full_like(Tq, mp[1e-4][1]), ":", color=GRAY, lw=1, label=r"spontaneous Cherenkov ($T\to0$)")
    a.plot(Tq, slope * Tq, "--", color=GRAY, lw=1, label=r"equipartition $\propto T$")
    a.plot(T_MP, [mp[t][1] for t in T_MP], "s", mfc="none", color="#222222", ms=6, label="quadrature")
    a.plot(list(T_MP) + [T_HI], [mp[t][0] for t in T_MP] + [hi], "o", color=COLOR["heat"], ms=3.5, label="Qinetic")
    a.set_xscale("log"); a.set_yscale("log"); a.set_ylim(0.01, 20)
    a.set_xlabel(r"$k_BT/t$"); a.set_ylabel(r"$\hbar/\tau$ (magnon $k = 0.8$)")
    a.set_title("magnon-phonon (exchange striction)", fontsize=9); a.legend(fontsize=7)
    fig.tight_layout()
    path = os.path.join(ROOT, "docs", "images", "tutorial_33_interspecies.png")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"figure: {path}")
except ImportError:
    pass

r.finish()
