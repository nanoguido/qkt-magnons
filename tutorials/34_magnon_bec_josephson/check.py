"""Tutorial 34: magnon Bose-Einstein condensation and magnon Josephson effects (Python API, qinetic.analysis.bec).
Checks:
  * 2D gas (the monolayer of the input): k-grid density against the exact LSWT lattice series (Bessel functions);
    near the minimum n = -(m T / 2 pi) ln(1 - e^{(mu - E_min)/T}) (log slope), so n_c = infinity: no BEC at T > 0;
    on a finite grid n_c(N) grows by (m T / pi) ln 2 per doubling of N and the condensate fraction vanishes;
  * 3D gas (periodic stacking with the input's interlayer exchange): grid against the series, n_c ->
    zeta(3/2) m3 (T / 2 pi)^{3/2} with the first lattice correction, finite-grid n_c(N) and condensate fraction at
    n = 2 n_c (Richardson in 1/N) -> 1/2; the input film: subbands 2 JzS (1 - cos(n pi / L)), density per layer;
  * Josephson effects (Smerzi et al. 1997; Troncoso and Nunez 2014; Nakata et al. 2014): two-mode parameters of a
    weak link cut from the monolayer (K -> link JS / M, U_j -> U / M, U = 2K_a); dc current I = I_c sin(phi) on the
    lattice; plasma frequency 2K sqrt(1 + Lambda); self-trapping threshold Lambda_c; ac Josephson frequency
    sqrt(Delta_mu^2 + 4K^2) ~ Delta B for a field step; two-mode ODE and full lattice Gross-Pitaevskii."""
import copy
import os
import sys

import numpy as np
from scipy.optimize import brentq
from scipy.special import zeta

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.dirname(HERE))
from checks import Report  # noqa: E402

from qinetic.analysis import bec as B                                     # noqa: E402
from qinetic.inputs import config as C                                    # noqa: E402

cfg = C.load_raw(os.path.join(HERE, "input.toml"))
S = cfg["model"]["S"]
JS = abs(cfg["interaction"][0]["J"]) * S
JZS = abs(cfg["interaction"][1]["J"]) * S
KA, BZ = cfg["anisotropy"]["K"], cfg["field"]["Bz"]
L = cfg["layers"]["number"]
GAP = BZ - KA * (2 * S - 1)
m2 = 1 / (2 * JS)                                                          # E = GAP + JS k^2 near k = 0
m3 = m2 * np.sqrt(1 / (2 * JZS))                                           # sqrt(mx my mz) of the stacking

mono_cfg = copy.deepcopy(cfg)
del mono_cfg["layers"]
mono_cfg["interaction"] = [it for it in cfg["interaction"] if "layers" not in it]
mono = C.model_from_config(mono_cfg)
film = C.model_from_config(cfg)
T = 0.5                                                                    # temperature, units of |J| S

r = Report("Tutorial 34: magnon BEC and magnon Josephson effects")

# ------------------------------------------------------------------------------------------------ 1. 2D gas
bm = B.band_minimum(mono)
r.close("E_min (band minimum)", bm["E0"], GAP, atol=1e-12, source="B - K(2S - 1)")
r.close("mass m = sqrt(det M)", bm["m"], m2, rtol=1e-6, source="1 / (2 |J| S)")
gas = B.MagnonGas(mono, 200)
for x in (0.1, 0.02):
    r.close(f"2D n(mu), (E_min - mu)/T = {x}", gas.density_below(x * T, T), B.square_lattice_density(x * T, T, JS),
            rtol=1e-8, source="exact LSWT series")
slope = (B.square_lattice_density(1e-7 * T, T, JS) - B.square_lattice_density(1e-6 * T, T, JS)) / np.log(10)
r.close("2D dn / d ln(1/delta), delta -> 0", slope, m2 * T / (2 * np.pi), rtol=1e-5, source="-(mT/2pi) ln(1 - z)")
Tl = 0.02
ratio = B.square_lattice_density(1e-3 * Tl, Tl, JS) / B.parabolic_density_2d(GAP - 1e-3 * Tl, Tl, m2, GAP)
r.close(f"2D n / parabolic, T = {Tl}, delta = 1e-3 T", ratio, 1.0, atol=Tl / (8 * JS), source="closed form")
ncN = {N: B.MagnonGas(mono, N).critical_density(T) for N in (100, 200, 400)}
r.close("2D n_c(400) - n_c(200) (finite grid)", ncN[400] - ncN[200], m2 * T / np.pi * np.log(2), rtol=1e-3,
        source="(mT/pi) ln 2: no BEC as N -> inf")
n2d = 0.3
frac2 = {N: B.MagnonGas(mono, N).condensate(n2d, T)["fraction"] for N in (50, 100, 200, 400, 800)}
r.true(f"2D condensate fraction at n = {n2d}, N = 100 -> 800", frac2[100] > frac2[200] > frac2[400] > frac2[800],
       " -> ".join(f"{frac2[N]:.3f}" for N in (100, 200, 400, 800)), source="-> 0")

# ------------------------------------------------------------------------------------------------ 2. 3D gas, film
stack = B.ferromagnetic_stacking(JZS)
g3 = B.MagnonGas(mono, 80, perpendicular=stack, Nz=80)
r.close("3D n(mu), delta/T = 0.1", g3.density_below(0.1 * T, T), B.square_lattice_density(0.1 * T, T, JS, JZS),
        rtol=1e-7, source="exact LSWT series")
nc3 = B.square_lattice_density(0.0, T, JS, JZS)
for Tc_ in (0.01, 0.05):
    rat = B.square_lattice_density(0.0, Tc_, JS, JZS) / B.critical_density_3d(Tc_, m3)
    first = (Tc_ / (8 * JS) + Tc_ / (16 * JZS)) * zeta(2.5) / zeta(1.5)
    r.close(f"3D n_c / zeta(3/2) m3 (T/2pi)^1.5 - 1, T = {Tc_}", rat - 1, first, rtol=0.5 * Tc_,
            source="first lattice correction")
gN = {N: B.MagnonGas(mono, N, perpendicular=stack, Nz=N) for N in (40, 80)}
ncg = {N: g.critical_density(T) for N, g in gN.items()}
r.close("3D n_c, grids 40 and 80 (Richardson)", 2 * ncg[80] - ncg[40], nc3, rtol=1e-3, source="lattice series")
fr = {N: g.condensate(2 * nc3, T)["fraction"] for N, g in gN.items()}
r.close("3D condensate fraction at n = 2 n_c (Richardson)", 2 * fr[80] - fr[40], 0.5, atol=2e-3,
        source="1 - n_c/n")
nT = 0.002                                                                # T_c of the lattice at a low density
Tc_lat = brentq(lambda t_: B.square_lattice_density(0.0, t_, JS, JZS) - nT, 1e-3, 5.0, xtol=1e-14)
Tc_par = B.critical_temperature_3d(nT, m3)
c1 = (1 / (8 * JS) + 1 / (16 * JZS)) * zeta(2.5) / zeta(1.5)              # n_c = n_c^par (1 + c1 T): T_c shifts
r.close(f"3D T_c / parabolic - 1, n = {nT}", Tc_lat / Tc_par - 1, -2 / 3 * c1 * Tc_par, rtol=0.05,
        source="T_c = (2pi/m)(n/zeta(3/2))^(2/3), first correction")
TcN = {N: g.critical_temperature(0.02) for N, g in gN.items()}
r.close("3D T_c at n = 0.02, grids 40 and 80 (Richardson)", 2 * TcN[80] - TcN[40],
        brentq(lambda t_: B.square_lattice_density(0.0, t_, JS, JZS) - 0.02, 1e-3, 5.0), rtol=3e-3,
        source="lattice series; remainder O(N^-2): 2.1e-3, 5.5e-4 with 80, 160")
eps = GAP + 2 * JZS * (1 - np.cos(np.arange(L) * np.pi / L))
r.close(f"film of {L} layers: largest subband error at k = 0",
        np.abs(B.physical_energies(film, np.zeros((1, 2)))[0] - np.sort(eps)).max(), 0.0, atol=1e-12,
        source="2 JzS (1 - cos(n pi / L))")
gmono = B.MagnonGas(mono, 60)
nfilm = B.MagnonGas(film, 60).density_below(0.1 * T, T) / L
r.close("film density per layer, delta/T = 0.1", nfilm,
        np.mean([gmono.density_below(0.1 * T + e - GAP, T) for e in eps]), rtol=1e-12, source="subband sum")
n3d = B.square_lattice_density(0.1 * T, T, JS, JZS)
r.true("film -> 3D: n_film / n_3D - 1", nfilm > n3d, f"{nfilm / n3d - 1:.3f} (~ 2.4 / L)", source="O(1/L)")

# ------------------------------------------------------------------------------------------------ 3. Josephson
U = B.hartree_U_from_anisotropy(KA)
M, LINK = 10, 0.02                                                       # sites per block, weak-link factor
wl = B.weak_link_chain(mono, M, M, link=LINK)
H, left = wl["H"], wl["left"]
tm, info = B.two_mode_from_lattice(H, left, U)
wl_weak = B.weak_link_chain(mono, M, M, link=1e-3)
tmw, _ = B.two_mode_from_lattice(wl_weak["H"], wl_weak["left"], U)
r.close("K M / (link JS), link = 1e-3", tmw.K * M / (1e-3 * JS), 1.0, atol=6e-3, source="first order in the link")
r.close("U_1 M / U, link = 1e-3", tmw.U1 * M / U, 1.0, atol=1e-3, source="uniform block")
phis = np.linspace(-np.pi, np.pi, 41)
NT = 2.0
Ilat = np.array([B.link_current(H, left, B.lattice_initial(info, NT, 0.0, p)) for p in phis])
Ic_lat = Ilat[np.argmin(abs(phis - np.pi / 2))]
r.close("lattice I(phi) - I_c sin(phi), largest", np.abs(Ilat - Ic_lat * np.sin(phis)).max() / Ic_lat, 0.0,
        atol=1e-12, source="dc Josephson")
r.close("lattice I_c / 2K sqrt(N1 N2)", Ic_lat / tm.critical_current(NT), 1.0, atol=5e-3,
        source="two-mode, O(link)")
LAM = 2.0
NTp = tm.NT_for_Lambda(LAM)
wp = tm.plasma_frequency(NTp)
tp = np.linspace(0, 8 * 2 * np.pi / wp, 2500)
w_ode = B.oscillation_frequency(tp, tm.evolve(NTp, 0.005, 0.0, tp)["z"])
psi_p = B.lattice_gp(H, U, B.lattice_initial(info, NTp, 0.01, 0.0), tp)
w_lat = B.oscillation_frequency(tp, B.imbalance(left, psi_p))
r.close(f"plasma frequency, Lambda = {LAM}, two-mode ODE", w_ode, wp, rtol=2e-5, source="2K sqrt(1 + Lambda)")
r.close(f"plasma frequency, Lambda = {LAM}, lattice GP", w_lat, wp, rtol=2e-3, source="2K sqrt(1 + Lambda)")
for z0, ph0 in ((0.6, 0.0), (0.6, np.pi)):
    r.close(f"Lambda_c, z0 = {z0}, phi0 = {ph0:.2f} (ODE bisection)", B.self_trapping_threshold(z0, ph0, iters=32),
            B.TwoMode.lambda_c(z0, ph0), rtol=1e-8, source="Smerzi et al. 1997")
z0 = 0.9
lc = B.TwoMode.lambda_c(z0)
ts = np.linspace(0, 30 / tm.K, 1500)
runs = {}
for f in (0.8, 1.25):
    NTs = tm.NT_for_Lambda(f * lc)
    runs[f] = (tm.evolve(NTs, z0, 0.0, ts)["z"],
               B.imbalance(left, B.lattice_gp(H, U, B.lattice_initial(info, NTs, z0, 0.0), ts, rtol=1e-8)))
r.true(f"Lambda = 0.8 Lambda_c, z0 = {z0}: z changes sign (ODE, lattice)",
       runs[0.8][0].min() < 0 and runs[0.8][1].min() < 0,
       f"min z = {runs[0.8][0].min():.3f}, {runs[0.8][1].min():.3f}", source="Josephson oscillations")
r.true(f"Lambda = 1.25 Lambda_c: self-trapped (ODE, lattice)", runs[1.25][0].min() > 0 and runs[1.25][1].min() > 0,
       f"min z = {runs[1.25][0].min():.3f}, {runs[1.25][1].min():.3f}", source="MQST")
r.true("max magnons per site (dilute: << 2S)", NTs / (2 * M) < 0.1 * 2 * S, f"{NTs / (2 * M):.3f}",
       source="HP / GP validity")
dB = 0.02                                                                 # field step on the right block
wl_ac = B.weak_link_chain(mono, M, M, link=LINK, offset_right=dB)
tma, infa = B.two_mode_from_lattice(wl_ac["H"], wl_ac["left"], U, H_modes=H)
ta = np.linspace(0, 20 * 2 * np.pi / dB, 4000)
Ia = B.link_current(wl_ac["H"], wl_ac["left"], B.lattice_gp(wl_ac["H"], U, B.lattice_initial(infa, 1e-4, 0, 0), ta))
w_ac = B.oscillation_frequency(ta, Ia)
r.close(f"ac Josephson frequency, Delta B = {dB} (lattice GP)", w_ac, np.hypot(tma.E1 - tma.E2, 2 * tma.K),
        rtol=2e-4, source="sqrt(Delta mu^2 + 4K^2)")
r.close("  the same / Delta B", w_ac / dB, 1.0, atol=0.03, source="omega_J = g mu_B Delta B / hbar")

# ------------------------------------------------------------------------------------------------ figure
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from qinetic.exporters.figures import COLOR
    GRAY = "#8a8880"
    fig, ax = plt.subplots(2, 2, figsize=(9.0, 6.6))
    xs = np.logspace(-6, 0.5, 40)
    a = ax[0, 0]
    a.semilogx(xs, [B.square_lattice_density(x * T, T, JS) for x in xs], color=COLOR["spin"], label="2D lattice")
    a.semilogx(xs, [B.parabolic_density_2d(GAP - x * T, T, m2, GAP) for x in xs], "--", color=GRAY,
               label=r"$-\frac{mT}{2\pi}\ln(1-z)$")
    xg = np.array([0.02, 0.1, 0.5, 2.0])
    a.semilogx(xg, [gas.density_below(x * T, T) for x in xg], "o", color=COLOR["spin"], ms=4, label="k grid")
    a.semilogx(xs[xs > 1e-3], [B.square_lattice_density(x * T, T, JS, JZS) for x in xs[xs > 1e-3]],
               color=COLOR["heat"], label="3D (stacked) lattice")
    a.axhline(nc3, color=COLOR["heat"], ls=":", lw=1, label=r"3D $n_c$")
    a.set_xlabel(r"$(E_{\min}-\mu)/T$"); a.set_ylabel(r"$n$ (per site)"); a.legend(fontsize=7)
    a.set_title(f"magnon density, T = {T}", fontsize=9)
    a = ax[0, 1]
    Ns = sorted(frac2)
    a.semilogx(Ns, [frac2[N] for N in Ns], "o-", color=COLOR["spin"], label=f"2D, n = {n2d}")
    N3 = (20, 40, 80, 120)
    a.semilogx(N3, [B.MagnonGas(mono, N, perpendicular=stack, Nz=N).condensate(2 * nc3, T)["fraction"] for N in N3],
               "s-", color=COLOR["heat"], label=r"3D, $n = 2n_c$")
    a.axhline(0.5, color=GRAY, ls="--", label=r"$1-n_c/n$")
    a.set_xlabel(r"grid N ($N^2$ cells in 2D, $N^3$ in 3D)"); a.set_ylabel("condensate fraction"); a.legend(fontsize=7)
    a.set_title("finite-size condensate", fontsize=9)
    a = ax[1, 0]
    sel = 2 * tm.K * ts <= 25
    for f in (0.8, 1.25):
        a.plot(2 * tm.K * ts[sel], runs[f][1][sel], color=COLOR["spin"] if f < 1 else COLOR["light"],
               label=rf"lattice GP, $\Lambda$ = {f}$\Lambda_c$")
        a.plot(2 * tm.K * ts[sel], runs[f][0][sel], "--", color=GRAY, lw=1)
    a.plot([], [], "--", color=GRAY, lw=1, label="two-mode ODE")
    a.set_ylim(-1.0, 1.45)
    a.set_xlabel(r"$2Kt/\hbar$"); a.set_ylabel(r"$z = (N_1-N_2)/N_T$"); a.legend(fontsize=7, ncol=3, loc="upper center")
    a.set_title("Josephson oscillations and self-trapping", fontsize=9)
    a = ax[1, 1]
    a.plot(phis, Ilat / tm.critical_current(NT), "o", color=COLOR["spin"], ms=3, label="lattice link current")
    a.plot(phis, np.sin(phis), "--", color=GRAY, label=r"$\sin\Delta\phi$")
    a.set_xlabel(r"$\Delta\phi$"); a.set_ylabel(r"$I / 2K\sqrt{N_1N_2}$"); a.legend(fontsize=7, loc="upper left")
    a.set_title(rf"dc Josephson; ac: $\omega_J/\Delta B$ = {w_ac / dB:.4f}", fontsize=9)
    fig.tight_layout()
    path = os.path.join(ROOT, "docs", "images", "tutorial_34_bec_josephson.png")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"figure: {path}")
except ImportError:
    pass

r.finish()
