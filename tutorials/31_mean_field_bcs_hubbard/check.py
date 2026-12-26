"""Tutorial 31: self-consistent mean field of the Hubbard model, H = H_kin + U sum_i n_i,up n_i,down, on the square
lattice (t = 1).  qinetic.models.meanfield iterates the mean fields on a k grid; every check below is computed
independently from the exact square-lattice density of states per spin and site,
    rho(eps) = K(1 - eps^2/16) / (2 pi^2 t)      (K the complete elliptic integral, parameter m = k^2),
by one-dimensional quadrature (no k grid), or from a closed form.  Checks:
  * BCS (U = -1.5, mu = -1, reduced BCS Hamiltonian: Hartree shift absorbed into mu):
      Delta(0), T_c and Delta(T) vs the gap equation 1 = |U| int rho(eps) tanh(E/2T) / (2E), E = sqrt(xi^2 + Delta^2);
      2 Delta(0) / T_c vs the weak-coupling value 2 pi e^{-gamma} = 3.5278 (BCS 1957);  Delta(T)/Delta(0) vs the
      universal BCS curve, ln(Delta_0/Delta) = 2 int_0^inf dxi f(E)/E (constant DOS), whose T -> T_c limit is
      Delta = sqrt(8 pi^2 / 7 zeta(3)) T_c sqrt(1 - T/T_c) = 3.063 T_c sqrt(1 - T/T_c) (Tinkham, Ch. 3);
      Omega_s and Omega_n vs the DOS integrals, the condensation energy vs -rho(E_F) Delta^2 / 2 (Tinkham, Ch. 3);
      the Bogoliubov energies on the Fermi surface, +-Delta exactly.
  * Stoner ferromagnet (U > 0, n = 0.7 electrons per site, T = 0.05): critical U from the linearized self-consistency
    vs 1 / chi_0(T) and vs 1 / rho(E_F) (Stoner criterion U rho(E_F) = 1); the Landau coefficient
    3 rho'^2 - rho rho'' < 0 predicts a first-order transition: a ferromagnetic solution coexists with the stable
    paramagnet below U_c; the moment vs the Hartree equations solved with the DOS.
  * Neel antiferromagnet at half filling (two-site cell): staggered moment m vs 1 = U int rho tanh(E/2T) / (2E),
    E = sqrt(eps^2 + (U m / 2)^2); the single-particle gap U m; T_N (Hirsch, PRB 31, 4403 (1985))."""
import copy
import os
import sys

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import ellipkm1, zeta

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from checks import Report, results_folder, inputs, save_figure, style  # noqa: E402

out = results_folder("tutorial_31")
HERE = os.path.dirname(os.path.abspath(__file__))
cfg = inputs(out if os.path.isfile(os.path.join(out, "input.toml")) else HERE)

from qinetic import QKTGrid                                    # noqa: E402
from qinetic.inputs import config as C                         # noqa: E402
from qinetic.models import meanfield as MF                      # noqa: E402

# ------------------------------------------------------------------ mean-field parameters (not yet a TOML table)
U_BCS, N_BCS = -1.5, 240             # attractive U; k grid
N_FM, T_FM, FILL_FM = 200, 0.05, 0.7  # Stoner: k grid, temperature, electrons per site
U_AF, U_AF2, N_AF = 4.0, 2.0, 120     # Neel: U at T = 0, U of the T scan, k grid of the two-site cell
MIXING = 0.5                          # linear mixing x <- (1 - a) x + a x_out (BCS: a = 1, the gap map is monotone)

t = -cfg["hopping"][0]["bonds"][0][4]
mu = cfg["model"]["mu"]
kin = C.model_from_config(cfg)


# ------------------------------------------------------------------ independent: exact DOS and quadrature
def rho(e):
    """Square-lattice density of states per spin and site, int rho = 1 (log van Hove singularity at e = 0)."""
    e = np.asarray(e, float) / t
    return np.where(np.abs(e) < 4, ellipkm1(np.maximum((e / 4) ** 2, 1e-300)), 0.0) / (2 * np.pi ** 2 * t)


def eps_integral(h, center, s, points=()):
    """int_{-4t}^{4t} d eps h(eps), with eps = center + s sinh(u): resolves the peak of width s around `center`;
    breakpoints at the band edges, the van Hove energy 0 and `points`."""
    to_u = lambda e: np.arcsinh((e - center) / s)
    br = sorted({to_u(-4 * t), to_u(4 * t), to_u(0.0)} | {to_u(p) for p in points})
    g = lambda u: h(center + s * np.sinh(u)) * s * np.cosh(u)
    return sum(quad(g, a, b, limit=500, epsabs=1e-13, epsrel=1e-10)[0] for a, b in zip(br[:-1], br[1:]))


def gap_sum(D, T, center):
    """int rho(eps) tanh(E/2T) / (2E), E = sqrt((eps - center)^2 + D^2) (T = 0: tanh = 1)."""
    def h(e):
        E = np.sqrt((e - center) ** 2 + D ** 2)
        return rho(e) * (1.0 if T == 0 else np.tanh(E / (2 * T))) / (2 * E)
    return eps_integral(h, center, max(D, T, 1e-12))


def dos_gap(U, T, center):
    return brentq(lambda D: abs(U) * gap_sum(D, T, center) - 1, 1e-6, 8 * t, xtol=1e-15, rtol=1e-14)


def dos_tc(U, center):
    return brentq(lambda T: abs(U) * gap_sum(0.0, T, center) - 1, 1e-5, 4 * t, xtol=1e-15, rtol=1e-14)


def universal_gap(tr):
    """Weak-coupling BCS Delta/T_c at T/T_c = tr (constant DOS, infinite cutoff):
    ln(Delta_0/Delta) = 2 int_0^inf dxi f(E)/E,  Delta_0 = pi e^{-gamma} T_c."""
    D0 = np.pi * np.exp(-np.euler_gamma)
    def eq(D):
        E = lambda x: np.sqrt(x * x + D * D)
        I = quad(lambda x: 2.0 * MF.fermi_occupation(E(x), tr) / E(x), 0, 60 * tr,
                 limit=400, epsabs=1e-13, epsrel=1e-11)[0]
        return np.log(D0 / D) - I
    return brentq(eq, 1e-8, D0, xtol=1e-15)


r = Report("Tutorial 31: self-consistent mean field, BCS superconductor, Stoner and Neel magnets")

# ================================================================== 1. attractive U: BCS
bcs0 = MF.solve(kin, U_BCS, 0.0, "bcs", N=N_BCS, hartree=False, mixing=1.0, tol=1e-11)
D0 = bcs0.delta[0]
Tc = MF.critical_temperature(kin, U_BCS, "bcs", 0.2 * D0, D0, N=N_BCS, hartree=False)
D0_dos, Tc_dos = dos_gap(U_BCS, 0.0, mu), dos_tc(U_BCS, mu)
r.true(f"BCS U = {U_BCS:g}: converged ({bcs0.iterations} iterations)", bcs0.converged, f"error {bcs0.error:.1e}")
r.close("Delta(0)", D0, D0_dos, rtol=1e-5, source="gap equation, lattice DOS")
r.close("T_c (linearized self-consistency)", Tc, Tc_dos, rtol=1e-6, source="1 = |U| int rho tanh(xi/2T)/2xi")
ratio_bcs = 2 * np.pi * np.exp(-np.euler_gamma)
r.close("2 Delta(0) / T_c", 2 * D0 / Tc, ratio_bcs, rtol=0.01, source="2 pi e^-gamma, BCS 1957")
r.close("2 Delta(0) / T_c, same from the lattice DOS", 2 * D0 / Tc, 2 * D0_dos / Tc_dos, rtol=1e-5,
        source="the deviation is the lattice DOS")
ratios = [2 * dos_gap(U, 0.0, mu) / dos_tc(U, mu) for U in (2.0, 1.5, 1.2, 1.0)]
r.true("lattice DOS: 2 Delta/T_c -> 3.528 as |U| -> 0 (|U| = 2, 1.5, 1.2, 1)",
       np.all(np.diff(np.abs(np.array(ratios) - ratio_bcs)) < 0) and abs(ratios[-1] / ratio_bcs - 1) < 5e-4,
       ", ".join(f"{x:.4f}" for x in ratios), source="weak coupling")

prev = bcs0
gaps = [(0.0, D0)]                                             # (T / T_c, Delta) of the self-consistent runs
for tr in (0.5, 0.8, 0.9):
    res = MF.solve(kin, U_BCS, tr * Tc, "bcs", N=N_BCS, hartree=False, mixing=1.0, tol=1e-11, start=prev,
                   max_iter=5000)
    prev = res
    D = res.delta[0]
    gaps.append((tr, D))
    r.close(f"Delta(T = {tr:g} T_c) [{res.iterations} it.]", D, dos_gap(U_BCS, tr * Tc, mu), rtol=1e-5,
            source="gap equation, lattice DOS")
    r.close(f"Delta / Delta(0) at T = {tr:g} T_c", D / D0, universal_gap(tr) / universal_gap(1e-3), rtol=0.01,
            source="universal BCS curve")
r.close("universal curve: Delta / (T_c sqrt(1 - T/T_c)) at T = 0.999 T_c", universal_gap(0.999) / np.sqrt(1e-3),
        np.sqrt(8 * np.pi ** 2 / (7 * zeta(3))), rtol=1e-3, source="3.063, Tinkham, Ch. 3")

nor0 = MF.solve(kin, U_BCS, 0.0, "para", N=N_BCS, hartree=False)
om_s = eps_integral(lambda e: rho(e) * ((e - mu) - np.sqrt((e - mu) ** 2 + D0_dos ** 2)), mu, D0_dos) \
    + D0_dos ** 2 / abs(U_BCS)                                  # int rho (xi - E) + Delta^2/|U|
om_n = 2 * eps_integral(lambda e: rho(e) * np.minimum(e - mu, 0.0), mu, 0.05)
r.close("Omega_s (T = 0), superconductor", bcs0.omega, om_s, rtol=1e-6, source="DOS integral")
r.close("Omega_n (T = 0), normal metal", nor0.omega, om_n, rtol=1e-5,
        source="DOS integral; grid error ~1/N^2 (Fermi-surface kink)")
r.close("condensation energy (DOS) / (-rho(E_F) Delta^2 / 2)", (om_s - om_n) / (-0.5 * rho(mu) * D0_dos ** 2), 1.0,
        rtol=0.01, source="Tinkham, Ch. 3")
kF = np.arccos(-mu / (4 * t))                                  # (kF, kF) on the Fermi surface: xi = 0
EFS = np.linalg.eigvalsh(bcs0.model.H(np.array([kF, kF])))
r.close("Bogoliubov energies on the Fermi surface: max |E| - Delta", np.max(np.abs(np.abs(EFS) - D0)), 0.0,
        atol=1e-12, source="E = sqrt(xi^2 + Delta^2)")
g = QKTGrid(bcs0.model, N=60, shift=0.37)                      # the converged model runs in every engine
r.true("converged model: BdG superconductor, spectrum in +-E pairs, gap >= Delta",
       bcs0.model.extra.get("superconductor") and np.allclose(np.sort(g.L, -1), -np.sort(g.L, -1)[..., ::-1])
       and np.min(np.abs(g.L)) >= D0 - 1e-12, f"min |E| on the grid {np.min(np.abs(g.L)):.5f}", source="BdG")

# ================================================================== 2. repulsive U: Stoner ferromagnet
fm_kin = copy.deepcopy(cfg); fm_kin["model"]["mu"] = 0.0
fm_kin = C.model_from_config(fm_kin)
Uc = MF.critical_coupling(fm_kin, T_FM, "ferro", 2.0, 20.0, N=N_FM, filling=FILL_FM)
nF = lambda m0, T: eps_integral(lambda e: rho(e) * MF.fermi_occupation(e - m0, T), m0, max(T, 1e-3))
mu_T = brentq(lambda m0: nF(m0, T_FM) - FILL_FM / 2, -4 * t, 4 * t, xtol=1e-14)
chi0 = eps_integral(lambda e: rho(e) * MF.fermi_occupation(e - mu_T, T_FM) * (1 - MF.fermi_occupation(e - mu_T, T_FM))
                    / T_FM, mu_T, T_FM)                         # -int rho f'
EF = brentq(lambda e: quad(rho, -4 * t, e, limit=200)[0] - FILL_FM / 2, -4 * t + 1e-9, -0.05 * t,
            xtol=1e-14)                                         # n < 1: E_F below the van Hove energy
r.close(f"Stoner U_c (n = {FILL_FM:g}, T = {T_FM:g})", Uc, 1 / chi0, rtol=1e-5, source="1/chi_0(T), DOS")
r.close("Stoner U_c rho(E_F)", Uc * rho(EF), 1.0, rtol=2e-3, source="Stoner criterion (T -> 0)")
h = 1e-3
r1, r2 = (rho(EF + h) - rho(EF - h)) / (2 * h), (rho(EF + h) - 2 * rho(EF) + rho(EF - h)) / h ** 2
fm = MF.solve(fm_kin, 1.1 * Uc, T_FM, "ferro", N=N_FM, filling=FILL_FM, mixing=MIXING, tol=1e-10)
fmb = MF.solve(fm_kin, 0.99 * Uc, T_FM, "ferro", N=N_FM, filling=FILL_FM, mixing=MIXING, tol=1e-10, start=fm)
pm = MF.solve(fm_kin, 1.1 * Uc, T_FM, "para", N=N_FM, filling=FILL_FM, mixing=MIXING, tol=1e-10)


def dos_ferro(U, T, n):
    """Hartree ferromagnet from the DOS: spin s = +-1 sees eps - s U m/2 (+ U n/2, absorbed in mu'); mu' fixes
    n_up + n_down = n; the self-consistent m != 0 is the largest root of m_out(m) = m."""
    def m_out(m):
        ns = lambda s, m0: eps_integral(lambda e: rho(e) * MF.fermi_occupation(e - s * U * m / 2 - m0, T),
                                       m0 + s * U * m / 2, T)
        m0 = brentq(lambda m0: ns(1, m0) + ns(-1, m0) - n, -6 * t, 6 * t, xtol=1e-14)
        return ns(1, m0) - ns(-1, m0)
    ms = np.linspace(n, 0.05, 14)
    vals = [m_out(m) - m for m in ms]
    i = next(j for j in range(len(ms) - 1) if vals[j] * vals[j + 1] <= 0)
    return brentq(lambda m: m_out(m) - m, ms[i + 1], ms[i], xtol=1e-13)


r.true("Landau coefficient 3 rho'^2 - rho rho'' at E_F < 0: first order", 3 * r1 ** 2 - rho(EF) * r2 < 0,
       f"{3 * r1 ** 2 - rho(EF) * r2:.3g}", source="E(m) = a m^2 + b m^4, b < 0")
r.close(f"U = 1.1 U_c: m [{fm.iterations} it.]", fm.m_uniform, dos_ferro(1.1 * Uc, T_FM, FILL_FM), rtol=1e-5,
        source="Hartree, DOS")
r.close(f"U = 0.99 U_c (paramagnet stable): ferromagnet coexists, m [{fmb.iterations} it.]", fmb.m_uniform,
        dos_ferro(0.99 * Uc, T_FM, FILL_FM), rtol=1e-5, source="first order: hysteresis")
r.true("U = 1.1 U_c: ferromagnet below the paramagnet in free energy", fm.free_energy < pm.free_energy,
       f"F_FM - F_PM = {fm.free_energy - pm.free_energy:.4g}", source="fixed filling")

# ================================================================== 3. repulsive U: Neel antiferromagnet
bonds = [(0, 0), (-1, -1), (0, -1), (-1, 0)]                    # A -> B neighbours in the cell a1 = (1, 1), a2 = (1, -1)
af_cfg = {"model": {"name": "Hubbard, two-site cell", "hamiltonian": "quadratic", "statistics": "fermi", "mu": 0.0},
          "lattice": {"a1": [1.0, 1.0], "a2": [1.0, -1.0], "sites": [[0, 0], [0, 0], [1, 0], [1, 0]]},
          "hopping": [{"bonds": [[0, 2, a, b, -t] for a, b in bonds] + [[1, 3, a, b, -t] for a, b in bonds]}],
          "charges": {"charge": [1, 1, 1, 1], "sz": [0.5, -0.5, 0.5, -0.5]}}
af_kin = C.model_from_config(af_cfg)
af = MF.solve(af_kin, U_AF, 0.0, "neel", N=N_AF, filling=2.0, mixing=MIXING, tol=1e-11)
m_dos = 2 * dos_gap(U_AF, 0.0, 0.0) / U_AF
r.close(f"Neel U = {U_AF:g}, T = 0: staggered m [{af.iterations} it.]", af.m_staggered, m_dos, rtol=1e-6,
        source="1 = U int rho / 2E")
r.close("  uniform moment", af.m_uniform, 0.0, atol=1e-10, source="antiferromagnet")
EAF = np.linalg.eigvalsh(af.model.H(np.array([np.pi / 2, np.pi / 2])))     # eps_k = 0: magnetic zone boundary
r.close("  single-particle gap at eps_k = 0", EAF.max() - EAF.min(), U_AF * m_dos, rtol=1e-6, source="2 Delta_AF = U m")
TN = MF.critical_temperature(af_kin, U_AF2, "neel", 0.02, 1.0, N=N_AF, filling=2.0)
r.close(f"Neel U = {U_AF2:g}: T_N", TN, dos_tc(U_AF2, 0.0), rtol=1e-6, source="1 = U int rho tanh(eps/2T)/2eps")
afT = MF.solve(af_kin, U_AF2, 0.5 * TN, "neel", N=N_AF, filling=2.0, mixing=MIXING, tol=1e-11)
r.close(f"Neel U = {U_AF2:g}: m(T_N / 2) [{afT.iterations} it.]", afT.m_staggered,
        2 * dos_gap(U_AF2, 0.5 * TN, 0.0) / U_AF2, rtol=1e-6, source="gap equation at T")

# reference figure: (a) BCS gap vs T; (b) Stoner moment vs U; (c) Neel moment vs T
plt, COLOR, INK, MUTED = style()
fig, (a, b, c) = plt.subplots(1, 3, figsize=(9.6, 2.7))
x = np.linspace(0.02, 0.995, 40)
a.plot(x, [dos_gap(U_BCS, tr * Tc, mu) / D0_dos for tr in x], color=MUTED, ls="--", label="gap equation (DOS)")
a.plot(x, [universal_gap(tr) / universal_gap(1e-3) for tr in x], color=MUTED, ls=":", label="universal BCS")
a.plot(*np.array([(tr, D / D0) for tr, D in gaps]).T, "o", color=COLOR["spin"], label="Qinetic, self-consistent")
a.set_xlabel(r"$T/T_c$"); a.set_ylabel(r"$\Delta(T)/\Delta(0)$"); a.set_title(f"BCS, U = {U_BCS:g}", fontsize=8)
a.legend(fontsize=6.5)
Us = np.r_[0.99, np.linspace(1.0, 1.5, 11)] * Uc            # first order: the ferromagnet survives just below U_c
b.plot(Us / Uc, [dos_ferro(U, T_FM, FILL_FM) for U in Us], color=MUTED, ls="--", label="DOS")
b.plot([1.1, 0.99], [fm.m_uniform, fmb.m_uniform], "o", color=COLOR["spin"], label="Qinetic")
b.set_xlabel(r"$U/U_c$"); b.set_ylabel("magnetization $m$"); b.set_title(f"Stoner, n = {FILL_FM:g}", fontsize=8)
b.legend(fontsize=7)
y = np.linspace(0.02, 0.995, 30)
c.plot(y, [2 * dos_gap(U_AF2, tr * TN, 0.0) / U_AF2 for tr in y], color=MUTED, ls="--", label="gap equation (DOS)")
c.plot([0.5], [afT.m_staggered], "o", color=COLOR["spin"], label="Qinetic")
c.set_xlabel(r"$T/T_N$"); c.set_ylabel(r"staggered $m$"); c.set_title(f"Neel, U = {U_AF2:g}", fontsize=8)
c.legend(fontsize=7)
fig.tight_layout()
save_figure(fig, "tutorial_31_mean_field", out)
r.finish()
