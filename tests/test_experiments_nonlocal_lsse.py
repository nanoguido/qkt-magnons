"""Fast tests of the nonlocal Pt|magnet|Pt and longitudinal spin Seebeck set-ups (experiments/nonlocal_pt.py,
experiments/spin_seebeck.py): analytic limits, Onsager reciprocity, sign reversals, and the engine bridge."""
import math

import numpy as np
import pytest
from scipy.constants import e as E_CHARGE, hbar as HBAR, k as K_B, physical_constants

from qinetic.experiments import nonlocal_pt as NL, spin_seebeck as SS

MEV = physical_constants["electron volt"][0] * 1e-3
YIG = NL.MagnonChannel(sigma_m=5e5, lambda_m=9.4e-6, L=1.647e4, T=300.0)       # CPBDW Table II, L at tau = 0.1 ps
PT = NL.PtContact(width=300e-9, thickness=10e-9, g_s=9.6e12)


# ------------------------------------------------------------------ Pt contact
def test_pt_accumulation_cpbdw_eq20():
    """mu_s = 2 theta j_c l_s tanh(t / 2 l_s) / sigma_e (f = 1/2); geometry B of CPBDW (300 nm x 7 nm, 100 uA): 7.7 uV."""
    B = NL.PtContact(width=300e-9, thickness=7e-9)
    j = B.current_density(100e-6)
    ref = 2 * B.theta * j * B.lambda_s / B.sigma_e * math.tanh(B.thickness / (2 * B.lambda_s))
    assert B.accumulation(j) == pytest.approx(ref, rel=1e-12)
    assert B.accumulation(j) == pytest.approx(7.7e-6, rel=0.01)


# ------------------------------------------------------------------ 1D model
@pytest.mark.parametrize("d", [1e-6, 2e-5])
def test_1d_transparent_limit(d):
    """g_s -> infinity, t >> l_s, f = 1: CPBDW closed form (up to the cross term 2 G_N G_m coth, < 0.1 % here)."""
    p = NL.with_(PT, spin_factor=1.0, g_s=1e25, thickness=100e-9)
    assert NL.nonlocal_1d(p, p, YIG, d)["eta"] == pytest.approx(NL.eta_1d_closed_form(p, YIG, d, "transparent"),
                                                                 rel=1e-3)


def test_1d_opaque_limit():
    """g_s << sigma_m / l_m, sigma_e / l_s: eta = theta^2 g_s^2 l_s^2 l_m / (t sigma_e sigma_m sinh(d / l_m))."""
    p = NL.with_(PT, spin_factor=1.0, g_s=1e6, thickness=100e-9)
    ch = NL.with_(YIG, lambda_m=1e-9)
    for d in (2e-9, 2e-8):
        assert NL.nonlocal_1d(p, p, ch, d)["eta"] == pytest.approx(NL.eta_1d_closed_form(p, ch, d, "opaque"),
                                                                   rel=1e-6)


def test_1d_exponential_decay():
    """d >> l_m: eta(d + D) / eta(d) = exp(-D / l_m)."""
    r = [NL.nonlocal_1d(PT, PT, YIG, d)["eta"] for d in (60e-6, 70e-6)]
    assert r[1] / r[0] == pytest.approx(math.exp(-10e-6 / YIG.lambda_m), rel=1e-4)


def test_1d_nat_phys_form():
    """With ideal contacts the 1D signal is proportional to 1/sinh(d/l_m), the fit form of Cornelissen et al. 2015."""
    p = NL.with_(PT, g_s=1e30, spin_factor=1e6)                # contact conductances >> sigma_m / l_m
    d = np.array([0.5e-6, 3e-6, 12e-6, 40e-6])
    eta = np.array([NL.nonlocal_1d(p, p, YIG, x)["eta"] for x in d])
    form = -NL.nat_phys_2015_form(d, 1.0, YIG.lambda_m)
    assert np.allclose(eta / form, eta[0] / form[0], rtol=1e-4)


def test_1d_onsager():
    """R_nl is unchanged when injector and detector are exchanged, for different strips and interfaces."""
    a = NL.with_(PT, thickness=7e-9, g_s=5e12, theta=0.08)
    b = NL.with_(PT, thickness=13e-9, g_s=2e13, sigma_e=3e6, lambda_s=2e-9)
    assert NL.nonlocal_1d(a, b, YIG, 3e-6)["R_nl"] == pytest.approx(NL.nonlocal_1d(b, a, YIG, 3e-6)["R_nl"], rel=1e-12)


def test_1d_even_in_magnetization():
    """Electrical signal ~ p^2: unchanged under p -> -p (M reversal)."""
    r = [NL.nonlocal_1d(PT, PT, YIG, 2e-6, projection=p)["R_nl"] for p in (1.0, -1.0, 0.5)]
    assert r[0] == pytest.approx(r[1], rel=1e-14) and r[2] == pytest.approx(0.25 * r[0], rel=1e-12)


# ------------------------------------------------------------------ lateral (2D) model
def test_lateral_onsager_exact():
    """The finite-volume matrix is symmetric: R(A -> B) = R(B -> A) for different strips."""
    A = NL.PtContact(width=140e-9, thickness=13.5e-9)
    B = NL.PtContact(width=300e-9, thickness=7e-9, g_s=2e13)
    r1 = NL.lateral_nonlocal(A, B, YIG, 4e-6, 200e-9).R
    r2 = NL.lateral_nonlocal(B, A, YIG, 4e-6, 200e-9).R
    assert r1 == pytest.approx(r2, rel=1e-9)


def test_lateral_pure_diffusion_decay():
    """d >> film thickness: the lateral signal decays as exp(-d / l_m) (the lowest mode across the film)."""
    ch = NL.with_(YIG, lambda_m=2e-6)
    R = [NL.lateral_nonlocal(PT, PT, ch, d, 200e-9, hmax=200e-9).R for d in (10e-6, 12e-6)]
    assert R[1] / R[0] == pytest.approx(math.exp(-1.0), rel=0.01)


def test_lateral_full_cover_equals_1d_electrical():
    """Injector over the whole surface: J = G_c G_F / (G_c + G_F) mu_s, G_F = (sigma_m / l_m) tanh(t_F / l_m)."""
    d = 2e-6
    r = NL.lateral_nonlocal(PT, PT, YIG, 0.0, d, mode="electrical", full_cover=True, nz=200, current=1e-4)
    G, GF = PT.contact_conductance(), YIG.sigma_m / YIG.lambda_m * math.tanh(d / YIG.lambda_m)
    assert -r.J_det == pytest.approx(G * GF / (G + GF) * PT.accumulation(PT.current_density(1e-4)), rel=1e-5)


def test_lateral_full_cover_equals_lsse():
    """A uniform temperature gradient in the lateral solver (whole surface covered) gives the 1D LSSE current."""
    d = 2e-6
    r = NL.lateral_nonlocal(PT, PT, YIG, 0.0, d, mode="thermal", full_cover=True, nz=200,
                            grad_T=lambda x, z: -1.0 / d + 0 * x)         # Pt side hotter by 1 K
    assert -r.J_det == pytest.approx(SS.lsse_1d(d, YIG, PT, delta_T=1.0)["J_int"], rel=1e-5)


def test_lateral_thermal_odd_electrical_even():
    """Thermal (2 omega) signal ~ p, electrical (1 omega) ~ p^2."""
    e = [NL.lateral_nonlocal(PT, PT, YIG, 3e-6, 200e-9, projection=p).R for p in (1, -1)]
    t = [NL.lateral_nonlocal(PT, PT, YIG, 3e-6, 200e-9, mode="thermal", projection=p).R for p in (1, -1)]
    assert e[0] == pytest.approx(e[1], rel=1e-12) and t[0] == pytest.approx(-t[1], rel=1e-12)


def test_lateral_thermal_sign_change():
    """Opaque heater interface: the thermal signal changes sign with distance, and the sign-change distance grows
    with the film thickness (bulk spin Seebeck + diffusion; Shan et al., PRB 94, 174437 (2016))."""
    heater = NL.with_(PT, g_s=1e11)
    d0 = []
    for tF in (200e-9, 1e-6):
        ds = np.array([0.4e-6, 1e-6, 2e-6, 4e-6, 8e-6])
        R = np.array([NL.lateral_nonlocal(heater, PT, YIG, d, tF, mode="thermal").R for d in ds])
        k = np.where(np.diff(np.sign(R)) != 0)[0]
        assert len(k) == 1
        d0.append(ds[k[0]])
    assert d0[1] > d0[0]


# ------------------------------------------------------------------ LSSE
def test_lsse_closed_form_cpbdw():
    """Thick Pt (tanh -> 1) and f = 1/2: the exact solution equals CPBDW Eq. 30 to machine precision."""
    p = NL.with_(PT, thickness=1e-6)
    for d in (1e-7, 1e-5, 1e-4):
        assert SS.lsse_1d(d, YIG, p)["sigma_sse"] == pytest.approx(SS.sigma_sse_closed_form(d, YIG, p), rel=1e-10)


def test_lsse_limits():
    """Saturation (d >> l_m): transparent l_s L theta / (t T sigma_e); opaque (g_s s l_m << sigma_m) the
    alpha_mu form; thin film sigma_SSE ~ d^2."""
    p = NL.with_(PT, thickness=1e-6)
    sat = SS.lsse_1d(1e-3, YIG, p)["sigma_sse"]
    G = p.contact_conductance()
    assert sat == pytest.approx(G * p.lambda_s * YIG.lambda_m * YIG.L * p.theta
                                / (p.thickness * p.sigma_e * YIG.T * (YIG.sigma_m + G * YIG.lambda_m)), rel=1e-9)
    po = NL.with_(p, g_s=1e6)
    assert SS.lsse_1d(1e-3, YIG, po)["sigma_sse"] == pytest.approx(
        po.g_s * po.lambda_s * YIG.lambda_m * YIG.L * po.theta / (po.thickness * YIG.T * po.sigma_e * YIG.sigma_m),
        rel=1e-4)
    s1, s2 = (SS.lsse_1d(d, YIG, PT)["sigma_sse"] for d in (1e-8, 2e-8))
    assert s2 / s1 == pytest.approx(4.0, rel=1e-2)


def test_lsse_saturation_order_of_magnitude():
    """CPBDW Fig. 11: saturation 0.1 - 1 uV/K with Table II and L(tau = 0.1 ps)."""
    L = NL.parabolic_coefficients(8.458e-40, 300.0, 1e-13)["L"]
    s = SS.lsse_1d(1e-3, NL.with_(YIG, L=L), PT)["sigma_sse"]
    assert 1e-7 < s < 1e-6


def test_parabolic_table_ii_consistency():
    """alpha_mu = e L / (k_B sigma_m T) = (5/2) zeta(5/2)/zeta(3/2) holds with sigma_m ~ zeta(3/2) (not its square),
    and CPBDW Eq. 10 gives g_s = 0.06 g_mix for YIG at 300 K."""
    P = NL.parabolic_coefficients(8.458e-40, 300.0, 1e-13)
    assert E_CHARGE * P["L"] / (K_B * P["sigma_m"] * 300.0) == pytest.approx(P["alpha_mu"], rel=1e-12)
    assert NL.cpbdw_spin_conductance(1.6e14, 10, 12.376e-10, 8.458e-40, 300.0) / 1.6e14 == pytest.approx(0.06, abs=0.003)


# ------------------------------------------------------------------ engine bridge
def _sq_fm(spin=1, Bz=0.05):
    return {"model": {"name": "square FM", "S": 1.0},
            "lattice": {"a1": [1.0, 0.0], "a2": [0.0, 1.0], "sites": [[0.0, 0.0]], "spins": [spin]},
            "interaction": [{"type": "heisenberg", "J": -1.0, "shell": 1}], "field": {"Bz": Bz}}


def test_engine_matches_2d_parabolic_boltzmann():
    """Square-lattice FM at T << J S (eps = J S k^2 + Delta): engine Drude spin coefficients against the exact
    Boltzmann integrals of a 2D quadratic band (per tau):  sigma = (T/2pi)(-ln(1 - e^{-Delta/T})),
    zeta = (1/2pi T) int_Delta (2 eps - Delta) n(eps) d eps; Kelvin relation heat-zeeman = T zeta."""
    from scipy.integrate import quad
    from qinetic import responses as R
    g = SS.build_grid(_sq_fm(), N=90)
    T, D = 0.05, 0.05
    sig = R.linear(g, T, "spin", "zeeman")["drude_xx"] / g.cell_area
    zet = R.linear(g, T, "spin", "gradient")["drude_xx"] / g.cell_area
    assert sig == pytest.approx(T / (2 * np.pi) * (-np.log(1 - np.exp(-D / T))), rel=0.01)
    zr = quad(lambda x: (2 * x - D) / np.expm1(x / T), D, 60 * T)[0] / (2 * np.pi * T)
    assert zet == pytest.approx(zr, rel=0.01)
    assert R.linear(g, T, "heat", "zeeman")["drude_xx"] / g.cell_area == pytest.approx(T * zet, rel=1e-3)
    bb = NL.band_boltzmann(g, T)
    assert bb["sigma"] / g.cell_area == pytest.approx(sig, rel=1e-6) and bb["zeta"] / g.cell_area == pytest.approx(zet, rel=1e-8)


def test_engine_si_conversion():
    """bulk_from_engine: SI values against the 2D closed form, and lambda_m^2 = sigma_N tau_mr / chi."""
    g = SS.build_grid(_sq_fm(), N=60)
    E0, a, c, tau, tmr = MEV, 5e-10, 5e-10, 1e-13, 1e-9
    T = 0.3 * E0 / K_B
    b = NL.bulk_from_engine(g, T, tau, energy_unit=E0, length_unit=a, layer_spacing=c, tau_mr=tmr)
    Tn = 0.3
    from qinetic import responses as R
    sig = R.linear(g, Tn, "spin", "zeeman")["drude_xx"] / g.cell_area
    assert b.sigma_N == pytest.approx(sig * (tau * E0 / HBAR) / (HBAR * c), rel=1e-12)
    assert b.sigma_m == pytest.approx(2 * E_CHARGE ** 2 * b.sigma_N, rel=1e-12)
    assert b.lambda_m == pytest.approx(math.sqrt(b.sigma_N * tmr / b.chi), rel=1e-10)
    assert b.L > 0 and b.sigma_m > 0


def test_lsse_reverses_with_field_fm():
    """FM: reversing magnetization and field (spins down, B -> -B) reverses L and the LSSE voltage, same magnitude."""
    kw = dict(energy_unit=MEV, length_unit=5e-10, layer_spacing=5e-10)
    T = 0.3 * MEV / K_B
    V = []
    for s in (1, -1):
        g = SS.build_grid(_sq_fm(spin=s, Bz=0.05 * s), N=40)
        b = NL.bulk_from_engine(g, T, 1e-13, **kw)
        V.append(SS.lsse_1d(1e-6, b.channel(lambda_m=1e-6), PT)["V"])
    assert V[0] == pytest.approx(-V[1], rel=1e-10) and V[0] != 0


def _afm(Bz):
    return {"model": {"name": "Neel AFM", "S": 1.0, "quantum_anisotropy": False},
            "lattice": {"type": "honeycomb", "spins": [1, -1], "relax": "global"},
            "interaction": [{"type": "heisenberg", "J": 1.0, "shell": 1}],
            "anisotropy": [{"K": -0.05, "axis": [0, 0, 1]}], "field": {"Bz": Bz}}


def test_afm_lsse_odd_in_field_and_spin_flop_flag():
    """Uniaxial AFM, collinear phase: L(B=0) = 0, L odd in B, |L| grows towards the spin-flop field (soft mode);
    above the spin-flop (canted order) S^z is not a band charge in the engine and the signal is flagged (nan)."""
    kw = dict(energy_unit=MEV, length_unit=5e-10, layer_spacing=5e-10, N=30)
    T = 0.5 * MEV / K_B
    out = SS.field_sweep(_afm(0.0), [-0.3, 0.0, 0.3, 0.6, 1.2], T, 1e-13, 1e-6, PT, lambda_m=1e-6, **kw)
    L = out["L"]
    assert abs(L[1]) < 1e-12 * abs(L[2])
    assert L[0] == pytest.approx(-L[2], rel=1e-8)
    assert abs(L[3]) > abs(L[2])
    assert out["spin_conserved"][:4].all() and not out["spin_conserved"][4] and np.isnan(out["sigma_sse"][4])
