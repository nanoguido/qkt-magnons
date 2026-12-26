"""Analysis tools against the paper: Table III (sectors of kappa^(0)), finite tau, ribbon magnetization, MnPS3 in W/m."""
import os
import numpy as np
import pytest
from qinetic import analysis as AN, config as C, realspace as RS, responses as R
from qinetic.engine import QKTGrid
from conftest import afm_model, EX

T = 1.0


@pytest.fixture(scope="module")
def grid(afm_cfg):
    return QKTGrid(afm_model(afm_cfg), N=150)


def test_kappa0_sectors_table2(grid):
    d = AN.kappa0_sectors(grid, T)
    # Table III of the paper; do = +0.00085 (printed there as +0.0009)
    want = dict(dd=0.20262, do=0.00085, od=-0.00280, oo=-0.00057, M=-0.00688, W=-0.03094, total=-0.04035)
    for k, v in want.items():
        assert abs(d[k] - v) <= 5e-6, k
    assert abs(d["W_disp"] + d["W_metric"] + d["W_dipole"] - d["W"]) < 1e-6
    assert abs(d["total"] - R.second_order(grid, T)[0][0, 1, 1]) < 1e-10


def test_exact_tau_approaches_series(grid):
    so = R.second_order(grid, T)
    tau = 20.0
    ex = AN.second_order_exact(grid, T, tau)
    ser = sum(tau ** n * so[n] for n in (2, 1, 0))
    assert np.max(np.abs(ex - ser)) < 1e-4 * np.max(np.abs(ser))


def test_ribbon_magnetization_equals_bulk(afm_cfg, grid):
    m = afm_model(afm_cfg)
    rib = RS.Ribbon(m, 60)
    y, rows, _ = RS.ribbon_profile(rib, T, 1.0, Nkx=100, kind="spin")
    _, Mc = AN.ribbon_magnetization(y, rows[0], m["lattice"].cell_area, m["lattice"].a2[1], "spin")
    assert abs(Mc / R.magnetization(grid, T, "spin") - 1) < 1e-4


def test_plateau_profile():
    y = np.linspace(-10, 10, 201)
    s = AN.plateau_profile(y, 20.0, fade=0.25)
    slope = np.gradient(s, y)
    assert abs(slope[100] - 1) < 1e-3 and abs(slope[0]) < 1e-2 and abs(s[100]) < 1e-12


def test_mnps3_physical_units():
    cfg = C.load(os.path.join(EX, "mnps3.toml"))
    g = QKTGrid(C.model_from_config(cfg), N=100)
    Tc = AN.temperature_to_code(20.0, 1.0)
    so = R.second_order(g, Tc); lin = R.linear(g, Tc)
    p = AN.physical_currents(so[2][0, 1, 1], so[1][0, 1, 1], so[0][0, 1, 1], lin["drude_xx"], Tc,
                             g.cell_area, 1.0, 3.51, 10.0, 1.0)
    assert 1.5e-8 < abs(p["j2"]) < 2.5e-8          # paper, Sec. V: about 2e-8 W/m near 20 K
    assert p["ratio"] < 3.5e-5                     # at most about 3e-5 of the linear magnon current


def test_flake_cut_spin_and_heat(afm_cfg):
    fl = RS.Flake(afm_model(afm_cfg), 8, 8)
    st = RS.flake_steady(fl, T, 2.0, axis=1, cut_axis=0)
    assert max(st["cont_err"]) < 1e-10 and max(st["cont_err_energy"]) < 1e-10      # spin and energy continuity
    bonds = AN.flake_cut_current(fl, st, axis=0)
    assert np.allclose(bonds, st["cut_spin"], atol=1e-12)                           # two ways to the same spin flux
    assert abs(st["cut_heat"][0]) < 1e-12 and abs(st["cut_spin"][0]) < 1e-12        # nothing crosses in equilibrium


def test_orbital_moments(afm_cfg):
    # PT: opposite moments, no orbital Drude current; B_z: SM value 2.5e-4; strain: branch polarization -+6.6e-3 (SM)
    o = AN.orbital_response(QKTGrid(afm_model(afm_cfg), N=150), T)
    assert abs(o["drude2"][0, 1, 1]) < 1e-10
    ob = AN.orbital_response(QKTGrid(afm_model(afm_cfg, Bz=0.2), N=150), T)
    assert abs(ob["drude2"][0, 1, 1] - 2.5e-4) < 5e-6
    ou = AN.orbital_response(QKTGrid(afm_model(afm_cfg, u=0.1), N=150), T)
    px, mx = ou["polarization"]["eta+"][0], ou["polarization"]["eta-"][0]
    assert abs(px - 6.6e-3) < 5e-5 and abs(px + mx) < 1e-12


def test_torus_no_net_current_and_local_coefficient(afm_cfg, grid):
    # closed ribbon: nothing crosses a section at second order; the local coefficient is j^W at tau = 0 and
    # converges to the bulk as (q l)^2 (Richardson extrapolation of two widths)
    m = afm_model(afm_cfg); A = m["lattice"].cell_area
    y, rows, q = RS.torus_profile(m, 60, T, 0.0, Nkx=60)
    c = AN.torus_coefficients(y, rows[2], q, A)
    assert abs(c["mean"]) < 1e-10
    assert abs(c["local"] / (-A * R.moyal_tensor(grid, T)[0, 1, 1]) - 1) < 2e-2
    loc = {}
    for Ny in (80, 160):
        y, rows, q = RS.torus_profile(m, Ny, T, 1.0, Nkx=60)
        loc[Ny] = AN.torus_coefficients(y, rows[2], q, A)["local"]
    so = R.second_order(grid, T)
    assert abs((loc[160] + (loc[160] - loc[80]) / 3) / (so[2][0, 1, 1] + so[0][0, 1, 1]) - 1) < 1e-2


@pytest.mark.slow                  # > 15 s
def test_current_across_armchair_ribbon():
    # armchair ribbon (examples/afm_armchair_ribbon.toml): local current across the ribbon at the centre equals the
    # bulk kappa_{y;yy}: j^W exactly at tau = 0, the Drude term from tau = 1, 2
    m = C.model_from_config(C.load(os.path.join(EX, "afm_armchair_ribbon.toml"))); A = m["lattice"].cell_area
    g = QKTGrid(m, N=100); so = R.second_order(g, T)
    rib = RS.Ribbon(m, 60); c = {}
    for tau in (0.0, 1.0, 2.0):
        y, rows = RS.ribbon_cross_profile(rib, T, tau, Nkx=60)
        c[tau] = (-A * rows[2])[np.abs(y) < 3].mean()
    assert abs(c[0.0] / (-A * R.moyal_tensor(g, T)[1, 1, 1]) - 1) < 1e-3
    assert abs((c[2.0] - c[1.0]) / 3 / so[2][1, 1, 1] - 1) < 5e-3     # 0.1% at Ny = Nkx = 60
    y, rows, cut = RS.ribbon_cross_profile(rib, T, 2.0, Nkx=20, cut_fluxes=True)
    assert cut["continuity"].max() < 1e-10                         # energy conservation of the pair currents


def test_kappa0_geometry(afm_cfg, grid):
    # Fig. 2(g) of the paper at k_BT = J1: metric, metric dipole (Christoffel), dispersion; two bands: no rest
    d = AN.kappa0_geometry(grid, T)
    for k, v in dict(metric=-0.065897, dipole=0.020503, dispersion=0.005048).items():
        assert abs(d[k] - v) < 2e-6, k
    assert abs(d["rest"]) < 1e-8 and abs(d["driven_connection_check"]) < 1e-8      # k-grid error
    assert abs(d["total"] - R.second_order(grid, T)[0][0, 1, 1]) < 2e-7      # finite differences in k
    # strained lattice, a mixed component (y;xy): the pieces still add up to kappa^(0)
    gu = QKTGrid(afm_model(afm_cfg, u=0.1), N=100)
    du = AN.kappa0_geometry(gu, T, (1, 0, 1))
    assert abs(du["total"] - R.second_order(gu, T)[0][1, 0, 1]) < 1e-6


# ------------------------------------------------------------------ gradient expansion of the local current
def breathing_fm():
    return C.model_from_config(C.load(os.path.join(EX, "kagome_breathing_fm.toml")))


def test_gradient_expansion_weyl_is_second_order_exact():
    g = QKTGrid(breathing_fm(), N=48)
    ge = AN.gradient_expansion(g, 1.0, 2.0)
    ref = AN.second_order_exact(g, 1.0, 2.0)[0, 1, 1]     # its local-equilibrium term uses finite differences
    assert abs(ge["weyl_kappa"] / ref - 1) < 1e-5


def test_gradient_expansion_site_convention_equals_ribbon():
    """The ribbon (current of a pair assigned to its first site, at that site's temperature) measures the 'site'
    convention: intracell multipoles of the site-resolved currents, absent from the symmetric (Weyl) density, which
    in a cell without inversion change the local value by far more than the bulk coefficient (here 17x)."""
    m = breathing_fm(); A = m["lattice"].cell_area
    ge = AN.gradient_expansion(QKTGrid(m, N=48), 1.0, 2.0)
    y, rows, _ = RS.ribbon_profile(RS.Ribbon(m, 60), 1.0, 2.0, Nkx=60)
    sel = np.abs(y) < 0.25 * y.max()
    for n, key in ((1, "sigma"), (2, "kappa")):
        centre = np.polyfit(y[sel], -A * rows[n][sel], 1)[1]
        assert abs(centre / ge[key] - 1) < 1e-4, key
    assert abs(ge["kappa"] / ge["weyl_kappa"]) > 10


def test_second_order_local_current_is_a_total_derivative():
    """kappa = d mu / dT in both conventions: j = kappa T'^2 + mu T'' = d/dy [mu(T) T'], so the second-order local
    current carries no net current around a torus (checked there exactly) and its net value in a strip is set by the
    edges."""
    g = QKTGrid(breathing_fm(), N=48); h = 0.01
    ge = AN.gradient_expansion(g, 1.0, 2.0)
    gp, gm = AN.gradient_expansion(g, 1.0 + h, 2.0), AN.gradient_expansion(g, 1.0 - h, 2.0)
    for p in ("", "weyl_"):
        dmu = (gp[p + "mu"] - gm[p + "mu"]) / (2 * h)
        assert abs(dmu / ge[p + "kappa"] - 1) < 1e-3, p
    m = breathing_fm()
    _, rows, _ = RS.torus_profile(m, 40, 1.0, 2.0, Nkx=40)
    assert abs(rows[2].mean()) < 1e-12 * np.abs(rows[2]).max() + 1e-14
