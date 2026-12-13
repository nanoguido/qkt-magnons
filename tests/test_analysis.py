"""Analysis tools against the paper: Table III (sectors of kappa^(0)), finite tau, ribbon magnetization, MnPS3 in W/m."""
import os
import numpy as np
import pytest
from qktmag import analysis as AN, config as C, realspace as RS, responses as R
from qktmag.engine import QKTGrid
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
