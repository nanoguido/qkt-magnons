"""Finite geometries: exact continuity in the flake and convergence of the ribbon centre to the bulk."""
import numpy as np
import pytest
from qinetic import realspace as RS, responses as R
from qinetic.engine import QKTGrid
from conftest import afm_model


def test_flake_continuity(afm_cfg):
    fl = RS.Flake(afm_model(afm_cfg, Bz=0.05), 8, 8)
    st = RS.flake_steady(fl, 1.0, 3.0)
    assert max(st["cont_err"]) < 1e-10
    lt = RS.flake_light(fl, 4.5, (1, 1j), 1.0, gamma=0.2)
    assert lt["cont_err"] < 1e-10


@pytest.mark.slow
def test_ribbon_centre_equals_bulk(afm_cfg):
    m = afm_model(afm_cfg)
    A, tau = m["lattice"].cell_area, 5.0
    so = R.second_order(QKTGrid(m, N=150), 1.0)
    bulk = sum(tau ** n * so[n][0, 1, 1] for n in (2, 1, 0))
    y, rows, _ = RS.ribbon_profile(RS.Ribbon(m, 160), 1.0, tau, Nkx=120)
    centre = (-A * rows[2])[np.abs(y) < 5].mean()
    assert abs(centre / bulk - 1) < 1e-3


def _net_per_width(m, Nys, order, tau=2.0, **kw):
    A = m["lattice"].cell_area; W, v = [], []
    for Ny in Nys:
        rib = RS.Ribbon(m, Ny, **kw)
        _, _, I = RS.ribbon_profile(rib, 1.0, tau, Nkx=40)
        W.append(rib.W); v.append(-A * I[order])
    return np.polyfit(1.0 / np.array(W), v, 1)[1]                     # W -> infinity


def _honeycomb(name, sites):
    from qinetic import config as C
    import copy, os
    from conftest import EX
    cfg = copy.deepcopy(C.load(os.path.join(EX, name))); cfg["lattice"]["sites"] = sites
    return C.model_from_config(cfg)


@pytest.mark.slow
def test_net_hall_current_is_universal_second_order_is_not():
    """Net current through a wide ribbon for different edges with the same bulk (another choice of cell, an on-site
    term on the edge row).  Linear thermal Hall: the same for every edge (edges carry equilibrium magnetization
    currents).  Second-order transverse current of the Neel AFM: its local density is a total derivative,
    d/dy[mu(T) T'], with mu a non-equilibrium response, and the net current depends on the edges."""
    s3 = np.sqrt(3.0)
    cells = ([[0, 0], [0, -1]], [[0, 0], [s3 / 2, 0.5]])
    fm = [_net_per_width(_honeycomb("fm_honeycomb.toml", c), (40, 80), 1) for c in cells]
    fm.append(_net_per_width(_honeycomb("fm_honeycomb.toml", cells[0]), (40, 80), 1, edge_onsite=(0.5, "row")))
    assert max(fm) - min(fm) < 2e-3 * abs(fm[0])
    afm = [_net_per_width(_honeycomb("afm_honeycomb.toml", c), (60, 120), 2) for c in cells]
    assert abs(afm[0] / afm[1]) > 3


@pytest.mark.slow
def test_edge_decomposition_of_the_net_current():
    """Net current of a strip (W -> infinity) = interior coefficient + (1/2) d/dT of the edge currents of the
    previous order.  First order (thermal Hall): the edge currents are equilibrium ones, -M(T): the same for every
    edge and equal to interior + dM/dT.  Second order: the edge currents of order one are non-equilibrium, so the
    limit depends on the edge; the net current at finite width approaches it as 1/W."""
    from qinetic import analysis as AN, responses as R
    from qinetic.engine import QKTGrid
    s3 = np.sqrt(3.0)
    fm0 = _honeycomb("fm_honeycomb.toml", [[0, 0], [0, -1]])
    lim = [AN.ribbon_edge_decomposition(RS.Ribbon(m, 60, **kw), 1.0, 2.0, order=1, Nkx=40)["limit"]
           for m, kw in ((fm0, {}), (_honeycomb("fm_honeycomb.toml", [[0, 0], [s3 / 2, 0.5]]), {}),
                         (fm0, dict(edge_onsite=(0.5, "row"))))]
    assert max(lim) - min(lim) < 1e-4
    d = AN.ribbon_edge_decomposition(RS.Ribbon(fm0, 60), 1.0, 2.0, order=1, Nkx=40)
    g, h = QKTGrid(fm0, N=60), 0.01
    dM = (R.magnetization(g, 1.0 + h) - R.magnetization(g, 1.0 - h)) / (2 * h)
    assert abs(d["limit"] - d["interior"] - dM) < 1e-3 * abs(dM)
    afm = _honeycomb("afm_honeycomb.toml", [[0, 0], [0, -1]])
    # the edge layers are ~7 mean free paths wide: the ribbon must be several times wider for the interior fit
    d1, d2 = (AN.ribbon_edge_decomposition(RS.Ribbon(afm, Ny), 1.0, 2.0, order=2, Nkx=40) for Ny in (100, 160))
    assert abs(d1["limit"] - d2["limit"]) < 1e-3 * abs(d2["limit"])
    assert abs(d2["net"] - d2["limit"]) < 0.8 * abs(d1["net"] - d1["limit"])                # ~ 1/W
    other = AN.ribbon_edge_decomposition(RS.Ribbon(_honeycomb("afm_honeycomb.toml", [[0, 0], [s3 / 2, 0.5]]), 100),
                                         1.0, 2.0, order=2, Nkx=40)
    assert abs(other["limit"] / d1["limit"]) < 0.3


def test_flake_temperature_profile(afm_cfg):
    """flake_steady with an arbitrary profile T0 + g s(r) (Weyl local equilibrium at pair midpoints): a linear s
    reproduces the default gradient; a local heater conserves energy, and the three-fold (cos 3 phi) part of the heat
    delivered to the lattice changes sign with the Neel domain."""
    import copy
    from qinetic import config as C
    m = afm_model(afm_cfg)
    fl = RS.Flake(m, 8, 8)
    a = RS.flake_steady(fl, 1.0, 2.0, axis=1)
    b = RS.flake_steady(fl, 1.0, 2.0, profile=lambda r: r[..., 1])
    for n in (1, 2):
        assert np.max(np.abs(a["de"][n] - b["de"][n])) < 1e-10
    heater = lambda r: np.exp(-np.sum(r ** 2, -1) / (2 * 3.0 ** 2))
    c3 = []
    for spins in ([1, -1], [-1, 1]):
        cfg = copy.deepcopy(afm_cfg); cfg["lattice"]["spins"] = spins
        f = RS.Flake(C.model_from_config(cfg), 12, 14)
        st = RS.flake_steady(f, 1.0, 1.0, profile=heater)
        assert max(st["cont_err_energy"]) < 1e-10
        r = f.r_sites - np.array([f.x0, f.y0]); rad = np.hypot(r[:, 0], r[:, 1]); phi = np.arctan2(r[:, 1], r[:, 0])
        sel = (rad > 2) & (rad < 6)
        c3.append(np.sum(st["de"][1][sel] * np.cos(3 * phi[sel])))
    assert abs(c3[0]) > 0 and abs(c3[0] + c3[1]) < 1e-6 * abs(c3[0])


@pytest.mark.slow
def test_finite_q_edge_coefficient(afm_cfg):
    """A profile modulated along the ribbon, T = T0 + g y e^{ikx}, solved at finite k (kx -> kx + k blocks): the heat
    in phase with it is the bulk conduction (with its exact k^2 correction); the heat in quadrature next to the edge
    gives the edge coefficient eps, equal to the edge current of the uniform ribbon up to corrections of order
    (lattice spacing / mean free path) (15 % at tau = 2, 3 % at tau = 4)."""
    from qinetic import analysis as AN
    from qinetic.engine import QKTGrid
    m = afm_model(afm_cfg); A = m["lattice"].cell_area; tau = 2.0
    g = QKTGrid(m, N=96)
    ge = AN.gradient_expansion(g, 1.0, tau, comp=(0, 0)); gy = AN.gradient_expansion(g, 1.0, tau, comp=(1, 1))
    mu, sig = -ge["mu"] / A, -gy["sigma"] / A
    rib = RS.Ribbon(m, 120)
    eps_ribbon = -AN.ribbon_edge_decomposition(rib, 1.0, tau, order=1, Nkx=80)["edge_top"] / A
    k, cut = 0.001, 60.0
    d = AN.edge_coefficient_finite_q(rib, 1.0, tau, k, cut, mu, Nkx=80)
    y, q = RS.ribbon_finite_q(rib, 1.0, tau, k, Nkx=80)
    sel = y > y.max() - cut; a2y = rib.lat.a2[1]
    ycut, yed = y[sel].min() - a2y / 2, y.max() + a2y / 2
    assert abs(d["Q"].real / (sig * (1 + k * k * (yed ** 2 - ycut ** 2) / 2)) - 1) < 5e-3      # conduction
    assert abs(d["eps"] / eps_ribbon - 1) < 0.2
