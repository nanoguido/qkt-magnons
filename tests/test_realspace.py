"""Finite geometries: exact continuity in the flake and convergence of the ribbon centre to the bulk."""
import numpy as np
import pytest
from qktmag import realspace as RS, responses as R
from qktmag.engine import QKTGrid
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
    from qktmag import config as C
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
