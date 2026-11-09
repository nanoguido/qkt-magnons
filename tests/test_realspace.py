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
