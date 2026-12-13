"""Gradient against force with the same relaxation rate (SM of the paper, Table S8), k_BT = J1, D2 = 0.3 J1.

relaxation='same'      : every order relaxes at 1/tau (default), as the statistical drive.
relaxation='adiabatic' : order n relaxes at n/tau (Varshney et al.); the Drude term is exactly halved.
"""
import numpy as np
import pytest
from qktmag import responses as R
from qktmag.engine import QKTGrid
from conftest import afm_model

T = 1.0


@pytest.fixture(scope="module")
def grid(afm_cfg):
    return QKTGrid(afm_model(afm_cfg), N=150)


def test_force_same_rate(grid):
    grad = R.second_order(grid, T, "heat", "gradient")
    same = R.second_order(grid, T, "heat", "force", relaxation="same")
    adia = R.second_order(grid, T, "heat", "force", relaxation="adiabatic")
    assert abs(grad[2][0, 1, 1] - 0.2026) < 5e-5
    assert abs(same[2][0, 1, 1] - 0.5585) < 5e-5
    assert abs(adia[2][0, 1, 1] - 0.2793) < 5e-5
    assert np.allclose(same[2], 2 * adia[2], atol=1e-12)          # 1/N! acts on the Drude term only
    assert abs(same[0][0, 1, 1] - (-0.0703)) < 5e-5               # intrinsic, with the force's own current
    assert abs(adia[0][0, 1, 1] - (-0.0692)) < 5e-5
