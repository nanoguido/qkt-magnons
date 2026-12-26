"""Other works on the same bands: Fig. 5 of Kuwabara and Nasu, PRB 114, 105107 (2026), with the curve of
Varshney et al. (2023) that they draw.  Values read from their figure (y axis opposite to their Eq. (86): Y = -1)."""
import os
import pytest
from qinetic import config as C, literature as LIT
from qinetic.engine import QKTGrid

EXR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "examples", "reproductions")
Y = -1.0
C_ = (1, 0, 0)                                                       # kappa_{y;xx}


@pytest.fixture(scope="module")
def grid():
    return QKTGrid(C.model_from_config(C.load(os.path.join(EXR, "kuwabara_nasu_fm.toml"))), N=120)


@pytest.mark.parametrize("T, kn, v", [(0.6, -0.00142, 0.0035), (1.5, -0.00120, 0.0025), (4.0, -0.00117, 0.0011)])
def test_kuwabara_nasu_fig5(grid, T, kn, v):
    k = LIT.kuwabara_nasu(grid, T)
    assert abs(Y * k["total"][C_] / kn - 1) < 0.10                  # read by eye from a steep figure
    assert abs(k["TBCP"][C_]) < 1e-6                                 # zero by C3 (k-grid error), as Li-Zhu
    assert abs(Y * LIT.varshney_intrinsic(grid, T)[C_] / v - 1) < 0.05
