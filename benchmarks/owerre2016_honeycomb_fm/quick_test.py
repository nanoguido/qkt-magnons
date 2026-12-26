"""Quick checks of the Owerre (2016) benchmark (seconds), to be merged into tests/test_benchmarks.py."""
import importlib.util
import os

import numpy as np
import pytest

from qinetic import analysis as AN, config as C, QKTGrid
from qinetic.engines import responses as ER
from qinetic.engines.kinetic import band_curvature, linear_MM

HERE = os.path.dirname(os.path.abspath(__file__))


def _reference():
    spec = importlib.util.spec_from_file_location("owerre2016_reference", os.path.join(HERE, "reference.py"))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def _model(h=0.1):
    c = C.load(os.path.join(HERE, "model.toml"))
    c["field"]["Bz"] = h
    return C.model_from_config(c)


def test_owerre_bands_curvature_chern():
    """Eqs. (3), (4), (7) of Owerre (Fig. 2 parameters), identity k map, D_pkg = +D; C = (-1, +1)."""
    ow = _reference()
    g = QKTGrid(_model(), N=30, shift=0.37)
    k = g.k.reshape(-1, 2)
    em, ep = ow.bands(k[:, 0], k[:, 1])
    L = g.L.reshape(-1, 2)
    assert np.abs(L[:, 0] - em).max() < 1e-10 and np.abs(L[:, 1] - ep).max() < 1e-10
    om_m, _ = ow.omega(k[:, 0], k[:, 1])
    assert np.abs(band_curvature(g).reshape(-1, 2)[:, 0] - om_m).max() < 1e-10
    assert np.allclose(AN.chern_numbers(QKTGrid(_model(), N=60)), [-1, 1], atol=1e-6)


def test_owerre_kappa_eq12():
    """kappa_xy per area = Eq. (12): exact with linear_MM; local + dM/dT with a small step."""
    ow = _reference()
    T, N = 0.3, 60
    g = QKTGrid(_model(), N=N, shift=0.5)
    ref = ow.kappa(T, N=N)
    assert linear_MM(g, T)[0] / ref == pytest.approx(1.0, abs=1e-8)
    loc = ER.linear(g, T, "heat", "gradient")["hall_local"]
    hs = 1e-5 * T
    dM = (ER.magnetization(g, T + hs) - ER.magnetization(g, T - hs)) / (2 * hs)
    assert (loc + dM) / g.cell_area / ref == pytest.approx(1.0, abs=1e-6)
    assert ref * AN.chern_numbers(g)[0] < 0                 # fixed sign: kappa C_- < 0 (paper: kappa < 0, C_- = +1)
