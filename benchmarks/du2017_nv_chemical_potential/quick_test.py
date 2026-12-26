"""Quick check (seconds) of the Du et al. (2017) benchmark: Eq. (2) recovers mu at room temperature."""
import importlib.util
import os

import numpy as np
import pytest

from qinetic import config as C
from qinetic.experiments import nv_relaxometry as NV

HERE = os.path.dirname(os.path.abspath(__file__))


def _ref():
    spec = importlib.util.spec_from_file_location("du2017_reference", os.path.join(HERE, "reference.py"))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def test_du_eq2_room_temperature_and_bose():
    ref = _ref()
    cfg = C.load(os.path.join(HERE, "model.toml"))
    gap = NV.HBAR * 2 * np.pi * 1.5e9 / NV.MEV
    cfg["field"]["Bz"] = gap
    m = C.model_from_config(cfg)
    E = NV.HBAR * 2 * np.pi * 2.0e9 / NV.MEV
    kw = dict(linewidth=0.02 * (E - gap), nq=200, ntheta=8)
    for T in (300.0, 0.1):
        g0 = NV.relaxation_rate(m, 5e-9, 2.0e9, T, **kw)[1]["gamma"]
        gm = NV.relaxation_rate(m, 5e-9, 2.0e9, T, mu=0.8 * gap, **kw)[1]["gamma"]
        mu_ext = ref.mu_extracted(g0, gm, E)
        assert mu_ext == pytest.approx(ref.mu_extracted_bose(0.8 * gap, E, NV.K_B * T / NV.MEV), rel=1e-9)
        if T == 300.0:
            assert mu_ext == pytest.approx(0.8 * gap, rel=1e-6)
