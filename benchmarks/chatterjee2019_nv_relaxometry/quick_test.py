"""Quick checks (seconds) of the Chatterjee et al. (2019) NV-relaxometry benchmark."""
import importlib.util
import os

import numpy as np
import pytest

from qinetic import config as C
from qinetic.experiments import nv_relaxometry as NV

HERE = os.path.dirname(os.path.abspath(__file__))


def _ref():
    spec = importlib.util.spec_from_file_location("chatterjee2019_reference", os.path.join(HERE, "reference.py"))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def test_fm_rate_eq16_form_and_prefactor():
    ref = _ref()
    cfg = C.load(os.path.join(HERE, "model.toml")); m = C.model_from_config(cfg)
    S, J, a = 0.5, 1.0, 4.0
    lat = m["lattice"]; n_s = 2 / (lat.cell_area * 1e-20)
    A = 0.75 * J * S * a ** 2 * NV.MEV / NV.HBAR * 1e-20
    vals = []
    for f, h, T in [(2e9, 2e-9, 4.0), (2e9, 4e-9, 300.0), (4e9, 2e-9, 4.0)]:
        w = 2 * np.pi * f
        E = NV.HBAR * w / NV.MEV
        g = NV.relaxation_rate(m, h, f, T, linewidth=5e-3 * E, nq=300, ntheta=8)[1]["gamma"]
        assert g / ref.fm_closed(w, T, h, A, n_s, S, NV.GAMMA_NV) == pytest.approx(1.0, abs=0.01)
        vals.append(g / ref.fm_form(w, T, h, A))
        qubit = g * (2 * NV.MU_B / NV.HBAR / NV.GAMMA_NV) ** 2 / 2
        assert qubit / ref.eq16(w, T, h, J * S * NV.MEV, a * 1e-10) == pytest.approx(
            4 * np.pi * n_s * (a * 1e-10) ** 2, rel=0.01)
    assert np.ptp(vals) / np.mean(vals) < 0.01
