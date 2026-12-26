"""Quick checks (seconds) of the square-lattice AFM neutron benchmark."""
import importlib.util
import os

import numpy as np
import pytest

from qinetic import config as C
from qinetic.experiments import neutron as NE

HERE = os.path.dirname(os.path.abspath(__file__))


def _ref():
    spec = importlib.util.spec_from_file_location("anderson1952_reference", os.path.join(HERE, "reference.py"))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def test_square_afm_structure_factor():
    ref = _ref()
    m = C.model_from_config(C.load(os.path.join(HERE, "model.toml")))
    q = np.random.default_rng(3).uniform(-np.pi, np.pi, (40, 2))
    md = NE.lswt_modes(m, q)
    assert np.abs(np.sort(md.energies[:, :2], 1) - ref.eps(q[:, 0], q[:, 1])[:, None]).max() < 1e-12
    assert np.abs(md.weights[..., 0, 0].real.sum(1) - ref.weight_xx(q[:, 0], q[:, 1])).max() < 1e-12
    lhs = np.sum(md.energies * md.weights[..., 0, 0].real, 1)
    assert np.abs(lhs - ref.first_moment_xx(q[:, 0], q[:, 1])).max() < 1e-12
    dS = NE.mean_occupation(m, NE.extended_zone_grid(m["lattice"], N=100, M=2))
    assert dS == pytest.approx(0.1966, abs=4e-3)
