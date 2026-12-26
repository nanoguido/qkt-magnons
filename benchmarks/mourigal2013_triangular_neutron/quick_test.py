"""Quick checks (seconds) of the triangular-lattice AFM neutron benchmark (non-collinear order)."""
import importlib.util
import os

import numpy as np
import pytest

from qinetic import config as C
from qinetic.experiments import neutron as NE

HERE = os.path.dirname(os.path.abspath(__file__))


def _ref():
    spec = importlib.util.spec_from_file_location("mourigal2013_reference", os.path.join(HERE, "reference.py"))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def test_triangular_harmonic_structure_factor():
    ref = _ref()
    m = C.model_from_config(C.load(os.path.join(HERE, "model.toml")))
    q = np.random.default_rng(5).uniform(-4, 4, (40, 2))
    md = NE.lswt_modes(m, q)
    E = np.sort(np.stack([ref.eps(q), ref.eps(q + ref.Q), ref.eps(q - ref.Q)], 1), 1)
    assert np.abs(np.sort(md.energies[:, :3], 1) - E).max() < 1e-12
    out = md.weights[..., 2, 2].real.sum(1)                      # out of plane: only the mode at eps(q)
    assert np.abs(out / ref.out_of_plane(q) - 1).max() < 1e-10
    ip = (md.weights[..., 0, 0] + md.weights[..., 1, 1]).real.sum(1)
    assert np.abs(ip / (0.5 * (ref.in_plane_local(q + ref.Q) + ref.in_plane_local(q - ref.Q))) - 1).max() < 1e-10
    dS = NE.mean_occupation(m, NE.extended_zone_grid(m["lattice"], N=60, M=3))
    assert dS == pytest.approx(ref.PAPER["delta_S"], abs=6e-3)
