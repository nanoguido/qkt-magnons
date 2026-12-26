"""Numerical robustness: Bose-derivative weights stay finite deep below the gap (no inf/inf -> nan)."""
import os

import numpy as np

from conftest import afm_model, EX
from qinetic import QKTGrid, config
from qinetic.engines import kinetic as K
from qinetic.analysis import literature as Lit


def test_bcd_finite_deep_below_the_gap(afm_cfg):
    g = QKTGrid(afm_model(afm_cfg, Bz=0.05, u=0.05), N=24)
    assert np.isfinite(K.semiclassical_bcd(g, 0.5, 0, 1))
    cold = K.semiclassical_bcd(g, 1e-3, 0, 1)          # E/T ~ 10^3: used to give nan
    assert np.isfinite(cold) and abs(cold) < 1e-100


def test_kuwabara_nasu_finite_at_low_T():
    g = QKTGrid(config.model_from_config(config.load(os.path.join(EX, "fm_honeycomb.toml"))), N=24)
    for T in (0.5, 1e-3):
        assert all(np.isfinite(v).all() for v in Lit.kuwabara_nasu(g, T).values())


def test_spin_observable_of_phonons_raises():
    import pytest
    from qinetic import responses as R
    g = QKTGrid(config.model_from_config(config.load(os.path.join(EX, "phonons_hbn.toml"))), N=12, shift=0.5)
    R.linear(g, 0.5, "heat")                            # heat is fine
    with pytest.raises(ValueError, match="no spin charge"):
        R.linear(g, 0.5, "spin")


def test_light_vertices_follow_the_model(afm_cfg):
    """Changing the light coupling after the grid is built must not reuse the old (cached) vertices."""
    from qinetic import responses as R
    from qinetic.engines import optics as O
    m = afm_model(afm_cfg, Bz=0.05)
    g = QKTGrid(m, N=16)
    R.light(g, 1.5, [1.0, 0.0], 0.5, gamma=0.1)                     # caches the minimal-coupling vertices
    O.set_zeeman_light(m, [1.0, 0.5])
    late = R.light(g, 1.5, [1.0, 0.0], 0.5, gamma=0.1)["current"]
    fresh = R.light(QKTGrid(m, N=16), 1.5, [1.0, 0.0], 0.5, gamma=0.1)["current"]
    assert np.allclose(late, fresh)
