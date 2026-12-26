"""Harmonic phonons as a bosonic BdG model: analytic dispersion, acoustic sum rule, and the symmetry of the
second-order heat response (time reversal forbids the tau^2 and tau^0 terms; C3 the Berry-curvature dipole)."""
import numpy as np
import pytest

from qinetic import config, QKTGrid, responses as R


def _square(**force):
    return config.model_from_config({"model": {"hamiltonian": "phonons"},
                                     "lattice": {"a1": [1, 0], "a2": [0, 1], "sites": [[0, 0]]},
                                     "phonons": {"masses": [2.0]}, "force": [{"shell": 1, **force}]})


def _hbn(m2, strain=0.0):
    f = [{"shell": 1, "longitudinal": 1.0, "transverse": 0.3, "out_of_plane": 0.2}]
    if strain:
        f.append({"shell": 1, "direction": [0.0, 1.0], "longitudinal": strain})
    return config.model_from_config({"model": {"hamiltonian": "phonons"}, "lattice": {"type": "honeycomb"},
                                     "phonons": {"masses": [1.0, m2]}, "force": f})


def _freq(m, k):
    return np.sort(np.linalg.eigvals(m.species.metric @ m.H(np.asarray(k, float))).real)[m.dim // 2:]


def test_square_lattice_springs_analytic():
    m = _square(longitudinal=1.0, out_of_plane=0.3)
    for k in ([0.7, 1.9], [2.5, -0.4]):
        kx, ky = k
        ref = np.sort([np.sqrt((1 - np.cos(kx))), np.sqrt((1 - np.cos(ky))),
                       np.sqrt(0.3 * (2 - np.cos(kx) - np.cos(ky)))])         # w^2 = (2 k / m)(1 - cos), m = 2
        assert np.allclose(_freq(m, k), ref, atol=1e-12)


def test_frequencies_do_not_depend_on_w0():
    a = _square(longitudinal=1.0, transverse=0.4, out_of_plane=0.3)
    b = config.model_from_config({"model": {"hamiltonian": "phonons"},
                                  "lattice": {"a1": [1, 0], "a2": [0, 1], "sites": [[0, 0]]},
                                  "phonons": {"masses": [2.0], "w0": 3.7},
                                  "force": [{"shell": 1, "longitudinal": 1.0, "transverse": 0.4, "out_of_plane": 0.3}]})
    assert np.allclose(_freq(a, [0.3, 1.1]), _freq(b, [0.3, 1.1]), atol=1e-12)


def test_acoustic_sum_rule_and_c3():
    m = _hbn(1.3)
    assert np.allclose(_freq(m, [1e-9, 0.0])[:3], 0.0, atol=1e-6)            # three acoustic branches
    assert config.grid_shift(m) == 0.5
    k = np.array([0.41, 0.23]); c, s = np.cos(2 * np.pi / 3), np.sin(2 * np.pi / 3)
    assert np.allclose(_freq(m, k), _freq(m, np.array([[c, -s], [s, c]]) @ k), atol=1e-10)


@pytest.mark.parametrize("m2, strain, k1_open", [(1.0, 0.0, False), (1.3, 0.0, False), (1.3, 0.1, True)])
def test_second_order_heat_symmetry(m2, strain, k1_open):
    m = _hbn(m2, strain)
    g = QKTGrid(m, N=48, shift=config.grid_shift(m))
    lin = R.linear(g, 0.5, "heat", "gradient")
    assert lin["drude_xx"] > 0 and abs(lin["hall"]) < 1e-10                 # time reversal: no thermal Hall
    k = R.second_order(g, 0.5, "heat", "gradient", tau1_magnetization=False)
    assert np.abs(k[2]).max() < 1e-12 and np.abs(k[0]).max() < 1e-10          # time reversal: tau^2, tau^0 vanish
    if k1_open:
        assert np.abs(k[1]).max() > 1e-5                                      # strain opens the phonon Berry dipole
    else:
        assert np.abs(k[1]).max() < 1e-7                                      # inversion or C3 forbid it
        # the Drude-magnetization term is a vector, forbidden by C3 too: with gapless acoustic branches it vanishes
        # slowly (about 1/N) on the shifted grid, which is not C3 symmetric
        g2 = QKTGrid(m, N=96, shift=config.grid_shift(m))
        a48, a96 = (np.abs(R.drude_magnetization_dT(x, 0.5)).max() for x in (g, g2))
        assert a96 < 1e-3 and (a48 < 1e-10 or a96 < 0.85 * a48)        # exactly 0 with inversion
