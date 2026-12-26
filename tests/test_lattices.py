"""Predefined lattices (square, triangular, honeycomb, kagome, Lieb), degenerate bands and Chern numbers."""
import os
import numpy as np
import pytest
from qinetic import analysis as AN, config as C, responses as R
from qinetic.cli import high_symmetry_points
from qinetic.engine import QKTGrid
from qinetic.lattice import preset
from conftest import EX


@pytest.mark.parametrize("name,z", [("square", [4]), ("triangular", [6]), ("honeycomb", [3, 3]),
                                    ("kagome", [4, 4, 4]), ("lieb", [4, 2, 2]), ("square_neel", [4, 4])])
def test_coordination(name, z):
    lat = preset(name)
    assert np.isclose(lat.shell_distances(1)[0], 1.0)
    nn = lat.shell(1)
    assert [sum(1 for b in nn if b[0] == i) for i in range(lat.n)] == z


def test_preset_scale_and_clash():
    assert np.isclose(preset("kagome", a=2.5).shell_distances(1)[0], 2.5)
    with pytest.raises(C.ConfigError):
        C.lattice_from_config({"type": "kagome", "a1": [1, 0]})
    with pytest.raises(C.ConfigError):
        C.lattice_from_config({"type": "pyrochlore"})
    with pytest.raises(C.ConfigError):
        C.model_from_config({"lattice": {"type": "lieb", "spins": [1, -1]}})


def test_band_path_points():
    _, lab = high_symmetry_points(preset("kagome"))
    assert lab[1:3] == [r"$M$", r"$K$"]
    pts, lab = high_symmetry_points(preset("triangular"))
    assert np.isclose(np.linalg.norm(pts[2]), 4 * np.pi / 3)            # |K| = 4 pi / (3 a)
    _, lab = high_symmetry_points(preset("lieb"))
    assert lab[1:3] == [r"$X$", r"$M$"]


def kagome(D, Bz=0.1):
    ints = [{"type": "heisenberg", "J": -1.0, "shell": 1}]
    if D:
        ints.append({"type": "dmi", "D": D, "shell": 1})
    return C.model_from_config({"model": {"S": 1.0}, "lattice": {"type": "kagome", "spins": [1, 1, 1]},
                                "interaction": ints, "field": {"Bz": Bz}})


def test_kagome_chern_numbers():
    """Topological magnon insulator (Mook, Henk, Mertig 2014): C = -1, 0, +1 from the lowest band up, odd in D."""
    for D, want in ((0.15, [-1, 0, 1]), (-0.15, [1, 0, -1])):
        g = QKTGrid(kagome(D), N=60)
        assert g.n_degenerate_pairs == 0
        assert np.allclose(AN.chern_numbers(g), want, atol=1e-3)


def test_kagome_flat_band_degenerate():
    """Without DMI the top band is flat (E = 6|J|S + Bz) and touches the middle one at Gamma: the orbital
    moment must stay finite there (multiplet average) and vanish everywhere (real hoppings)."""
    g = QKTGrid(kagome(0.0), N=60)
    assert g.n_degenerate_pairs > 0
    assert np.allclose(g.L[..., -1], 6.0 + 0.1, atol=1e-10)            # bands in increasing energy
    Lmu = AN.orbital_moments(g)
    assert np.all(np.isfinite(Lmu)) and np.max(np.abs(Lmu)) < 1e-4       # finite differences; with DMI max ~ 6
    assert np.all(np.isfinite(AN.berry_curvature(g)))


def test_kagome_inversion_kills_second_order():
    """Kagome is centrosymmetric: every second-order coefficient vanishes, also with DMI."""
    g = QKTGrid(kagome(0.15), N=60)
    so = R.second_order(g, 1.0)
    assert max(np.max(np.abs(so[n])) for n in (2, 1)) < 1e-10
    assert np.max(np.abs(so[0])) < 1e-5                                   # finite-difference noise (scale ~ 1e-2)


def test_lieb_ferrimagnet_flat_band():
    """Lieb ferrimagnet (A up; B, C down; the example input): one band is exactly flat and touches a dispersive
    one at M, where the orbital moment must stay finite."""
    cfg = C.load(os.path.join(EX, "lieb_ferrimagnet.toml"))
    g = QKTGrid(C.model_from_config(cfg), N=60)
    E = np.sort(np.abs(g.L), -1)
    flat = [np.ptp(E[..., i]) for i in range(3)]
    assert min(flat) < 1e-10                                             # one band is exactly flat
    assert np.all(np.isfinite(AN.orbital_moments(g)))


S3 = np.sqrt(3.0)


def breathing(d1, D=0.15):
    """Breathing kagome FM: up triangles of side d1 (shell 1), down triangles of side 2 - d1 (shell 2)."""
    ints = [{"type": "heisenberg", "J": -1.0, "shell": s} for s in (1, 2)]
    ints += [{"type": "dmi", "D": D, "shell": s} for s in (1, 2)]
    lat = {"a1": [2.0, 0.0], "a2": [1.0, S3], "sites": [[0, 0], [d1, 0], [d1 / 2, d1 * S3 / 2]], "spins": [1, 1, 1]}
    return C.model_from_config({"model": {"S": 1.0}, "lattice": lat, "interaction": ints, "field": {"Bz": 0.1}})


def test_breathing_dmi_signs_follow_triangles():
    """Down-triangle bonds (not nearest neighbours) get their DMI sign from their own equilateral triangle, with
    the same pattern as the regular kagome lattice (so d1 -> 1 is continuous)."""
    from qinetic.lswt import kane_mele_nu
    lat = C.lattice_from_config({"a1": [2.0, 0.0], "a2": [1.0, S3], "sites": [[0, 0], [0.9, 0], [0.45, 0.45 * S3]]})
    reg = preset("kagome")
    sign = lambda L, k: {(b[0], b[1]): kane_mele_nu(L, *b[:4]) for b in L.shell(k)}
    s_reg = sign(reg, 1)
    assert sign(lat, 1) == s_reg and sign(lat, 2) == s_reg


def test_breathing_kagome_pure_intrinsic():
    """Breathing removes inversion: kappa^(0) appears with the trigonal pattern, linear in the breathing and odd in D
    and in the breathing; the bands stay reciprocal, so the Drude and Berry-dipole terms vanish."""
    g = QKTGrid(breathing(0.9), N=60)
    assert np.allclose(AN.chern_numbers(g), [-1, 0, 1], atol=1e-3)
    so = R.second_order(g, 1.0)
    assert max(np.max(np.abs(so[n])) for n in (2, 1)) < 1e-10
    k0 = so[0]
    assert abs(k0[0, 0, 0] - 4.5376e-3) < 2e-6                         # N = 60 and N = 100 agree to 2e-7
    assert np.isclose(k0[0, 1, 1], -k0[0, 0, 0], rtol=1e-6) and np.isclose(k0[1, 0, 1], -k0[0, 0, 0], rtol=1e-6)
    half = R.second_order(QKTGrid(breathing(0.95), N=60), 1.0)[0][0, 0, 0]
    assert abs(half / k0[0, 0, 0] - 0.5) < 2e-3                        # linear in 1 - d1
    for model in (breathing(0.9, D=-0.15), breathing(1.1)):
        assert np.isclose(R.second_order(QKTGrid(model, N=60), 1.0)[0][0, 0, 0], -k0[0, 0, 0], rtol=1e-4)
