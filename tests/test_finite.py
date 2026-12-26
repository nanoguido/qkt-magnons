"""Spectra of finite systems (geometries/finite.py): edge states of the SSH chain stacked along y (ribbon) and corner
states of the 2D SSH model (flake)."""
import copy
import warnings

import numpy as np
import pytest

from qinetic.geometries import finite as FN
from qinetic.inputs import config as C

warnings.simplefilter("ignore")


def _ssh2d(v, w=1.0):
    """2D SSH (Benalcazar-Bernevig-Hughes without flux): intracell v, intercell w along both axes."""
    c = C.load("tutorials/20_polarization_wilson_loops/input.toml")
    c = copy.deepcopy(c)
    for b in c["hopping"][0]["bonds"]:
        b[4] = -v
    for b in c["hopping"][1]["bonds"]:
        b[4] = -w
    return C.model_from_config(c)


def test_corner_states_only_in_topological_phase():
    top, triv = FN.flake_spectrum(_ssh2d(0.1), 8, 8), FN.flake_spectrum(_ssh2d(1.0, 0.1), 8, 8)
    # topological (v < w): states bound to the corners (weight ~ 1 within the corner radii; the four corner states
    # are degenerate, and in the 2D SSH model they are degenerate with bulk states too, so only most of them stay
    # pure corner states after diagonalization); trivial: none
    assert np.sum(top["corner"].sum(1) > 0.9) >= 3
    assert np.sum(triv["corner"].sum(1) > 0.5) == 0


def test_ribbon_edge_states_flat_band():
    rb = FN.ribbon_spectrum(_ssh2d(0.1), 12, Nkx=24)
    on_edge = rb["bottom"] + rb["top"] > 0.8               # the two edges are degenerate: eigh may mix them
    assert on_edge.sum() >= 2 * 24                         # one edge band per edge at every kx
    rbt = FN.ribbon_spectrum(_ssh2d(1.0, 0.1), 12, Nkx=24)
    assert (rbt["bottom"] + rbt["top"] > 0.8).sum() == 0


def test_tutorial_26_corner_states_spin_polarized():
    m = C.model_from_config(C.load("tutorials/26_corner_states/input.toml"))
    r = FN.flake_spectrum(m, 7, 7, charge="sz", corner_radius=0.75)
    cs = np.nonzero(r["corner"].max(1) > 0.5)[0]
    assert len(cs) == 8
    assert np.allclose(np.abs(r["q"][cs]), 0.5, atol=1e-6)
    assert len({(int(np.argmax(r["corner"][i])), np.sign(r["q"][i])) for i in cs}) == 8


def test_errors():
    m = _ssh2d(0.1)
    with pytest.raises(ValueError, match="no such charge"):
        FN.flake_spectrum(m, 3, 3, charge="nope")
    mag = C.model_from_config(C.load("tutorials/25_ferroelectric_magnon_valley/input.toml"))
    FN.flake_spectrum(mag, 3, 3)                         # collinear magnons: Hermitian, allowed
