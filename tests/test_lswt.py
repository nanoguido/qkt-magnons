"""The spin-wave generator against the closed form of the honeycomb Neel antiferromagnet (Saez & Troncoso 2026)."""
import numpy as np
from qinetic.lattice import Lattice
from qinetic.lswt import Interaction, build_model, kane_mele_nu

S3 = np.sqrt(3)
DELTA = np.array([[0.0, 1.0], [S3 / 2, -0.5], [-S3 / 2, -0.5]])
NNN = np.array([DELTA[1] - DELTA[2], DELTA[2] - DELTA[0], DELTA[0] - DELTA[1]])


def closed_form(k, J1, K, D, S, J2=0.0, J3=0.0):
    """H = h0 + hx sx + hy sy + hz sz in the basis (a_k, b^dag_-k), periodic gauge, B at -delta_1."""
    ph = np.einsum("...i,di->...d", k, DELTA - DELTA[0])
    f = S * J1 * np.sum(np.exp(1j * ph), -1)
    f = f + S * J3 * np.sum(np.exp(-1j * np.einsum("...i,di->...d", k, 2 * DELTA + DELTA[0])), -1)
    G = np.sum(2 * np.sin(np.einsum("...i,di->...d", k, NNN)), -1)
    cs = np.sum(np.cos(np.einsum("...i,di->...d", k, NNN)), -1)
    h0 = S * (3 * J1 + 3 * J3) - K * (2 * S - 1) + 2 * S * J2 * (cs - 3.0)
    hz = -S * D * G                                     # Kane-Mele sign convention of the package
    H = np.zeros(k.shape[:-1] + (2, 2), complex)
    H[..., 0, 0] = h0 + hz; H[..., 1, 1] = h0 - hz
    H[..., 0, 1] = np.conj(f); H[..., 1, 0] = f
    return H


def honeycomb():
    return Lattice([S3, 0.0], [S3 / 2, 1.5], [[0.0, 0.0], [0.0, -1.0]])


def test_shells():
    lat = honeycomb()
    assert np.allclose(lat.shell_distances(3), [1.0, S3, 2.0])
    assert [len(lat.shell(n)) for n in (1, 2, 3)] == [6, 12, 6]


def test_afm_matches_closed_form():
    lat = honeycomb()
    k = np.random.default_rng(1).normal(size=(64, 2)) * 2
    for (J1, K, D, S, J2, J3) in ((1.0, -0.1, 0.3, 1.0, 0.0, 0.0), (1.54, -0.00344, 0.21, 2.5, 0.14, 0.36)):
        ints = [Interaction("heisenberg", J1, [b[:4] + (1,) for b in lat.shell(1)]),
                Interaction("heisenberg", J2, [b[:4] + (1,) for b in lat.shell(2)]),
                Interaction("heisenberg", J3, [b[:4] + (1,) for b in lat.shell(3)]),
                Interaction("dmi", D, [b[:4] + (kane_mele_nu(lat, *b[:4]),) for b in lat.shell(2)])]
        m = build_model(lat, [1, -1], S, ints, K=K)
        assert np.abs(m["H"](k) - closed_form(k, J1, K, D, S, J2, J3)).max() < 1e-12


def test_hermitian_and_metric():
    lat = honeycomb()
    m = build_model(lat, [1, -1], 1.0, [Interaction("heisenberg", 1.0, [b[:4] + (1,) for b in lat.shell(1)])], K=-0.1)
    H = m["H"](np.random.default_rng(2).normal(size=(16, 2)))
    assert np.abs(H - np.conj(np.swapaxes(H, -1, -2))).max() < 1e-13
    assert np.allclose(m["metric"], np.diag([1.0, -1.0])) and np.allclose(m["Sz"], np.diag([-1.0, 1.0]))
