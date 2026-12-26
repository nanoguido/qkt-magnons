"""Magnon-phonon hybrids (models/magnetoelastic.py, [[magnetoelastic]] in the input)."""
import copy
import os

import numpy as np

from qinetic import config as C, QKTGrid, responses as R
from qinetic.engines.diagonalize import colpa_grid

EX = os.path.join(os.path.dirname(__file__), "..", "examples", "square_fm_magnon_polarons.toml")


def _cfg(kappa=0.1, J=-0.2):
    c = C.load(EX)
    c["interaction"][0]["J"] = J
    for t in c["magnetoelastic"]:
        t["bonds"] = [b[:4] + [x * kappa / 0.1 for x in b[4:]] for b in t["bonds"]]
    return c


def _bands(m, k):
    L = colpa_grid(m["H"](k), np.diag(m["metric"]))[0]
    return np.sort(np.where(L > 0, L, np.nan), -1)[..., : L.shape[-1] // 2]


def _chern_lattice(g, band):
    """Fukui-Hatsugai-Suzuki Chern number of a particle band with the bosonic inner product."""
    eta = np.diag(g.eta)
    u = g.T[..., :, band]
    u1 = np.roll(u, -1, axis=0); u1[-1] = u[0] * np.exp(1j * (g.rhat @ g.b1))
    u2 = np.roll(u, -1, axis=1); u2[:, -1] = u[:, 0] * np.exp(1j * (g.rhat @ g.b2))
    link = lambda a, b: np.einsum("...i,i,...i->...", np.conj(a), eta, b)
    U1, U2 = link(u, u1), link(u, u2)
    F = np.angle(U1 * np.roll(U2, -1, axis=0) * np.conj(np.roll(U1, -1, axis=1)) * np.conj(U2))
    return float(np.sum(F) / (2 * np.pi))


def test_no_coupling_gives_the_two_spectra():
    c0 = _cfg(kappa=0.0)
    m = C.model_from_config(c0)
    cm = copy.deepcopy(c0); cm.pop("magnetoelastic"); cm["model"]["bdg"] = True
    cp = copy.deepcopy(c0); cp["model"]["hamiltonian"] = "phonons"
    k = np.stack([np.linspace(0.05, np.pi, 50), np.linspace(0.0, 1.0, 50)], -1)
    union = np.sort(np.c_[_bands(C.model_from_config(cm), k), _bands(C.model_from_config(cp), k)], 1)
    assert np.nanmax(np.abs(_bands(m, k) - union)) < 1e-12


def test_anticrossing_and_chern_numbers():
    """The coupling opens the magnon-phonon crossing; with one crossing ring the hybrid bands carry C = -+1."""
    g = QKTGrid(C.model_from_config(_cfg()), N=60, shift=0.5)
    assert g.min_gap > 0.05
    assert round(_chern_lattice(g, 0)) == -1 and round(_chern_lattice(g, 1)) == 1
    # two crossing rings (a wide magnon band crosses the phonon branch twice): the contributions cancel
    g2 = QKTGrid(C.model_from_config(_cfg(J=-1.0)), N=60, shift=0.5)
    assert round(_chern_lattice(g2, 1)) == 0


def test_thermal_hall_needs_the_coupling():
    k0 = R.linear(QKTGrid(C.model_from_config(_cfg(kappa=0.0)), N=40, shift=0.5), 0.5, "heat")["hall"]
    k1 = R.linear(QKTGrid(C.model_from_config(_cfg()), N=40, shift=0.5), 0.5, "heat")["hall"]
    assert abs(k0) < 1e-10 and abs(k1) > 1e-3
