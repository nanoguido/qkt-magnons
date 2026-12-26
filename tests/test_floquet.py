"""Floquet driving (models/floquet.py): Bessel harmonics, Oka-Aoki gap, helicity, 1/omega^2 accuracy, errors."""
import warnings

import numpy as np
import pytest
from scipy.special import jv

from qinetic.inputs import config as C
from qinetic.inputs.config import ConfigError
from qinetic.models import floquet as FQ
from qinetic.cli.main import topology

warnings.simplefilter("ignore")
GR = {"model": {"hamiltonian": "quadratic", "statistics": "fermi"}, "lattice": {"type": "honeycomb"},
      "hopping": [{"bonds": [[0, 1, 0, 0, -1.0], [0, 1, -1, 1, -1.0], [0, 1, 0, 1, -1.0]]}]}


def test_harmonics_are_bessel_functions_for_circular_light():
    m = C.model_from_config(GR)
    A0 = 0.7
    H = FQ.harmonics(m, A0, "left", mmax=2)
    pos = m.positions
    for R, X in m.bloch_table.items():
        Rc = R[0] * m.lattice.a1 + R[1] * m.lattice.a2
        for a, b in zip(*np.nonzero(np.abs(X) > 1e-12)):
            d = Rc + pos[b] - pos[a]
            if np.linalg.norm(d) < 1e-9:
                continue
            phi = np.arctan2(d[1], d[0])
            for mm in (-2, -1, 0, 1, 2):
                expect = X[a, b] * 1j ** mm * jv(mm, A0 * np.linalg.norm(d)) * np.exp(1j * mm * phi)
                assert abs(H[mm][R][a, b] - expect) < 1e-10


def test_oka_aoki_gap_helicity_and_linear():
    m = C.model_from_config(GR)
    K = (2 * m.lattice.b1 + m.lattice.b2) / 3
    w, A0 = 10.0, 0.05
    eL = FQ.effective_model(m, w, A0, "left")
    assert abs(np.diff(np.linalg.eigvalsh(eL.H(K)))[0] / (9 * A0 ** 2 / (2 * w)) - 1) < 2e-3
    assert topology(eL, N=36)["chern"] == [1, -1]
    assert topology(FQ.effective_model(m, w, A0, "right"), N=36)["chern"] == [-1, 1]
    assert np.allclose(FQ.effective_model(m, w, 0.0, "left").H(K), m.H(K))          # no drive: unchanged


def test_effective_model_against_exact_quasienergies():
    m = C.model_from_config(GR)
    k = (2 * m.lattice.b1 + m.lattice.b2) / 3 + np.array([0.1, 0.05])
    err = [np.max(np.abs(np.linalg.eigvalsh(FQ.effective_model(m, w, 0.4, "left").H(k))
                         - FQ.quasienergies(m, k, w, 0.4, "left", M=8)["eps"])) for w in (8.0, 16.0)]
    assert err[0] < 1e-3 and 3.6 < err[0] / err[1] < 4.4


def test_floquet_table_and_errors():
    c = dict(GR, floquet={"omega": 10.0, "A0": 0.1, "polarization": "right"})
    m = C.model_from_config(c)
    assert m.extra["floquet"]["polarization"] == "right" and "Floquet" in m.name
    with pytest.raises(ConfigError, match="omega"):
        C.model_from_config(dict(GR, floquet={"A0": 0.1}))
    with pytest.raises(ConfigError, match="pairing"):
        C.model_from_config({**GR, "pairing": [{"bonds": [[0, 1, 0, 0, 0.1]]}], "floquet": {"omega": 5, "A0": 0.1}})
    with pytest.raises(ConfigError, match="polarization"):
        C.model_from_config(dict(GR, floquet={"omega": 10.0, "A0": 0.1, "polarization": "elliptic"}))
