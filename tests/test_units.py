"""Quantities written with units in the input file give the same numbers as plain code units."""
import os

import numpy as np
import pytest

from qinetic import units as U
from qinetic.inputs import config as C
from qinetic.inputs.validate import prepare

EX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "examples")


def test_conversions():
    E = 2.0                                                    # energy unit = 2 meV
    assert U.to_code("4 meV", "energy", E) == pytest.approx(2.0)
    assert U.to_code("23.2 K", "temperature", E) == pytest.approx(U.KB * 23.2 / (2 * U.MEV))
    assert U.to_code("1 ps", "time", E) == pytest.approx(1e-12 * 2 * U.MEV / U.HBAR)
    assert U.to_code("1 T", "field", E, g=2.0) == pytest.approx(2 * U.MU_B / (2 * U.MEV))
    assert U.to_code("1 THz", "energy", E) == pytest.approx(U.HPLANCK * 1e12 / (2 * U.MEV))
    with pytest.raises(U.UnitError):
        U.to_code("3 ps", "energy", E)
    with pytest.raises(U.UnitError):
        U.to_code("3 meV", "energy", None)                     # needs [units] energy_meV


def _base():
    cfg = C.load_raw(os.path.join(EX, "afm_honeycomb.toml"))
    cfg["units"] = {"energy_meV": 1.5}
    return cfg


def test_unit_strings_equal_plain_numbers():
    a, b = _base(), _base()
    a["interaction"][0]["J"] = "3 meV"; b["interaction"][0]["J"] = 2.0
    a["field"] = {"Bz": "1 T"}; b["field"] = {"Bz": 2 * U.MU_B / (1.5 * U.MEV)}
    a["anisotropy"]["K"] = "-0.15 meV"; b["anisotropy"]["K"] = -0.1
    ca, _ = prepare(a); cb, _ = prepare(b)
    ka = np.sort(np.linalg.eigvals(C.model_from_config(ca).H(np.array([[0.3, 0.2]])))[0].real)
    kb = np.sort(np.linalg.eigvals(C.model_from_config(cb).H(np.array([[0.3, 0.2]])))[0].real)
    assert np.allclose(ka, kb)


def test_temperatures_in_kelvin():
    a = _base(); a["calculation"] = {"temperatures": ["10 K", "20 K"]}
    c, _ = prepare(a)
    assert c["calculation"]["temperatures"] == pytest.approx([10.0, 20.0]) and c["units"]["temperature"] == "K"
    b = _base(); b["calculation"] = {"temperatures": {"start": "1 meV", "stop": "2 meV", "num": 3}}
    c, _ = prepare(b)
    assert c["calculation"]["temperatures"]["start"] == pytest.approx(U.MEV / U.KB)


def test_experiment_units_and_tau_name():
    cfg = C.load_raw(os.path.join(EX, "mnps3_experiments.toml"))
    ex = next(e for e in cfg["experiment"] if e["type"] == "edge")
    ex.pop("tau_ps", None); ex["tau"] = "200 fs"; ex["width_um"] = "0.03 mm"
    c, notes = prepare(cfg)
    e2 = next(e for e in c["experiment"] if e["type"] == "edge")
    assert e2["tau_ps"] == pytest.approx(0.2) and e2["width_um"] == pytest.approx(30.0) and "tau" not in e2


def test_wrong_unit_is_an_input_error():
    a = _base(); a["interaction"][0]["J"] = "3 ps"
    with pytest.raises(C.ConfigError, match="not a energy|is not a"):
        prepare(a)


def test_plain_files_unchanged():
    raw = C.load_raw(os.path.join(EX, "mnps3.toml"))
    assert prepare(raw)[0] == raw


def test_deprecated_names_still_work():
    raw = C.load_raw(os.path.join(EX, "afm_honeycomb_heater.toml"))
    raw["bulk"]["heater"] = raw["bulk"].pop("heater_harmonics")
    raw["heater"]["relaxed"] = raw["heater"].pop("relax_order")
    c, notes = prepare(raw)
    assert c["bulk"]["heater_harmonics"] is True and c["heater"]["relax_order"] is True
    assert any("'heater' is now called 'heater_harmonics'" in n for n in notes)
    assert not any("unknown key" in n for n in notes)
