"""Command line: clear messages for ordinary mistakes (no tracebacks), warnings for unknown keys, --version."""
import os
import shutil

import pytest

from qinetic.cli.main import main
from qinetic.inputs import config as C
from qinetic.inputs.validate import unknown_keys

HERE = os.path.dirname(os.path.abspath(__file__))
EX = os.path.join(HERE, "..", "examples")
EXAMPLES = sorted(f for f in os.listdir(EX) if f.endswith(".toml"))


@pytest.mark.parametrize("name", EXAMPLES)
def test_examples_have_no_unknown_keys(name):
    assert unknown_keys(C.load(os.path.join(EX, name))) == []


def _variant(tmp_path, old, new):
    src = open(os.path.join(EX, "afm_honeycomb.toml")).read()
    assert old in src
    p = tmp_path / "x.toml"; p.write_text(src.replace(old, new, 1)); return str(p)


def test_typo_in_a_key_is_reported(tmp_path, capsys):
    f = _variant(tmp_path, "Bz = 0.0", "bz = 0.5")
    assert main(["check", f]) == 0
    err = capsys.readouterr().err
    assert "[field]: unknown key 'bz'" in err and "did you mean 'Bz'" in err


def test_typo_in_a_table_is_reported(tmp_path, capsys):
    f = _variant(tmp_path, "[anisotropy]", "[anisotrophy]")
    main(["check", f])
    assert "unknown table [anisotrophy] (did you mean 'anisotropy'?)" in capsys.readouterr().err


@pytest.mark.parametrize("old,new,code,text", [
    ("J = 1.0", 'J = "one"', 2, "'J' must be a number"),     # wrong type: caught before any calculation
    ("[model]", "[model", 2, "not valid TOML"),
])
def test_errors_are_one_line(tmp_path, capsys, old, new, code, text):
    f = _variant(tmp_path, old, new)
    assert main(["check", f]) == code
    err = capsys.readouterr().err
    assert text in err and "Traceback" not in err


def test_missing_file(capsys):
    assert main(["check", "no_such_file.toml"]) == 2
    assert "file not found" in capsys.readouterr().err


def test_check_creates_no_folder(tmp_path):
    out = tmp_path / "out"
    main(["check", os.path.join(EX, "afm_honeycomb.toml"), "-o", str(out)])
    assert not out.exists()


def test_version(capsys):
    with pytest.raises(SystemExit):
        main(["--version"])
    assert capsys.readouterr().out.startswith("qinetic ")


def test_bad_temperature_unit(tmp_path, capsys):
    f = _variant(tmp_path, "[calculation]", '[units]\ntemperature = "kelvin"\n\n[calculation]')
    assert main(["run", f, "-o", str(tmp_path / "o")]) == 2
    assert "'temperature' must be one of" in capsys.readouterr().err


def test_bands_writes_data(tmp_path):
    assert main(["bands", os.path.join(EX, "afm_honeycomb.toml"), "-o", str(tmp_path)]) == 0
    import numpy as np
    d = np.loadtxt(tmp_path / "bands.csv", delimiter=",")
    assert d.shape[1] == 3 + 2 and np.all(d[:, 3:] > 0)


def test_output_folder_is_self_describing(tmp_path):
    import json
    assert main(["bands", os.path.join(EX, "afm_honeycomb.toml"), "-o", str(tmp_path)]) == 0
    meta = json.load(open(tmp_path / "meta.json"))
    assert meta["command"] == "qkt bands" and meta["finished"] and meta["qinetic_version"]
    assert "normalisation" in meta["conventions"] and meta["inputs"]["model"]["S"] == 1.0
    assert (tmp_path / "input.toml").read_text() == open(os.path.join(EX, "afm_honeycomb.toml")).read()


def test_input_reference_is_up_to_date():
    """docs/input_reference.md is generated from the schema: regenerate it with `qkt schema > docs/input_reference.md`."""
    from qinetic.inputs.schema import reference_markdown
    assert open(os.path.join(HERE, "..", "docs", "input_reference.md")).read().strip() == reference_markdown().strip()


def test_run_bulk_with_units(tmp_path):
    """A small run in physical units: temperatures in kelvin, T_K column, meta.json with the column meanings."""
    import csv
    import json
    src = open(os.path.join(EX, "afm_honeycomb.toml")).read()
    src = src.replace("temperatures = { start = 0.2, stop = 2.0, num = 10 }", 'temperatures = ["10 K", "20 K"]')
    src = src.replace("N = 120", "N = 16").replace("[calculation]", "[units]\nenergy_meV = 1.0\n\n[calculation]")
    assert 'temperatures = ["10 K"' in src and "N = 16" in src
    f = tmp_path / "x.toml"; f.write_text(src.replace("plots = true", "plots = false"))
    assert main(["run", str(f), "-o", str(tmp_path / "o")]) == 0
    rows = list(csv.DictReader(open(tmp_path / "o" / "bulk_heat_gradient.csv")))
    assert [round(float(r["T_K"]), 6) for r in rows] == [10.0, 20.0]
    assert "second_n=<n>_<c;ab>" in json.load(open(tmp_path / "o" / "meta.json"))["columns"]


def test_bands_writes_topology(tmp_path):
    """Owerre (2016) honeycomb FM: Chern numbers (-1, +1) of the two magnon bands."""
    import json
    f = os.path.join(HERE, "..", "benchmarks", "owerre2016_honeycomb_fm", "model.toml")
    assert main(["bands", f, "-o", str(tmp_path)]) == 0
    top = json.load(open(tmp_path / "topology.json"))
    assert top["isolated"] and top["chern"] == [-1, 1]
