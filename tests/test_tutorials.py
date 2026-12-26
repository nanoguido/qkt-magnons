"""Every tutorial runs as documented and its check.py agrees with the publication.

For each tutorials/NN_*/input.toml: qkt check, qkt bands (periodic models), qkt run (when the file has a calculation
table), then check.py on the output folder.  Slow (paper-level grids): run on the cluster or with `pytest -m slow`."""
import os
import subprocess
import sys

import pytest

from qinetic.cli.main import main
from qinetic.inputs import config as C

HERE = os.path.dirname(os.path.abspath(__file__))
TUT = os.path.join(HERE, "..", "tutorials")
CASES = sorted(d for d in os.listdir(TUT) if os.path.isfile(os.path.join(TUT, d, "input.toml")))
RUN_TABLES = ("bulk", "ribbon", "torus", "flake", "heater", "light", "pump", "finite", "transport", "josephson", "experiment")


@pytest.mark.slow
@pytest.mark.parametrize("case", CASES)
def test_tutorial(case, tmp_path):
    folder = os.path.join(TUT, case)
    inp = os.path.join(folder, "input.toml")
    out = str(tmp_path / "out")
    cfg = C.load_raw(inp)
    assert main(["check", inp]) == 0
    if "lattice" in cfg:
        assert main(["bands", inp, "-o", out]) == 0
    if any(t in cfg for t in RUN_TABLES):
        assert main(["run", inp, "-o", out]) == 0
    r = subprocess.run([sys.executable, os.path.join(folder, "check.py"), out], capture_output=True, text=True)
    print(r.stdout[-3000:], r.stderr[-3000:])
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]


def test_every_tutorial_is_complete():
    for case in CASES:
        for f in ("input.toml", "README.md", "check.py"):
            assert os.path.isfile(os.path.join(TUT, case, f)), f"{case}: missing {f}"
