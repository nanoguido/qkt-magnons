"""Virtual experiments from the input file ([[experiment]] tables, experiments/runners.py)."""
import json
import os

import numpy as np

from qinetic import config as C
from qinetic.experiments.runners import run_all

EX = os.path.join(os.path.dirname(__file__), "..", "examples", "mnps3_experiments.toml")


def test_experiments_from_the_input_file(tmp_path):
    cfg = C.load(EX)
    for ex in cfg["experiment"]:
        ex["N"] = 40
        if ex["type"] == "neutron":
            ex["n"] = 30; ex["omega"] = {"start": 0.0, "stop": 16.0, "num": 41}
    files = run_all(C.model_from_config(cfg), cfg, str(tmp_path), log=lambda *a: None)
    assert len(files) == 2 * len(cfg["experiment"]) and all(os.path.exists(f) for f in files)
    lock = json.load(open(next(f for f in files if f.endswith("lockin.json"))))
    a = np.asarray(lock["angles"]); v = np.asarray(lock["dT_perp_2w"])
    assert len(lock["dT_perp_2w_imag"]) == len(v)                    # the quadrature (Y) is kept
    # C3 trefoil: the 2-omega transverse signal goes as sin 3 theta
    assert abs(v[a == 0.0][0]) < 1e-3 * np.abs(v).max() and np.sign(v[a == 30.0][0]) == -np.sign(v[a == 90.0][0])
    edge = json.load(open(next(f for f in files if f.endswith("edge.json"))))
    p = np.asarray(edge["profile"][0])
    assert np.allclose(p, -p[::-1], atol=1e-6 * np.abs(p).max())   # opposite accumulations at the two edges
