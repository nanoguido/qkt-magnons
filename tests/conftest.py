import os
import pytest
from qinetic import config as C

HERE = os.path.dirname(os.path.abspath(__file__))
EX = os.path.join(HERE, "..", "examples")


@pytest.fixture(scope="session")
def afm_cfg():
    return C.load(os.path.join(EX, "afm_honeycomb.toml"))


def afm_model(cfg, Bz=0.0, u=0.0):
    """Paper AFM with optional field Bz and strain u on the bonds along y."""
    cfg = dict(cfg)
    cfg["field"] = {"Bz": Bz}
    ints = list(cfg["interaction"])
    if u:
        ints.append({"type": "heisenberg", "J": u, "shell": 1, "direction": [0.0, 1.0]})
    cfg["interaction"] = ints
    return C.model_from_config(cfg)
