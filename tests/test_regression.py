"""Golden numbers (tests/regression/golden.json): any numerical change in bands, linear, second-order or light
responses of eight small models fails here.  If a change is intended, regenerate with
`python tests/regression/golden.py` and say why in the commit message."""
import importlib.util
import json
import os

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("golden", os.path.join(HERE, "regression", "golden.py"))
G = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(G)
REF = json.load(open(G.OUT))


@pytest.mark.parametrize("case", G.CASES, ids=[c[0] for c in G.CASES])
def test_golden_numbers(case):
    diffs = G.compare(REF[case[0]], json.loads(json.dumps(G.compute(*case))))
    assert not diffs, "\n".join(diffs[:10])


EXAMPLES = sorted(f for f in os.listdir(os.path.join(HERE, "..", "examples")) if f.endswith(".toml"))


@pytest.mark.parametrize("name", EXAMPLES)
def test_every_example_builds(name):
    """Every example input file parses and builds its model (what `qkt check` does first)."""
    from qinetic import config
    cfg = config.load(os.path.join(HERE, "..", "examples", name))
    config.model_from_config(cfg)
