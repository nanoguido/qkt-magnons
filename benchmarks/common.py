"""Shared helpers of the benchmark cases: results folder, saving with provenance, report."""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "..", "src"))

from qinetic.analysis import provenance  # noqa: E402


def results(case_file):
    folder = os.path.join(os.path.dirname(os.path.abspath(case_file)), "results")
    os.makedirs(folder, exist_ok=True)
    return folder


def save(case_file, data, inputs):
    """data: dict of arrays -> results/data.npz;  inputs: dict -> results/meta.json (with code provenance)."""
    folder = results(case_file)
    np.savez(os.path.join(folder, "data.npz"), **data)
    provenance.save(folder, inputs)


def load(case_file):
    return dict(np.load(os.path.join(results(case_file), "data.npz")))


def report(case_file, checks):
    """checks: list of (name, value, criterion string, passed bool) -> results/report.json; prints a table."""
    rows = [dict(check=n, value=float(v) if np.ndim(v) == 0 else np.asarray(v).tolist(), criterion=c, passed=bool(p))
            for n, v, c, p in checks]
    ok = all(r["passed"] for r in rows)
    with open(os.path.join(results(case_file), "report.json"), "w") as f:
        json.dump(dict(passed=ok, checks=rows), f, indent=1)
    for r in rows:
        print(f"  [{'ok' if r['passed'] else 'FAIL'}] {r['check']}: {r['value']}  ({r['criterion']})")
    print("PASSED" if ok else "NOT PASSED")
    return ok
