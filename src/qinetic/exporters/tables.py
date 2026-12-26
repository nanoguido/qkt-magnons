"""Tables: JSON and CSV files written from results (no computation)."""
import csv
import json
import os

import numpy as np


def jsonable(x):
    """Nested results -> JSON-compatible lists and numbers (complex as [re, im])."""
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, complex):
        return [x.real, x.imag]
    return x


# ------------------------------------------------------------------ check / bands


_jsonable = jsonable


def write_json(obj, path, indent=None):
    """Write results as JSON; returns the path."""
    with open(path, "w") as f:
        json.dump(jsonable(obj), f, indent=indent)
    return path


def write_csv(rows, path):
    """List of flat dicts -> CSV."""
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader(); w.writerows(rows)


def bulk_tables(res, folder, T_K=None):
    """One CSV per observable/drive: linear and second-order coefficients versus T (code units; T_K: kelvin per
    code temperature unit, adds a T_K column)."""
    keys = sorted({k.split("_", 1)[1] for r in res for k in r if k.startswith(("linear_", "second_")) and
                   not k.endswith(("_total", "_exact"))})
    for tag in keys:
        rows = []
        for r in res:
            row = {"T": r["T"]}
            if T_K:
                row["T_K"] = r["T"] * T_K
            lin = r.get(f"linear_{tag}")
            if lin:
                row.update({f"linear_{k}": v for k, v in lin.items()})
            sec = r.get(f"second_{tag}")
            if sec:
                for n, comps in sec.items():
                    row.update({f"second_{n}_{c}": v for c, v in comps.items()})
            rows.append(row)
        with open(os.path.join(folder, f"bulk_{tag}.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader(); w.writerows(rows)
