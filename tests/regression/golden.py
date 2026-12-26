"""Golden numbers: reference values of small, fast models, stored to detect any numerical change during refactors.

    python tests/regression/golden.py          # (re)generate golden.json -- only when a change is intended

Each case: example TOML -> model -> coarse grid -> eigenvalues, linear and second-order coefficients and, for magnon
models, the DC light current.  Values that the code refuses to compute are stored as the error class name."""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EX = os.path.join(HERE, "..", "..", "examples")
OUT = os.path.join(HERE, "golden.json")

# (example, grid N, temperature, observables, light?)
CASES = [("afm_honeycomb", 24, 0.8, ("heat", "spin"), True),
         ("fm_honeycomb", 24, 0.8, ("heat", "spin"), True),
         ("kagome_fm", 18, 0.6, ("heat", "spin"), False),
         ("kagome_afm_jarosite", 18, 0.6, ("heat",), False),
         ("lieb_ferrimagnet", 18, 0.6, ("heat", "spin"), False),
         ("phonons_hbn", 18, 0.5, ("heat",), False),
         ("bosons_quadratic", 18, 0.5, ("heat",), False),
         ("square_fm_magnon_polarons", 16, 0.5, ("heat",), False)]


def _clean(x):
    x = np.asarray(x)
    if np.iscomplexobj(x):
        return {"re": _clean(x.real), "im": _clean(x.imag)}
    return np.where(np.isfinite(x), x, np.nan).tolist()


def compute(name, N, T, observables, light):
    from qinetic import config, QKTGrid, responses as R
    m = config.model_from_config(config.load(os.path.join(EX, name + ".toml")))
    g = QKTGrid(m, N=N, shift=config.grid_shift(m))           # as qkt run does (Goldstone modes)
    out = {"eig": _clean(np.sort(g.L.reshape(-1, g.L.shape[-1])[:: max(1, g.L.size // g.L.shape[-1] // 12)], axis=-1))}
    for ob in observables:
        for key, f in (("linear", lambda: R.linear(g, T, ob, "gradient")),
                       ("second", lambda: R.second_order(g, T, ob, "gradient"))):
            try:
                v = f()
                out[f"{key}_{ob}"] = {k: _clean(x) for k, x in v.items()} if isinstance(v, dict) else [_clean(x) for x in v]
            except Exception as e:                      # noqa: BLE001  (record refusals too)
                out[f"{key}_{ob}"] = type(e).__name__
    if light:
        v = R.light(g, 1.5, [1.0, 0.5j], T, gamma=0.1, observable="spin")
        out["light_spin"] = {k: _clean(x) for k, x in v.items()}
    return out


def compare(ref, new, path=""):
    """List of human-readable differences (rtol 1e-7, atol 1e-11)."""
    if isinstance(ref, dict):
        if not isinstance(new, dict) or set(ref) != set(new):
            return [f"{path}: keys {sorted(ref) if isinstance(ref, dict) else ref} -> {sorted(new) if isinstance(new, dict) else new}"]
        return [d for k in ref for d in compare(ref[k], new[k], f"{path}/{k}")]
    if isinstance(ref, str) or isinstance(new, str):
        return [] if ref == new else [f"{path}: {ref} -> {new}"]
    a, b = np.asarray(ref, float), np.asarray(new, float)
    if a.shape != b.shape:
        return [f"{path}: shape {a.shape} -> {b.shape}"]
    ok = np.isclose(a, b, rtol=1e-7, atol=1e-11, equal_nan=True)
    if ok.all():
        return []
    i = np.unravel_index(np.argmax(~ok), a.shape)
    return [f"{path}: {(~ok).sum()} values differ, e.g. {a[i]!r} -> {b[i]!r} at {i}"]


if __name__ == "__main__":
    sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))
    res = {}
    for c in CASES:
        t = time.time(); res[c[0]] = compute(*c); print(f"{c[0]:28s} {time.time() - t:5.1f} s")
    json.dump(res, open(OUT, "w"), indent=0)
    print("wrote", OUT)
