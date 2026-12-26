"""Tutorial 14: edge spin accumulation and ISHE voltage against Zhang and Cheng (2021), Eqs. (8) and (5)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from checks import Report, reference, results_folder, load, inputs  # noqa: E402

out = results_folder("tutorial_14")
zc = reference("zhang2021_edge_accumulation")
ex = inputs(out)["experiment"]
bars = []
for k, e in enumerate(ex, 1):
    d = load(out, f"experiment_{k}_edge.json")
    lam = e["lambda_um"] * 1e-6
    bars.append(dict(w=e["width_um"] * 1e-6, lam=lam, y=np.array(d["y_m"]), s=np.array(d["profile"][0]),
                     V=d["V_ISHE"][0]))

r = Report("Tutorial 14: edge spin accumulation, Zhang and Cheng (2021)")
# Eq. (8): open edges, rho_s(y) ~ sinh(y/lambda_m) / cosh(w/2lambda_m); the shape, normalised at the upper edge
b = bars[0]
shape = zc.rho_eq8(b["y"] / b["lam"], b["w"] / b["lam"])
ratio = b["s"] / b["s"][-1]
r.close(f"max |s(y)/s(w/2) - Eq. (8)|, w = {b['w'] * 1e6:g} um", np.max(np.abs(ratio - shape / shape[-1])), 0.0,
        atol=1e-10, source="Eq. (8)")
r.true("accumulation odd in y", np.allclose(b["s"], -b["s"][::-1], rtol=1e-10, atol=0), source="Eq. (8)")
# Eq. (8) at the edge: s(w/2) ~ tanh(w/2lambda_m) for bars of different widths
for c in bars[1:]:
    r.close(f"s_edge(w = {c['w'] * 1e6:g} um) / s_edge(w = {b['w'] * 1e6:g} um)", c["s"][-1] / b["s"][-1],
            np.tanh(c["w"] / (2 * c["lam"])) / np.tanh(b["w"] / (2 * b["lam"])), rtol=1e-8, source="Eq. (8): tanh(w/2l_m)")
# Eq. (5): V = const / [eta_m + coth(w/2l_m)(1 + 2 eta_e coth(d/l_e))], i.e. 1/V linear in coth(w/2l_m)
x = np.array([1 / np.tanh(c["w"] / (2 * c["lam"])) for c in bars])
yv = np.array([1 / c["V"] for c in bars])
p = np.polyfit(x, yv, 1)
r.close(f"Eq. (5): max relative deviation of 1/V from a line in coth(w/2l_m), {len(bars)} widths",
        np.max(np.abs(np.polyval(p, x) / yv - 1)), 0.0, atol=1e-8, source="Eq. (5)")
r.true("eta_m / (1 + 2 eta_e coth(d/l_e)) > 0 (intercept/slope)", p[1] / p[0] > 0, f"{p[1] / p[0]:.4g}",
       source="Eq. (5)")
r.finish()
