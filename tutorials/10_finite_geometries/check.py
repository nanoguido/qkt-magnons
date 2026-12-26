"""Tutorial 10: bulk, ribbon, torus and flake of the Neel antiferromagnet against Saez, Qaiumzadeh and Troncoso
(2026): Table IV (bulk coefficients at k_BT = J1) and the exact statements of the method (no net current around a
torus, continuity on every site of a flake, PT: no magnetization)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from checks import Report, results_folder, load, inputs  # noqa: E402

out = results_folder("tutorial_10")
cfg = inputs(out)
# Table IV of the paper (AFM, Bz = 0, k_BT = J1, per cell), as printed: kappa^(2), kappa^(0) of x;yy; kappa^(1) = 0
K2, K0 = 0.203, -0.0403
bulk = load(out, "bulk.json")[0]["second_heat_gradient"]
rib = load(out, "ribbon.json")[0]
tor = load(out, "torus.json")[0]
flk = load(out, "flake.json")[0]
tau = rib["tau"]
paper = K2 * tau ** 2 + K0                       # the bulk coefficient at this tau

r = Report("Tutorial 10: finite geometries, Saez, Qaiumzadeh and Troncoso (2026)")
r.close("bulk kappa2_{x;yy}", bulk["n=2"]["x;yy"], K2, atol=5e-4, source="Table IV (3 digits)")
r.close("bulk kappa0_{x;yy}", bulk["n=0"]["x;yy"], K0, atol=5e-5, source="Table IV (3 digits)")
r.close("bulk kappa1 (all components)", max(abs(v) for v in bulk["n=1"].values()), 0.0, atol=1e-10,
        source="Table IV: 0 (PT)")
r.close(f"ribbon centre, tau = {tau:g}", rib["centre"], paper, rtol=0.01, source="= bulk, kappa2 tau^2 + kappa0")
r.close("ribbon magnetization at the centre", rib["magnetization_centre"], 0.0, atol=1e-8, source="PT: M = 0")
r.close(f"torus local coefficient, tau = {tor['tau']:g}", tor["local"], K2 * tor["tau"] ** 2 + K0, rtol=0.01,
        source="-> bulk as (q l)^2")
r.close("torus net current / peak current", tor["mean"] / np.abs(tor["second_order_current"]).max(), 0.0,
        atol=1e-10, source="exact: j = d/dy [mu T']")
r.close("flake continuity, spin (orders 0, 1, 2)", max(flk["continuity_error"]), 0.0, atol=1e-12,
        source="exact")
r.close("flake continuity, energy (orders 0, 1, 2)", max(flk["continuity_error_energy"]), 0.0, atol=1e-12,
        source="exact")
r.finish()
