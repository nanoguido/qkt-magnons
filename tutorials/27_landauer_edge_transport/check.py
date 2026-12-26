"""Tutorial 27: Landauer-Buttiker transport through the Haldane Chern insulator (16-cell zigzag ribbon, two clean
leads, 30 disordered layers).  Checks:
  * clean ribbon: T(E) is an integer (number of open channels) at every energy;
  * in the bulk gap T = |C| = 1 (one chiral edge channel; C from the Wilson-loop / FHS topology of tutorial 18);
  * disorder W = 1: in the gap T stays 1 (no backscattering of a chiral channel), in the bands it collapses;
  * trivial phase (M = 0.7 > 3 sqrt3 t2): T = 0 in the gap;
  * linear response at mu: G = e^2/h, Lorenz number kappa / (G T) = pi^2 / 3 (Wiedemann-Franz), S ~ 0."""
import copy
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from checks import Report, results_folder, load, inputs  # noqa: E402

out = results_folder("tutorial_27")
cfg = inputs(out)
res = load(out, "transport.json")
E, T = np.asarray(res["E"]), np.asarray(res["T"])

from qinetic.geometries import transport as TR                 # noqa: E402
from qinetic.inputs import config as C                         # noqa: E402
from qinetic.cli.main import topology                          # noqa: E402

model = C.model_from_config(cfg)
Ny = cfg["transport"]["Ny"]
mu = cfg["model"]["mu"]
gap = 3 * np.sqrt(3) * 0.1 - 0.2                               # bulk gap: |E| < 3 sqrt3 t2 - M, E measured from 0
in_gap = (np.abs(E + mu) < gap - 0.1) & (np.abs(E + mu) > 0.05)   # away from the band edges and the E = 0 crossing
r = Report("Tutorial 27: Landauer transport through the Haldane Chern insulator")

clean = TR.transmission(model, Ny, E)["T"]
r.close("clean: max |T - nearest integer|", np.max(np.abs(clean - np.round(clean))), 0.0, atol=1e-5,
        source="open channels")
C_band = topology(model, N=60)["chern"]
r.close("clean, in the gap: T", np.mean(clean[in_gap]), abs(C_band[0]), atol=1e-6, source="T = |C| (tutorial 18)")
r.close("disorder W = 1, in the gap: T", np.mean(T[in_gap]), 1.0, atol=2e-3, source="chiral channel: no backscattering")
band = (np.abs(E + mu) > 1.0) & (clean > 0)
r.true("disorder W = 1, in the bands: T / T_clean", np.mean(T[band] / clean[band]) < 0.5,
       f"{np.mean(T[band] / clean[band]):.3f}", source="bulk channels backscatter")
c = copy.deepcopy(cfg)
c["onsite"][0]["eps"], c["onsite"][1]["eps"] = 0.7, -0.7
triv = TR.transmission(C.model_from_config(c), Ny, [0.0 - mu + 0.02])["T"][0]
r.close("trivial phase (M = 0.7): T in the gap", triv, 0.0, atol=1e-6, source="C = 0")
for lr in res["linear_response"]:
    r.close(f"T = {lr['T']:g}: G (e^2/h)", lr["G"], 1.0, atol=2e-3, source="one channel")
    r.close(f"T = {lr['T']:g}: Lorenz number", lr["lorenz"], np.pi ** 2 / 3, rtol=2e-3, source="Wiedemann-Franz")
r.finish()
