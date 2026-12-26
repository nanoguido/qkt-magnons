"""Tutorial 28: superconductors (fermionic Bogoliubov-de Gennes) and Majorana zero modes.  Checks:
  * Kitaev chain bands: E(k) = +-sqrt((2t cos k + mu)^2 + 4 Delta^2 sin^2 k) (Kitaev 2001, Eq. 13 in our sign);
  * Majorana number M = -1 for |mu| < 2t, +1 outside (Kitaev's Pfaffian invariant);
  * finite chain: two Majoranas at opposite ends; at mu = 0 the splitting falls exactly as ((t - Delta)/(t + Delta))^(L/2);
  * normal metal - Kitaev wire: G(0) = 2 e^2/h for every barrier, the peak narrows with the barrier; trivial wire:
    G(0) = 0 (Law, Lee and Ng, PRL 103, 237001 (2009));
  * s-wave superconductor, transparent interface: G = 2 G_N below the gap (Andreev), G -> G_N above it
    (Blonder, Tinkham and Klapwijk, PRB 25, 4515 (1982));
  * chiral p-wave superconductor (2D): thermal Hall conductance half-quantized, kappa_xy = -(C/2) pi^2 k_B^2 T / 3h,
    carried by one chiral Majorana edge mode (Read and Green, PRB 61, 10267 (2000))."""
import copy
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from checks import Report, results_folder, load, inputs  # noqa: E402

out = results_folder("tutorial_28")
cfg = inputs(out)
fin, nsj = load(out, "finite.json"), load(out, "andreev.json")

from qinetic import QKTGrid, analysis as AN                     # noqa: E402
from qinetic.engines import responses as R                    # noqa: E402
from qinetic.geometries import finite as FN, transport as TR   # noqa: E402
from qinetic.inputs import config as C                         # noqa: E402
from qinetic.cli.main import topology                          # noqa: E402

t, D, mu = -cfg["hopping"][0]["bonds"][0][4], cfg["pairing"][0]["bonds"][0][4], cfg["model"]["mu"]


def kitaev(mu_, D_=D):
    c = copy.deepcopy(cfg); c["model"]["mu"] = mu_; c["pairing"][0]["bonds"][0][4] = D_
    return C.model_from_config(c)


r = Report("Tutorial 28: Kitaev chain, Majorana zero modes, Andreev reflection")
m = kitaev(mu)
k = np.linspace(-np.pi, np.pi, 41)
Ek = np.array([np.linalg.eigvalsh(m.H(np.array([q, 0.0])))[1] for q in k])
r.close("bands vs the closed form, max deviation",
        np.max(np.abs(Ek - np.sqrt((2 * t * np.cos(k) + mu) ** 2 + 4 * D ** 2 * np.sin(k) ** 2))), 0.0, atol=1e-12,
        source="Kitaev 2001")
Ms = {x: AN.majorana_number(kitaev(x))["M"] for x in (-2.5, -1.9, 0.0, 1.0, 1.9, 2.1, 3.0)}
r.equal("Majorana number for mu = -2.5, -1.9, 0, 1, 1.9, 2.1, 3", list(Ms.values()), [1, -1, -1, -1, -1, 1, 1],
        source="M = -1 for |mu| < 2t")
mj = fin["majorana"]
r.true("30 sites: Majoranas at opposite ends", min(max(mj["left"]), 1 - min(mj["left"])) > 0.999,
       f"left-half weights {mj['left'][0]:.4f}, {mj['left'][1]:.4f}", source="one Majorana per end")
E10, E20 = FN.majorana_modes(kitaev(0.0), 10)["E0"], FN.majorana_modes(kitaev(0.0), 20)["E0"]
r.close("mu = 0: splitting E0(20) / E0(10)", E20 / E10, ((t - D) / (t + D)) ** 5, rtol=1e-3,
        source="((t - Delta)/(t + Delta))^(L/2)")
i0 = int(np.argmin(np.abs(np.asarray(nsj["E"]))))
r.close("G(0), barrier U = 1 (qkt run)", nsj["G"][i0], 2.0, atol=1e-6, source="Majorana: 2 e^2/h")
width = []
for U in (0.0, 1.0, 3.0):
    g = TR.andreev_conductance(m, 1, [1e-6, 0.05], Nx=5, barrier=U)["G"]
    r.close(f"G(0), barrier U = {U:g}", g[0], 2.0, atol=1e-6, source="any barrier")
    width.append(g[1])
r.true("the peak narrows with the barrier: G(0.05) for U = 0, 1, 3", width[0] > width[1] > width[2],
       ", ".join(f"{w:.3f}" for w in width), source="Law, Lee, Ng")
gt = TR.andreev_conductance(kitaev(2.5), 1, [1e-6], Nx=5, barrier=1.0, lead_mu=1.0)["G"][0]
r.close("trivial wire (mu = 2.5): G(0)", gt, 0.0, atol=1e-6, source="no Majorana")

sw = C.model_from_config({"model": {"hamiltonian": "quadratic", "statistics": "fermi", "mu": 0.5},
                          "lattice": {"a1": [1.0, 0.0], "a2": [0.0, 1.0], "sites": [[0, 0], [0, 0]]},
                          "hopping": [{"bonds": [[0, 0, 1, 0, -1.0], [1, 1, 1, 0, -1.0]]}],
                          "pairing": [{"bonds": [[0, 1, 0, 0, 0.1]]}]})          # Delta c^dag_up c^dag_down
gs = TR.andreev_conductance(sw, 1, [1e-4, 0.6], Nx=40)["G"]
r.close("s-wave, transparent: G below the gap (e^2/h)", gs[0], 4.0, atol=0.02, source="2 G_N, G_N = 2 (spin)")
r.close("s-wave, transparent: G far above the gap", gs[1], 2.0, atol=0.02, source="G_N")

px = C.model_from_config({"model": {"hamiltonian": "quadratic", "statistics": "fermi", "mu": -1.0},
                          "lattice": {"a1": [1.0, 0.0], "a2": [0.0, 1.0], "sites": [[0, 0]]},
                          "hopping": [{"bonds": [[0, 0, 1, 0, -1.0], [0, 0, 0, 1, -1.0]]}],
                          "pairing": [{"bonds": [[0, 0, 1, 0, 0.5], [0, 0, 0, 1, 0.0, 0.5]]}]})   # p_x + i p_y
Cf = topology(px, N=60)["chern"][0]                            # the filled (negative-energy) Bogoliubov band
T = 0.02
kxy = R.linear(QKTGrid(px, N=120, shift=0.37), T, "heat", "gradient")["hall"] / px.lattice.cell_area
r.close("p + ip: kappa_xy / (pi^2 T / 3h)", kxy / (np.pi * T / 6), -Cf / 2, rtol=1e-4,
        source="half quantum, -C/2 (Read, Green)")
r.finish()
