"""Tutorial 29: Floquet engineering with light (high-frequency effective Hamiltonian).  Checks:
  magnons (the run: honeycomb ferromagnet, no DMI, circular light through the Aharonov-Casher phase):
  * photo-induced gap at K: 2 (v A0)^2 / omega, v = 3 J S / 2, to leading order (Owerre 2017);
  * the k = 0 magnon is lifted by dynamical localization: every bond is renormalized by J_0(A0 |d|),
        E(Gamma) = B + 3 |J1| S (1 - J_0(A0)) + 6 |J2| S (1 - J_0(sqrt3 A0));
  * Chern numbers +-1 and a thermal Hall effect whose sign follows the helicity; none for linear light;
  graphene (electrons, Oka and Aoki, PRB 79, 081406 (2009); Kitagawa et al., PRB 84, 235108 (2011)):
  * gap 9 t^2 A0^2 / (2 omega) at K and K', Chern +-1 with the helicity, Hall conductance C e^2/h with mu in the gap;
  * linear light: the Dirac point moves but stays gapless;
  * the effective Hamiltonian against the exact Floquet quasienergies (Sambe space): error ~ 1/omega^2."""
import copy
import os
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import j0

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from checks import Report, results_folder, load, inputs  # noqa: E402

out = results_folder("tutorial_29")
cfg = inputs(out)
rows = load(out, "bulk.json")

from qinetic import QKTGrid                                    # noqa: E402
from qinetic.engines import responses as R                    # noqa: E402
from qinetic.inputs import config as C                         # noqa: E402
from qinetic.models import floquet as FQ                       # noqa: E402
from qinetic.cli.main import topology                          # noqa: E402

S, J1, J2 = cfg["model"]["S"], abs(cfg["interaction"][0]["J"]), abs(cfg["interaction"][1]["J"])
B = cfg["field"]["Bz"]
w, A0 = cfg["floquet"]["omega"], cfg["floquet"]["A0"]


def driven(pol, c0=cfg):
    c = copy.deepcopy(c0); c["floquet"]["polarization"] = pol
    return C.model_from_config(c)


r = Report("Tutorial 29: Floquet engineering with circular light")
mL = driven("left")
lat = mL.lattice
K = (lat.b1 + lat.b2) / 3
weak = copy.deepcopy(cfg); weak["floquet"]["A0"] = 0.1                 # leading order: a weak drive
gK = np.diff(np.linalg.eigvalsh(C.model_from_config(weak).H(K)))[0]
r.close("magnons, A0 = 0.1: photo-induced gap at K", gK, 2 * (1.5 * J1 * S * 0.1) ** 2 / w, rtol=5e-3,
        source="2 (v A0)^2 / omega, leading order")
EG = np.linalg.eigvalsh(mL.H(np.zeros(2)))[0]
r.close("magnons: E(Gamma)", EG, B + 3 * J1 * S * (1 - j0(A0)) + 6 * J2 * S * (1 - j0(np.sqrt(3) * A0)), rtol=1e-6,
        source="dynamical localization, J_0")
r.equal("magnons: Chern numbers, left / right", [topology(mL, N=48)["chern"], topology(driven("right"), N=48)["chern"]],
        [[1, -1], [-1, 1]], source="helicity")
T = rows[1]["T"]
kL = rows[1]["linear_heat_gradient"]["hall"]
kL_api = R.linear(QKTGrid(mL, N=90, shift=0.37), T, "heat", "gradient")["hall"]
kR = R.linear(QKTGrid(driven("right"), N=90, shift=0.37), T, "heat", "gradient")["hall"]
kLin = R.linear(QKTGrid(driven("linear"), N=90, shift=0.37), T, "heat", "gradient")["hall"]
r.true(f"magnons: kappa_xy (T = {T:g}), left", abs(kL) > 1e-4, f"{kL:+.4e}", source="photo-induced")
r.close("  qkt run vs the API (another k-grid offset)", kL_api, kL, rtol=1e-3, source="grid")
r.close("  right = -left (same grid)", kR, -kL_api, rtol=1e-9, source="helicity")
r.close("  linear", kLin, 0.0, atol=1e-12, source="no time-reversal breaking")

gr = {"model": {"hamiltonian": "quadratic", "statistics": "fermi"}, "lattice": {"type": "honeycomb"},
      "hopping": [{"bonds": [[0, 1, 0, 0, -1.0], [0, 1, -1, 1, -1.0], [0, 1, 0, 1, -1.0]]}], "charges": {"charge": [1, 1]}}
g0 = C.model_from_config(gr)
Kg = (2 * g0.lattice.b1 + g0.lattice.b2) / 3
wg, Ag = 10.0, 0.1
eL = FQ.effective_model(g0, wg, Ag, "left")
for name, k in (("K", Kg), ("K'", -Kg)):
    r.close(f"graphene: gap at {name}", np.diff(np.linalg.eigvalsh(eL.H(k)))[0], 9 * Ag ** 2 / (2 * wg), rtol=5e-3,
            source="Oka-Aoki: 9 t^2 A0^2 / (2 omega)")
r.equal("graphene: Chern, left / right", [topology(eL, N=48)["chern"],
                                          topology(FQ.effective_model(g0, wg, Ag, "right"), N=48)["chern"]],
        [[1, -1], [-1, 1]], source="Kitagawa et al.")
eS = FQ.effective_model(g0, wg, 0.5, "left")                            # a larger gap, 0.11: resolved on 240^2
sxy = R.linear(QKTGrid(eS, N=240, shift=0.37), 1e-3, "charge", "electric")["hall"] / g0.lattice.cell_area * 2 * np.pi
r.close("graphene, A0 = 0.5: |sigma_xy| (e^2/h), mu in the gap", abs(sxy), 1.0, atol=3e-3, source="|C| = 1")
eLin = FQ.effective_model(g0, wg, 0.2, "linear")
gmin = minimize(lambda k: np.diff(np.linalg.eigvalsh(eLin.H(np.asarray(k))))[0], Kg, method="Nelder-Mead",
                options=dict(xatol=1e-10, fatol=1e-14)).fun
r.close("graphene, linear light: smallest gap", gmin, 0.0, atol=1e-8, source="Dirac point moves, no gap")
err = []
for ww in (6.0, 12.0):
    e = FQ.effective_model(g0, ww, 0.4, "left"); k = Kg + np.array([0.1, 0.05])
    err.append(np.max(np.abs(np.linalg.eigvalsh(e.H(k)) - FQ.quasienergies(g0, k, ww, 0.4, "left", M=8)["eps"])))
r.close("H_eff vs exact quasienergies: error(6) / error(12)", err[0] / err[1], 4.0, rtol=0.05,
        source="next order is 1/omega^2")
r.finish()
