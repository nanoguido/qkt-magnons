"""Tutorial 09: field-driven spin flop of the MnPS3 honeycomb antiferromagnet against Neumann, Mook, Henk and
Mertig (2021), Eqs. (5)-(6) and Table I (critical fields), and the canting at the field of the input."""
import copy
import os
import sys
import warnings

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from checks import Report, reference, results_folder, inputs  # noqa: E402
from qinetic import config as C  # noqa: E402

warnings.simplefilter("ignore")
out = results_folder("tutorial_09")
nm = reference("neumann2022_honeycomb_afm_field")
cfg = inputs(out)
A = -cfg["anisotropy"]["K"][0]                     # the paper's sublattice anisotropy
S, J, Jz = cfg["model"]["S"], nm.J, nm.JZ


def order(B):
    """Relaxed classical order at the paper's field B (the input file with another Bz)."""
    c = copy.deepcopy(cfg)
    c["field"] = {"Bz": -B}
    return np.asarray(C.model_from_config(c)["directions"], float)


def phase(B):
    n = order(B)
    if np.hypot(n[:, 0], n[:, 1]).max() > 1e-4:
        return "spin flop"
    return "polarized" if np.all(n[:, 2] < 0) else "AFM"


def bracket(Bc, rel):
    """Phases just below and just above a critical field: the transition lies within Bc (1 +- rel)."""
    return phase(Bc * (1 - rel)), phase(Bc * (1 + rel))


def canting(B):
    """Spin-flop state of the paper's classical energy per cell (Eqs. 1-4; the Ja terms cancel over the three bonds):
    E = 3 S^2 (-J sin a sin b + Jz cos a cos b) - A S^2 cos^2 a + B S (cos a + cos b), polar angles a (A), b (B)."""
    E = lambda x: (3 * S ** 2 * (-J * np.sin(x[0]) * np.sin(x[1]) + Jz * np.cos(x[0]) * np.cos(x[1]))
                   - A * S ** 2 * np.cos(x[0]) ** 2 + B * S * (np.cos(x[0]) + np.cos(x[1])))
    x = minimize(E, [2.0, 2.0], method="Nelder-Mead", options=dict(xatol=1e-12, fatol=1e-14, maxiter=4000)).x
    return np.cos(x)


r = Report(f"Tutorial 09: spin flop of MnPS3 in a field, Neumann et al. (2021), A = {A:g} meV")
B = -cfg["field"]["Bz"]
n = order(B)
nz = canting(B)
r.close(f"S^z_A / S at B = {B:g} meV", n[0, 2], nz[0], atol=1e-5, source="classical energy, Eqs. (1)-(4)")
r.close(f"S^z_B / S at B = {B:g} meV", n[1, 2], nz[1], atol=1e-5, source="classical energy, Eqs. (1)-(4)")
r.close("in-plane parts antiparallel", np.dot(n[0, :2], n[1, :2]) / np.linalg.norm(n[0, :2]) / np.linalg.norm(n[1, :2]),
        -1.0, atol=1e-6, source="spin flop")
# critical fields: the order on both sides of Eq. (5) (+-1 %) and Eq. (6) (+-0.2 %)
for name, Bc, rel, want, src in (("B1", nm.B1(A), 0.01, ("AFM", "spin flop"), "Eq. (5)"),
                                 ("B2", nm.B2(A), 0.002, ("spin flop", "polarized"), "Eq. (6)")):
    tab = f", Table I: {nm.TABLE[A][name + 'm']}" if A in nm.TABLE else ""
    r.equal(f"phases at {name} (1 -+ {rel:g}) = {Bc * (1 - rel):.4g}, {Bc * (1 + rel):.4g} meV", bracket(Bc, rel),
            want, source=f"{src}: {name} = {Bc:.4f}{tab}")
if A in nm.TABLE:
    r.close("B1, Eq. (5) vs Table I", nm.B1(A), nm.TABLE[A]["B1m"], atol=6e-4, source="the paper's own consistency")
    r.close("B2, Eq. (6) vs Table I", nm.B2(A), nm.TABLE[A]["B2m"], atol=6e-4, source="the paper's own consistency")
r.finish()
