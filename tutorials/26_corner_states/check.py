"""Tutorial 26: spin-polarized corner states of the 2D AFM Rice-Mele model, Vergara, Saez, Castro, Allende and Nunez,
Research Square preprint (2024), Figs. 4(g, h) and 6, on a 7 x 7-cell (14 x 14 sites) flake.  Checks:
  * V_d^x = 1.5: eight corner states, one per corner and spin, each fully spin polarized, all at different energies
    ("the four corners can be excited separately");
  * their energies are the on-site energies of the corner orbitals: in the topological phase the corner state lives on
    the sites of the corner's sublattice (every other site along x and y), which all have the same on-site energy,
    so it is an exact eigenstate of the semi-infinite corner (here up to the finite-size splitting e^{-L/xi});
  * V_d = 0: opposite corners carry the same energies, the states spread over two corners (Fig. 6(b, d));
  * trivial phase |u| < |w|: no corner states."""
import copy
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from checks import Report, results_folder, load, inputs  # noqa: E402

out = results_folder("tutorial_26")
cfg = inputs(out)
res = load(out, "finite.json")
cs = res["corner_states"]
eps = {o["site"]: o["eps"] for o in cfg["onsite"]}
# corner orbitals: (corner, spin) -> orbital index; corner sites of the flake are site 3 (bottom left), 4 (bottom
# right), 1 (top left), 2 (top right) of the corner cells; orbital = 2 (site - 1) + (0 up, 1 down)
corner_site = {"bottom left": 3, "bottom right": 4, "top left": 1, "top right": 2}

r = Report("Tutorial 26: spin-polarized corner states (Vergara et al. 2024, Fig. 6)")
r.equal("number of corner states", len(cs), 8, source="4 corners x 2 spins")
pairs = {(s["corner"], round(s["q"] * 2)) for s in cs}
r.equal("(corner, spin) pairs present", len(pairs & {(c, sg) for c in corner_site for sg in (-1, 1)}), 8,
        source="Fig. 6(e, g): one up, one down per corner")
r.close("spin polarization, min |<sz>|", min(abs(s["q"]) for s in cs), 0.5, atol=1e-6, source="pure spin")
Es = np.sort([s["E"] for s in cs])
r.true("all energies different", np.min(np.diff(Es)) > 0.5, f"min spacing {np.min(np.diff(Es)):.3f}",
       source="corners addressable separately")
dev = max(abs(s["E"] - eps[2 * (corner_site[s["corner"]] - 1) + (0 if s["q"] > 0 else 1)]) for s in cs)
r.close("max |E - on-site energy of the corner orbital|", dev, 0.0, atol=1e-3, source="exact corner state")

from qinetic.geometries import finite as FN                    # noqa: E402
from qinetic.inputs import config as C                         # noqa: E402
zx, zy = np.array([1, -1, 1, -1]), np.array([1, 1, -1, -1])


def flake(Vdx, u=4.0, w=2.0):
    c = copy.deepcopy(cfg)
    for o in c["onsite"]:
        i = o["site"]; site, s = i // 2, 1 - 2 * (i % 2)
        o["eps"] = (1.0 + 2.0 * s) * zx[site] * zy[site] + Vdx * zx[site]
    for b in c["hopping"][0]["bonds"]:
        b[4] = w
    for b in c["hopping"][1]["bonds"]:
        b[4] = u
    return FN.flake_spectrum(C.model_from_config(c), 7, 7, charge="sz", corner_radius=0.75)


f0 = flake(0.0)
pair = f0["corner"][np.argsort(f0["corner"].sum(1))[-8:]]
r.close("V_d = 0: weight split between two opposite corners", np.min(np.sort(pair, 1)[:, -2] / pair.max(1)), 1.0,
        atol=1e-3, source="Fig. 6(b, d): degenerate corners")
ft = flake(1.5, u=2.0, w=4.0)
r.equal("trivial phase (u = 2, w = 4): corner states", int(np.sum(ft["corner"].max(1) > 0.5)), 0,
        source="P = (0, 0)")
r.finish()
