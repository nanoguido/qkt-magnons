"""
Tutorial 17: Qinetic from Python.  Load an input file, change a parameter in a loop, and compute bands, Chern
numbers and the thermal Hall conductivity directly; then compare with Owerre (2016), Eq. (12).

    python tutorials/17_python_api/api.py
"""
import os

import numpy as np

from qinetic import QKTGrid, responses
from qinetic import analysis
from qinetic.inputs import config

HERE = os.path.dirname(os.path.abspath(__file__))


def model_with(D):
    cfg = config.load(os.path.join(HERE, "input.toml"))      # a checked dict: edit it like any dict
    cfg["interaction"][2]["D"] = D                           # the third [[interaction]] table: the DMI
    return config.model_from_config(cfg)


def sweep(Ds=(0.05, 0.1, 0.2), T=1.0, N=60):
    """kappa_xy per unit area and the Chern numbers for several DMI strengths."""
    out = []
    for D in Ds:
        m = model_with(D)
        g = QKTGrid(m, N=N)                                  # k grid, diagonalization, velocities
        kxy = responses.linear(g, T, "heat", "gradient")["hall"] / g.cell_area
        out.append(dict(D=D, kappa_xy=kxy, chern=np.round(analysis.chern_numbers(g)).astype(int).tolist()))
    return out


if __name__ == "__main__":
    for r in sweep():
        print(f"D = {r['D']:.2f}   kappa_xy = {r['kappa_xy']:.6f}   Chern = {r['chern']}")
