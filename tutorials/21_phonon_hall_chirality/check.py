"""Tutorial 21: phonon Hall effect and phonon angular momentum.
* Chern numbers: computed here from an independent first-order form of the equations of motion,
      q'' + 2 A q' + D(k) q = 0,  A = h J per site  ->  i d/dt (D^1/2 q, q') = H(k) (D^1/2 q, q'),
      H = [[0, i D^1/2], [-i D^1/2, -2 i A]]  (Hermitian, eigenvalues +-w),
  with the Fukui-Hatsugai-Suzuki method, and compared with topology.json of `qkt bands` (bosonic bands are listed
  there in the engine order, decreasing frequency).
* kappa_xy: the full kinetic response (bulk.json) against the closed band formula of Matsumoto and Murakami,
  PRL 106, 197202 (2011) / Qin, Zhou and Shi, PRB 86, 104305 (2012), kappa_xy = -T sum c2(n_B) Omega.
* Phonon angular momentum: l_n(-k) = -l_n(k) without the Raman term; with it the equilibrium J is odd in h."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from checks import Report, results_folder, load, inputs  # noqa: E402

out = results_folder("tutorial_21")
cfg = inputs(out)
top, rows = load(out, "topology.json"), load(out, "bulk.json")
h, (mA, mB) = cfg["phonons"]["raman"], cfg["phonons"]["masses"]
kL, kT = cfg["force"][0]["longitudinal"], cfg["force"][0]["transverse"]

# --- independent model: honeycomb, A at (0, 0), B at (0, -1), nearest-neighbour springs -------------------------
a1, a2 = np.array([np.sqrt(3), 0.0]), np.array([np.sqrt(3) / 2, 1.5])
dAB = [np.array([0.0, -1.0]), np.array([0.0, -1.0]) + a2, np.array([0.0, -1.0]) + a2 - a1]   # B - A


def spring(d):
    e = d / np.linalg.norm(d); ep = np.array([-e[1], e[0]])
    return kL * np.outer(e, e) + kT * np.outer(ep, ep)


m = np.array([mA, mA, mB, mB])


def H(k, hh):
    Phi = np.zeros((4, 4), complex)
    for d in dAB:
        S = spring(d)
        Phi[:2, :2] += S; Phi[2:, 2:] += S
        Phi[:2, 2:] -= S * np.exp(1j * k @ d); Phi[2:, :2] -= S * np.exp(-1j * k @ d)
    D = Phi / np.sqrt(np.outer(m, m))
    w2, U = np.linalg.eigh(D)
    Dh = (U * np.sqrt(w2)) @ U.conj().T
    A = np.kron(np.eye(2), hh * np.array([[0.0, 1.0], [-1.0, 0.0]]))
    return np.block([[np.zeros((4, 4)), 1j * Dh], [-1j * Dh, -2j * A]])


def chern(hh, n=48, s=0.37):
    b1 = 2 * np.pi * np.array([1 / np.sqrt(3), -1 / 3]); b2 = 2 * np.pi * np.array([0.0, 2 / 3])
    U = np.empty((n, n, 8, 4), complex)
    for i in range(n):
        for j in range(n):
            E, V = np.linalg.eigh(H((i + s) / n * b1 + (j + s) / n * b2, hh))
            U[i, j] = V[:, 4:]                                   # w > 0, increasing
    F = np.zeros(4)
    for i in range(n):
        for j in range(n):
            u1, u2, u3, u4 = U[i, j], U[(i + 1) % n, j], U[(i + 1) % n, (j + 1) % n], U[i, (j + 1) % n]
            lk = lambda x, y: np.einsum("in,in->n", x.conj(), y)
            F += np.angle(lk(u1, u2) * lk(u2, u3) * lk(u3, u4) * lk(u4, u1))
    return -F / (2 * np.pi)                                      # Kubo sign (Berry curvature = curl i<u|grad u>)


r = Report("Tutorial 21: phonon Hall effect and phonon angular momentum")
C = chern(h)
r.close("Chern numbers are integers (here)", np.abs(C - np.round(C)).max(), 0.0, atol=1e-6, source="FHS")
r.equal("Chern numbers (increasing w)", top["chern"][::-1], [int(c) for c in np.round(C)],
        source="independent equations of motion")
r.equal("no Chern numbers without the Raman term", [int(c) for c in np.round(chern(0.0))], [0, 0, 0, 0],
        source="time reversal")

from qinetic import QKTGrid, analysis as AN                     # noqa: E402
from qinetic.engines import kinetic as KI                       # noqa: E402
from qinetic.inputs import config as CF                         # noqa: E402
g = QKTGrid(CF.model_from_config(cfg), N=cfg["bulk"]["N"], shift=0.37)
for row in rows:
    T = row["T"]
    r.close(f"kappa_xy, T = {T:g}", row["linear_heat_gradient"]["hall"], KI.linear_MM(g, T)[0] * g.cell_area,
            rtol=1e-4, source="Matsumoto-Murakami band formula")

J = {hh: AN.phonon_angular_momentum(QKTGrid(CF.model_from_config({**cfg, "phonons": {**cfg["phonons"], "raman": hh}}),
                                            N=48, shift=0.37), T=0.5) for hh in (h, -h, 0.0)}
r.close("J(h) + J(-h), T = 0.5", J[h]["J"] + J[-h]["J"], 0.0, atol=1e-10, source="odd in h")
r.close("J without the Raman term", J[0.0]["J"], 0.0, atol=1e-10, source="time reversal")
r.true("J with the Raman term", abs(J[h]["J"]) > 1e-3, f"J = {J[h]['J']:+.4f} hbar per cell", source="nonzero")
r.finish()
