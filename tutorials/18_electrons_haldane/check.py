"""Tutorial 18: the Haldane model.  Hall conductivity sigma_xy = (e^2/h) x (Chern number) (Thouless, Kohmoto,
Nightingale and den Nijs, PRL 49, 405 (1982)) and the Wiedemann-Franz law kappa_xy = (pi^2/3)(k_B/e)^2 T sigma_xy.
The Chern number is computed here from a 2x2 Bloch Hamiltonian written in this file, independently of Qinetic."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from checks import Report, results_folder, load  # noqa: E402

out = results_folder("tutorial_18")
rows = load(out, "bulk.json")
A = 3 * np.sqrt(3) / 2                                   # cell area (nearest-neighbour distance 1)

# --- independent Chern number of the filled (lower) band: Kubo formula of the Berry curvature, Omega = curl A with
#     A = i<u|grad u> (Xiao, Chang and Niu, RMP 82, 1959 (2010), Eq. 1.13), on a 2x2 Bloch Hamiltonian written here
M, t1, t2 = 0.2, 1.0, 0.1
a1, a2 = np.array([np.sqrt(3), 0.0]), np.array([np.sqrt(3) / 2, 1.5])
deltas = [np.array([0.0, -1.0]), np.array([0.0, -1.0]) - a1 + a2, np.array([0.0, -1.0]) + a2]   # A -> B bonds
nnn = [a1, -a1 + a2, -a2]                                  # A -> A bonds carrying +i t2 (B: -i t2)


def H(k):
    off = sum(-t1 * np.exp(1j * k @ d) for d in deltas)
    dz = M - sum(2 * t2 * np.sin(k @ b) for b in nnn)
    return np.array([[dz, off], [np.conj(off), -dz]])


b1 = 2 * np.pi * np.array([1 / np.sqrt(3), -1 / 3]); b2 = 2 * np.pi * np.array([0.0, 2 / 3])
n, h, Om = 100, 1e-5, 0.0
for i in range(n):
    for j in range(n):
        k = (i + 0.37) / n * b1 + (j + 0.37) / n * b2
        E, U = np.linalg.eigh(H(k))
        Hx = (H(k + [h, 0]) - H(k - [h, 0])) / (2 * h); Hy = (H(k + [0, h]) - H(k - [0, h])) / (2 * h)
        Om += -2 * np.imag((U[:, 0].conj() @ Hx @ U[:, 1]) * (U[:, 1].conj() @ Hy @ U[:, 0])) / (E[0] - E[1]) ** 2
C_lower = Om * abs(b1[0] * b2[1] - b1[1] * b2[0]) / n ** 2 / (2 * np.pi)

r = Report("Tutorial 18: Haldane model (electrons)")
r.close("Chern number of the filled band (Kubo, here)", C_lower, round(C_lower), atol=1e-3, source="integer")
for row in rows:
    T = row["T"]
    sxy = row["linear_charge_electric"]["hall"] / A * 2 * np.pi      # units of e^2/h
    r.close(f"sigma_xy / (e^2/h), T = {T:g}", sxy, -round(C_lower), atol=1e-3,
            source="-C: TKNN, semiclassical sign (README)")
    L = row["linear_heat_gradient"]["hall"] / (T * row["linear_charge_electric"]["hall"])
    r.close(f"Lorenz ratio kappa_xy / (T sigma_xy), T = {T:g}", L, np.pi ** 2 / 3, rtol=1e-4, source="Wiedemann-Franz")
r.finish()
