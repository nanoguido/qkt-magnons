"""Tutorial 19: the tau^1 second-order current of a time-reversal symmetric metal against the Berry-curvature-dipole
formula of Sodemann and Fu, PRL 115, 216806 (2015), for a static field and a charge q:
    j_x = -q^3 tau (D.E) E_y,   j_y = +q^3 tau (D.E) E_x,   D_b = int d^2k/(2 pi)^2 sum_n f_n d_b Omega_n
(Omega = curl A, A = i<u|grad u>; their Eq. 3, static limit).  D is computed here from a 2x2 Bloch Hamiltonian
written in this file (Kubo formula of Omega, derivative by parts: D_b = int (-df/de) v_b Omega)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from checks import Report, results_folder, load, inputs  # noqa: E402

out = results_folder("tutorial_19")
row = load(out, "bulk.json")[0]
T, mu = row["T"], inputs(out)["model"]["mu"]
A = 3 * np.sqrt(3) / 2

M, ts = 0.3, (1.0, 1.0, 1.4)
a1, a2 = np.array([np.sqrt(3), 0.0]), np.array([np.sqrt(3) / 2, 1.5])
deltas = [np.array([0.0, -1.0]), np.array([0.0, -1.0]) - a1 + a2, np.array([0.0, -1.0]) + a2]


def H(k):
    off = sum(-t * np.exp(1j * k @ d) for t, d in zip(ts, deltas))
    return np.array([[M - mu, off], [np.conj(off), -M - mu]])


b1 = 2 * np.pi * np.array([1 / np.sqrt(3), -1 / 3]); b2 = 2 * np.pi * np.array([0.0, 2 / 3])
n, h = 240, 1e-6
D = np.zeros(2)
for i in range(n):
    for j in range(n):
        k = (i + 0.0) / n * b1 + (j + 0.0) / n * b2
        E, U = np.linalg.eigh(H(k))
        dH = [(H(k + h * e) - H(k - h * e)) / (2 * h) for e in np.eye(2)]
        for a in (0, 1):
            b = 1 - a
            Om = -2 * np.imag((U[:, a].conj() @ dH[0] @ U[:, b]) * (U[:, b].conj() @ dH[1] @ U[:, a])) / (E[a] - E[b]) ** 2
            f = 1 / (np.exp(E[a] / T) + 1)
            for c in (0, 1):
                D[c] += f * (1 - f) / T * np.real(U[:, a].conj() @ dH[c] @ U[:, a]) * Om
D *= abs(b1[0] * b2[1] - b1[1] * b2[0]) / n ** 2 / (2 * np.pi) ** 2

chi = row["second_charge_electric"]["n=1"]                 # per cell, j_c = tau chi_{c;ab} E_a E_b
ref = {"x;xx": 0.0, "x;xy": -D[0] / 2, "x;yy": -D[1], "y;xx": D[0], "y;xy": D[1] / 2, "y;yy": 0.0}
r = Report("Tutorial 19: nonlinear Hall effect (Berry curvature dipole)")
r.true("linear Hall effect vanishes (time reversal)", abs(row["linear_charge_electric"]["hall"]) < 1e-10,
       f"{row['linear_charge_electric']['hall']:.1e}")
for key, v in ref.items():
    r.close(f"tau^1 coefficient {key} (per area)", chi[key] / A, v, rtol=1e-3, atol=1e-6, source="Sodemann-Fu")
r.true("tau^2 (Drude) and tau^0 terms vanish (time reversal)",
       max(abs(x) for n_ in ("n=2", "n=0") for x in row["second_charge_electric"][n_].values()) < 1e-10)
r.finish()
