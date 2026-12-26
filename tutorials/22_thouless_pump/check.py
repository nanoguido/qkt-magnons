"""Tutorial 22: Thouless pump of the Rice-Mele chain.  The pumped charge per cycle is the Chern number of the filled
band on the (k, phi) torus (Thouless, PRB 27, 6083 (1983)): computed here, independently of Qinetic, from the 2x2
Bloch Hamiltonian H(k, phi) with the Fukui-Hatsugai-Suzuki method."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from checks import Report, results_folder, load, save_figure, style  # noqa: E402

out = results_folder("tutorial_22")
pump = load(out, "pump.json")
P = np.loadtxt(os.path.join(out, "pump.csv"), delimiter=",")


def H(k, phi):
    v, w, D = 1 + 0.5 * np.cos(phi), 1 - 0.5 * np.cos(phi), 0.5 * np.sin(phi)
    off = -v - w * np.exp(-1j * k)                     # <A|H|B>, lattice gauge
    return np.array([[D, off], [np.conj(off), -D]])


n = 60
u = np.array([[np.linalg.eigh(H(2 * np.pi * i / n, 2 * np.pi * j / n))[1][:, 0] for j in range(n)] for i in range(n)])
lk = lambda a, b: np.vdot(a, b)
F = sum(np.angle(lk(u[i, j], u[(i + 1) % n, j]) * lk(u[(i + 1) % n, j], u[(i + 1) % n, (j + 1) % n])
                 * lk(u[(i + 1) % n, (j + 1) % n], u[i, (j + 1) % n]) * lk(u[i, (j + 1) % n], u[i, j]))
        for i in range(n) for j in range(n))
C_kphi = -F / (2 * np.pi)                              # Berry curvature Omega_{k phi} = curl i<u|grad u>

r = Report("Tutorial 22: Thouless pump (Rice-Mele chain)")
r.close("Chern number on the (k, phi) torus (here)", C_kphi, round(C_kphi), atol=1e-8, source="integer")
r.close("pumped charge per cycle", pump["Q"], -round(C_kphi), atol=1e-6,
        source="Q = C_(phi k) = -C_(k phi) (Thouless)")
r.close("Wannier centre at phi = 0", P[0, 1] % 1, 0.25, atol=1e-6, source="middle of the A-B bond (v > w)")
r.true("the gap stays open", pump["min_gap"] > 0.1, f"min |E - mu| = {pump['min_gap']:.3f}", source="adiabatic")

# reference figure: polarization (Wannier centre) over one cycle, from pump.csv (phi, P, gap)
plt, COLOR, INK, MUTED = style()
fig, ax = plt.subplots(figsize=(3.6, 2.7))
ax.plot(P[:, 0], P[:, 1], color=COLOR["spin"], label="Qinetic (pump.csv)")
ax.plot(P[:, 0], 0.25 + pump["Q"] * (P[:, 0] - P[0, 0]) / (P[-1, 0] - P[0, 0]), color=MUTED, ls="--", lw=1,
        label=f"straight line, Q = {pump['Q']:+.3f} per cycle")
ax.set_xlabel(r"pump phase $\varphi$"); ax.set_ylabel(r"polarization $P$ (charge $\times$ cells)")
ax.legend(fontsize=7)
save_figure(fig, "tutorial_22_pumped_polarization", out)
r.finish()
