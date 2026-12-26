"""
Go, Kim and Lee (2019): Chern number of the magnon-polaron bands over the (H_eff, J) plane of their Fig. 1(b), and
the bands of the |C| = 1 and |C| = 2 phases (their Figs. 2, 3), with the package (models/magnetoelastic.py).
The Chern number is the lattice (Fukui-Hatsugai-Suzuki) number of the lower particle band.
"""
import copy
import os
import sys
import warnings

import numpy as np

warnings.simplefilter("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
import common  # noqa: E402
from qinetic import config as C, QKTGrid  # noqa: E402

QUICK = bool(os.environ.get("BENCH_QUICK"))
BASE = C.load(os.path.join(HERE, "model.toml"))
KAPPA = 0.6                       # coupling (package units); the phase diagram does not depend on it while gaps stay open
HS = np.linspace(0.5, 10.5, 11 if QUICK else int(os.environ.get("NH", 41)))
JS = np.linspace(0.5, 6.5, 7 if QUICK else int(os.environ.get("NJ", 25)))
N = 60 if QUICK else int(os.environ.get("NK", 120))


def cfg(J, H, kappa=KAPPA):
    c = copy.deepcopy(BASE)
    c["interaction"][0]["J"] = -float(J)                  # ferromagnet: J_package = -J
    c["field"]["Bz"] = float(H)
    for t in c["magnetoelastic"]:
        t["bonds"] = [b[:4] + [x * kappa for x in b[4:]] for b in t["bonds"]]
    return c


def chern_fhs(g, band):
    eta = np.diag(g.eta)
    u = g.T[..., :, band]
    u1 = np.roll(u, -1, axis=0); u1[-1] = u[0] * np.exp(1j * (g.rhat @ g.b1))
    u2 = np.roll(u, -1, axis=1); u2[:, -1] = u[:, 0] * np.exp(1j * (g.rhat @ g.b2))
    link = lambda a, b: np.einsum("...i,i,...i->...", np.conj(a), eta, b)
    U1, U2 = link(u, u1), link(u, u2)
    F = np.angle(U1 * np.roll(U2, -1, axis=0) * np.conj(np.roll(U1, -1, axis=1)) * np.conj(U2))
    return float(np.sum(F) / (2 * np.pi))


def main():
    Cmap = np.zeros((len(JS), len(HS))); gap = np.zeros_like(Cmap)
    for i, J in enumerate(JS):
        for j, H in enumerate(HS):
            g = QKTGrid(C.model_from_config(cfg(J, H)), N=N, shift=0.5)
            Cmap[i, j] = chern_fhs(g, 1); gap[i, j] = float(np.min(g.L[..., 0] - g.L[..., 1]))
        print(f"J={J:.2f}: C = {np.round(Cmap[i]).astype(int).tolist()}", flush=True)
    common.save(__file__, dict(H=HS, J=JS, C=Cmap, gap=gap), dict(model=BASE, kappa=KAPPA, N=N))


if __name__ == "__main__":
    main()
