"""Tutorial 24: the 2D antiferromagnetic Rice-Mele model of Vergara, Saez, Castro, Allende and Nunez, Research Square
preprint (2024), doi:10.21203/rs.3.rs-3971057/v1.  Polarization of the lowest band of each spin, P_up and P_down:
  * V_d = 0: quantized, P = (1/2, 1/2) for |u| > |w| and (0, 0) for |u| < |w| (Fig. 5c); hence P_e = P_up + P_down
    = 0 and P_s = P_up - P_down = 0 mod 1 (Sec. C);
  * V_d^y != 0: P_e and P_s nonzero (Fig. 3), odd in V_d.
Independent reference: each spin is a 4x4 Bloch Hamiltonian written here (Eq. (2), the 2D SSH lattice with the
staggered potentials), its lowest band's Berry phase in the periodic gauge plus the intracell positions weighted by the
orbital occupations (Vanderbilt, Berry Phases in Electronic Structure Theory, Sec. 4.2)."""
import copy
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from checks import Report, results_folder, load, inputs  # noqa: E402

out = results_folder("tutorial_24")
cfg = inputs(out)
pp = load(out, "topology.json")["polarization_per_sector"]
u, w, D, Vs, Vdy = 4.0, 2.0, 2.0, 1.0, 2.5
X = np.array([-0.25, 0.25, -0.25, 0.25]); Y = np.array([0.25, 0.25, -0.25, -0.25])   # sites 1..4
zx, zy = np.array([1, -1, 1, -1]), np.array([1, 1, -1, -1])


def H(kx, ky, s, u, w, Vd):
    """One spin (s = +-1) on a k grid: sites 1 (top left), 2 (top right), 3 (bottom left), 4 (bottom right)."""
    h = np.zeros(kx.shape + (4, 4), complex)
    for a, b in ((0, 1), (2, 3)):                              # 1 <-> 2 and 3 <-> 4 within a row
        h[..., a, b] = w + u * np.exp(-1j * kx)
    for a, b in ((0, 2), (1, 3)):                              # top <-> bottom row
        h[..., a, b] = w + u * np.exp(1j * ky)
    h = h + np.conj(np.swapaxes(h, -1, -2))
    return h + np.diag((Vs + s * D) * zx * zy + Vd * zy)


def P_lowest(s, u=u, w=w, Vd=Vdy, n=240):
    """The discrete Berry phase converges as (dk)^2 more slowly than the Wilson loop of qkt: 240 k-points here."""
    ks = 2 * np.pi * (np.arange(n) + 0.37) / n
    KX, KY = np.meshgrid(ks, ks, indexing="ij")
    U = np.linalg.eigh(H(KX, KY, s, u, w, Vd))[1][..., 0]
    occ = np.mean(np.abs(U) ** 2, axis=(0, 1))
    out = []
    for d, r in ((0, X), (1, Y)):
        V = U if d == 0 else np.swapaxes(U, 0, 1)
        ov = np.einsum("jpi,jpi->jp", np.conj(V), np.roll(V, -1, axis=0))
        gam = -np.angle(np.prod(ov, axis=0))
        P = np.mod(np.mean(np.unwrap(gam)) / (2 * np.pi) + occ @ r, 1.0)
        out.append(P if P <= 0.5 else P - 1.0)
    return np.array(out)


def wrap(x):
    x = np.mod(np.asarray(x, float), 1.0)
    return np.where(x > 0.5, x - 1.0, x)


from qinetic.cli.main import topology                          # noqa: E402
from qinetic.inputs import config as C                         # noqa: E402


def qkt(uu, ww, Vd):
    """P_up, P_down (x, y) from qkt with hoppings u, w and V_d^y = Vd."""
    c = copy.deepcopy(cfg)
    for b in c["hopping"][0]["bonds"]:
        b[4] = ww
    for b in c["hopping"][1]["bonds"]:
        b[4] = uu
    for o in c["onsite"]:
        i = o["site"]; site, s = i // 2, 1 - 2 * (i % 2)
        o["eps"] = (Vs + s * D) * zx[site] * zy[site] + Vd * zy[site]
    p = topology(C.model_from_config(c), N=40, sector_cfg=c["polarization"])["polarization_per_sector"]["sectors"]
    return np.array(p["0.5"]), np.array(p["-0.5"])


r = Report("Tutorial 24: 2D AFM Rice-Mele multiferroic (Vergara et al. 2024)")
up, dn = np.array(pp["sectors"]["0.5"]), np.array(pp["sectors"]["-0.5"])
TOL = 5e-5                                                    # Wilson loop on 60 k-points: error ~ (dk)^2
r.close("P_up   (x), V_d^y = 2.5", up[0], P_lowest(+1)[0], atol=TOL, source="4x4 Bloch H, here")
r.close("P_up   (y)", up[1], P_lowest(+1)[1], atol=TOL, source="4x4 Bloch H, here")
r.close("P_down (x)", dn[0], P_lowest(-1)[0], atol=TOL, source="4x4 Bloch H, here")
r.close("P_down (y)", dn[1], P_lowest(-1)[1], atol=TOL, source="4x4 Bloch H, here")
for uu, ww, P in ((4.0, 2.0, 0.5), (3.0, 2.0, 0.5), (2.0, 3.0, 0.0)):
    a, b = qkt(uu, ww, 0.0)
    r.close(f"V_d = 0, u = {uu:g}, w = {ww:g}: max |P_up,down| - {P:g}", np.abs(np.abs(np.r_[a, b]) - P).max(), 0.0,
            atol=1e-6, source="Fig. 5(c): quantized")
a, b = qkt(u, w, 0.0)
r.close("V_d = 0: P_e = P_up + P_down (mod 1)", np.abs(wrap(a + b)).max(), 0.0, atol=1e-6, source="Sec. C")
r.close("V_d = 0: P_s = P_up - P_down (mod 1)", np.abs(wrap(a - b)).max(), 0.0, atol=1e-6, source="Sec. C")
Pe, Ps = wrap(up + dn), wrap(up - dn)
r.true("V_d^y = 2.5: charge dipole P_e", np.abs(Pe).max() > 1e-2, f"P_e = ({Pe[0]:+.4f}, {Pe[1]:+.4f})",
       source="Fig. 3: nonzero")
r.true("V_d^y = 2.5: spin dipole P_s", np.abs(Ps).max() > 1e-2, f"P_s = ({Ps[0]:+.4f}, {Ps[1]:+.4f})",
       source="Fig. 3: nonzero")
a, b = qkt(u, w, -Vdy)
a2, b2 = qkt(u, w, Vdy)
r.close("P_e odd in V_d", np.abs(wrap(a + b) + wrap(a2 + b2)).max(), 0.0, atol=1e-6, source="V_d -> -V_d")
r.finish()
