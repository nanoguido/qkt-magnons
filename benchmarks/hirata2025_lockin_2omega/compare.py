"""Figure and checks of the virtual 2-omega experiment (reads results/data.npz written by run.py)."""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import common  # noqa: E402
import reference as REF  # noqa: E402


def checks_from(d):
    out = []
    ipi = int(np.argmin(np.abs(d["phis"] - np.pi)))
    ph = d["phase_perp"] / d["phase_perp"][ipi]
    dev = np.max(np.abs(ph - d["phase_ref"]))
    out.append(("phase law: max |S(phi)/S(pi) - (-sin^2(phi/2) e^{i phi})|", dev, "< 1e-3", dev < 1e-3))
    ex = REF.power_law_exponent(d["amp_par1"], d["amp_perp2w"])
    out.append(("exponent of Delta T_perp(2w) vs Delta T_par(w)", ex, "2 +- 1e-3", abs(ex - 2) < 1e-3))
    ratio = np.abs(d["len_perp2w"]) / np.abs(d["len_par1"]) ** 2
    el = REF.power_law_exponent(d["lengths"], ratio)
    out.append(("exponent of Delta T_perp(2w)/Delta T_par(w)^2 vs l (W/l^2 law)", el, "-2 +- 0.05", abs(el + 2) < 0.05))
    th = np.radians(d["angles"]); y = np.real(d["ang_perp2w"] / np.abs(d["ang_par1"]) ** 2)
    B = np.column_stack([np.cos(3 * th), np.sin(3 * th), np.cos(th), np.sin(th)])
    cf = np.linalg.lstsq(B, y, rcond=None)[0]
    t1 = np.hypot(cf[2], cf[3]) / np.hypot(cf[0], cf[1])
    # C3 makes K isotropic and K2 a pure trefoil; the k grid leaves a small anisotropy of K, which mixes the
    # 3 theta harmonic of K2 with the 2 theta harmonic of K into theta: the bound scales with it
    K = d["K_30"]; Ks = 0.5 * (K + K.T)
    aniso = np.hypot(Ks[0, 0] - Ks[1, 1], 2 * Ks[0, 1]) / np.trace(Ks)
    bound = max(1e-3, 5 * aniso)
    out.append(("bar orientation: theta part / 3 theta part of Delta T_perp(2w)", t1,
                f"< max(1e-3, 5 x grid anisotropy of K = {aniso:.1e}) (C3)", t1 < bound))
    hr = abs(d["hall_ratio"].real / d["hall_ratio_ref"] - 1)
    out.append(("linear Hall bar: Delta T_perp/Delta T_par vs (W/l) K_xy/K_yy", hr, "< 1e-3", hr < 1e-3))
    wt = float(d["omega"] * d["diffusion_time"])
    qs = np.max(np.abs(d["qs_dynamic"] / d["qs_static"] - 1))
    out.append(("quasi-static: omega L^2 c/K", wt, "< 0.1", wt < 0.1))
    out.append(("quasi-static: |signal with heat capacity / without - 1|", qs, "< 0.05", qs < 0.05))
    iT = int(np.argmin(np.abs(d["TK"] - 30.0)))
    v = float(np.real(d["T_perp2w_per_dT2"][iT]))
    out.append(("Delta T_perp(2w) for Delta T_par(w) = 1 K, l = 40 um, 30 K (K)", v, "reported (prediction)", True))
    return out


if __name__ == "__main__":
    d = common.load(__file__)
    ok = common.report(__file__, checks_from(d))
    fig, ax = plt.subplots(1, 4, figsize=(14, 3.2))
    ipi = int(np.argmin(np.abs(d["phis"] - np.pi)))
    ph = d["phase_perp"] / d["phase_perp"][ipi]
    ax[0].plot(d["phis"], ph.real, "o", color="tab:orange", label="here, in phase")
    ax[0].plot(d["phis"], d["phase_ref"].real, "-", color="0.3", label=r"$-\sin^2(\phi/2)\cos\phi$")
    ax[0].set_xlabel(r"heater phase $\phi$"); ax[0].legend(fontsize=7)
    ax[1].loglog(np.abs(d["amp_par1"]), np.abs(d["amp_perp2w"]), "o-", color="tab:orange")
    ax[1].set_xlabel(r"$\Delta T_\parallel(\omega)$ (K)"); ax[1].set_ylabel(r"$\Delta T_\perp(2\omega)$ (K)")
    ax[2].plot(d["angles"], np.real(d["ang_perp2w"] / np.abs(d["ang_par1"]) ** 2), "o-", color="tab:orange")
    ax[2].set_xlabel("bar angle (deg)")
    ax[3].plot(d["TK"], np.real(d["T_perp2w_per_dT2"]), "o-", color="tab:orange")
    ax[3].set_xlabel("T (K)"); ax[3].set_ylabel(r"$\Delta T_\perp(2\omega)$ per K$^2$")
    fig.tight_layout(); fig.savefig(os.path.join(common.results(__file__), "lockin_2omega.pdf"))
