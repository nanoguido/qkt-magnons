"""
Reproduces Fig. 5 of A. Kuwabara and J. Nasu, Phys. Rev. B 114, 105107 (2026), with qkt-magnons, and adds the
result of this package for the same model.

  (a) kappa_{y;xx}: their theory, Eqs. (89)-(91) ("Present work" in their figure), and the quantum kinetic theory of
      Varshney et al. (2023) (their green curve) = Luttinger's potential as a force, Varshney's source ordering,
      order n relaxing at n/tau, state only.  The semiclassical result of Li and Zhu (2024) vanishes by C3, as does
      the TBCP term.
  (b) their decomposition into kappa^TBCP, kappa^QM and kappa^disp.
  (c) this package: the transport kappa^(0) of the statistical drive and the current j^W of the local equilibrium.

Their figure is drawn with the y axis opposite to the lattice of their Eq. (86): every curve of theirs is
multiplied here by Y_SIGN = -1 (a common sign: their two curves keep their relative sign).  Points: values read
from their Fig. 5.  Run:  python kuwabara_nasu_fig5.py   ->  kuwabara_nasu_fig5.png / .pdf
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from qktmag import config as C, literature as LIT
from qktmag.engine import QKTGrid

HERE = os.path.dirname(os.path.abspath(__file__))
Y_SIGN = -1.0
COMP = (1, 0, 0)                                                     # kappa_{y;xx}
# values read from their Fig. 5(a)
READ_KN = {0.1: 0.0019, 0.3: -0.0017, 0.6: -0.00142, 0.9: -0.00128, 1.5: -0.00120, 3.0: -0.00117, 4.0: -0.00117}
READ_V = {0.6: 0.0035, 0.9: 0.00335, 1.5: 0.0025, 3.0: 0.0014, 4.0: 0.0011}


def curves(N=150, Ts=None):
    Ts = np.concatenate([np.linspace(0.04, 0.6, 15), np.linspace(0.7, 4.0, 12)]) if Ts is None else Ts
    g = QKTGrid(C.model_from_config(C.load(os.path.join(HERE, "kuwabara_nasu_fm.toml"))), N=N)
    out = {k: [] for k in ("KN", "TBCP", "QM", "disp", "V", "kappa0", "jW")}
    for T in Ts:
        kn = LIT.kuwabara_nasu(g, T)
        for k in ("TBCP", "QM", "disp"):
            out[k].append(Y_SIGN * kn[k][COMP])
        out["KN"].append(Y_SIGN * kn["total"][COMP])
        out["V"].append(Y_SIGN * LIT.varshney_intrinsic(g, T)[COMP])
        ours = LIT.ours_intrinsic(g, T)
        out["kappa0"].append(Y_SIGN * ours["kappa0"][COMP]); out["jW"].append(Y_SIGN * ours["jW"][COMP])
    return Ts, {k: np.array(v) for k, v in out.items()}


if __name__ == "__main__":
    cache = os.path.join(HERE, "kuwabara_nasu_fig5_data.npz")
    if os.path.exists(cache):
        z = np.load(cache); Ts = z["T"]; c = {k: z[k] for k in z.files if k != "T"}
    else:
        Ts, c = curves()
        np.savez(cache, T=Ts, **c)
    fig, ax = plt.subplots(1, 3, figsize=(12, 4.6), constrained_layout=True)
    ax[0].plot(Ts, c["KN"], color="#1f2f8f", label="Kuwabara-Nasu, Eqs. (89)-(91)")
    ax[0].plot(Ts, c["V"], "--", color="#2e6b4f", label="Varshney et al. (force, n/tau)")
    ax[0].axhline(0, color="#d6338a", ls="--", lw=1, label="Li-Zhu (0 by $C_3$)")
    ax[0].plot(list(READ_KN), list(READ_KN.values()), "o", color="#1f2f8f", mfc="none", label="read from their Fig. 5a")
    ax[0].plot(list(READ_V), list(READ_V.values()), "s", color="#2e6b4f", mfc="none")
    ax[0].plot(Ts, c["kappa0"], color="#eb6834", lw=2, label=r"this work: $\kappa^{(0)}$ (statistical drive)")
    ax[0].plot(Ts, c["jW"], ":", color="#eb6834", lw=1.5, label=r"this work: $j^{\rm W}$ (local equilibrium)")
    ax[1].plot(Ts, c["TBCP"], color="#1f2f8f", label=r"$\kappa^{\rm TBCP}$")
    ax[1].plot(Ts, c["QM"], color="#d6338a", label=r"$\kappa^{\rm QM}$")
    ax[1].plot(Ts, c["disp"], color="#2e6b4f", label=r"$\kappa^{\rm disp}$")
    ax[2].plot(Ts, c["kappa0"], color="#eb6834", label=r"this package: $\kappa^{(0)}$ (transport)")
    ax[2].plot(Ts, c["jW"], ":", color="#eb6834", label=r"$j^{\rm W}$ (local equilibrium)")
    ax[2].plot(Ts, c["KN"], color="#1f2f8f", lw=0.8, alpha=0.6, label="Kuwabara-Nasu")
    for a, t in zip(ax, ("(a) as in their Fig. 5a", "(b) as in their Fig. 5b", "(c) the same model, this package")):
        a.set_xlabel(r"$k_BT/J_1$"); a.set_ylabel(r"$\kappa_{y;xx}$ (per area)"); a.set_title(t, loc="left")
        a.axhline(0, color="0.6", lw=0.5)
        a.legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(HERE, f"kuwabara_nasu_fig5.{ext}"), dpi=200)
    for T in READ_KN:
        i = np.argmin(np.abs(Ts - T))
        print(f"T = {Ts[i]:.2f}: KN {c['KN'][i]:+.5f} (read {READ_KN[T]:+.5f})   Varshney {c['V'][i]:+.5f}"
              f"{'' if T not in READ_V else f' (read {READ_V[T]:+.5f})'}   ours kappa0 {c['kappa0'][i]:+.5f}")
