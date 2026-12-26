"""
Vaidya et al. (2020): the detector chain of experiments/photocurrent_detection.py (interface conductance with
back-flow, inverse spin Hall effect, open-circuit voltage) against their Eq. (4) and measured numbers, and the
comparison of the measured spin-pumping current with the light-driven magnon photocurrents of the other cases.
Cheap (well under a second): run.py and compare.py run locally.

Usage:  python run.py   (writes results/data.npz, meta.json)
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
import common  # noqa: E402
import reference as REF  # noqa: E402
from qinetic.experiments import photocurrent_detection as PD  # noqa: E402


def detector(L=1.0, g_r=None):
    p = REF.P["platinum"]
    return PD.PtDetector(theta_SH=p["theta_SH"], lambda_N=p["lambda_N"], sigma_N=p["sigma_N"], d_N=p["d_N"],
                         g_r=REF.P["measurement"]["g_r_extracted"] if g_r is None else g_r, length=L)


def compute():
    m = REF.P["measurement"]
    L = REF.implied_lead_distance()
    Pf = REF.precession_factor()
    g_scan = np.logspace(16, 21, 41)
    V_pkg = np.array([detector(L, g).pumping_voltage(Pf) for g in g_scan])
    V_ref = np.array([REF.eq4(L, g) for g in g_scan])
    pt = detector(L)
    j_s0 = m["V_ISHE"] / pt.voltage(1.0)                          # spin current density entering Pt (J/m^2)
    # light-driven magnon photocurrents for comparison (charge-equivalent, A/m^2):
    #   Fujiwara et al. Sec. V estimate: sigma_inj = 3e-22 C^2/J at E = 1e6 V/m
    fuji = 2 * PD.E_CHARGE / PD.HBAR * 3e-22 * 1e6 ** 2
    #   the same microwave (B = 200 mG, E = c B) through the Aharonov-Casher phase of a kagome FM at its transition
    #   (wang2024 case, sigma = 7.1e-34 C^2/J per complex amplitude squared): E amplitude c B
    ac = 2 * PD.E_CHARGE / PD.HBAR * 7.1e-34 * (PD.C_LIGHT * REF.P["light"]["B_perp_T"]) ** 2
    return dict(L_implied=L, precession_factor=Pf, g_scan=g_scan, V_pkg=V_pkg, V_ref=V_ref,
                g_r_back=REF.g_r_from_voltage(m["V_ISHE"], L), j_s0=j_s0, j_s0_charge=2 * PD.E_CHARGE / PD.HBAR * j_s0,
                G_s=pt.G_s, G_eff=pt.G_eff, r_N=pt.r_N, HA_HE_fields=REF.P["antiferromagnet"]["H_A_T"] / REF.P["antiferromagnet"]["H_E_T"],
                per_cell_ab=REF.per_cell_area(m["g_r_extracted"], "ab"), per_cell_ac=REF.per_cell_area(m["g_r_extracted"], "ac"),
                fujiwara_charge=fuji, ac_same_microwave_charge=ac)


def main():
    out = compute()
    common.save(__file__, {k: np.asarray(v) for k, v in out.items()}, dict(parameters=REF.P))
    for k, v in out.items():
        if np.ndim(v) == 0:
            print(f"{k}: {float(v):.4g}")


if __name__ == "__main__":
    main()
