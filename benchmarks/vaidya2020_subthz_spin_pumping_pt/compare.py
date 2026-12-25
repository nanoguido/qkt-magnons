"""Checks for the Vaidya et al. detector benchmark (reads results/data.npz written by run.py)."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
import common  # noqa: E402
import reference as REF  # noqa: E402

d = common.load(__file__)
checks = []
dev = np.max(np.abs(d["V_pkg"] / d["V_ref"] - 1))
checks.append(("PtDetector.pumping_voltage / Eq. (4), g_r = 1e16 ... 1e21 m^-2", dev, "< 1e-12", dev < 1e-12))
gb = float(d["g_r_back"]) / REF.P["measurement"]["g_r_extracted"] - 1
checks.append(("Eq. (4) inverted at V = 25 nV gives back g_r = 2.86e18", abs(gb), "< 1e-10", abs(gb) < 1e-10))
L = float(d["L_implied"])
checks.append(("lead distance implied by V = 25 nV and g_r = 2.86e18 (not printed in the main text), m", L,
               "1e-5 ... 1e-2 (a sample-size length)", 1e-5 < L < 1e-2))
r = float(d["HA_HE_fields"])
checks.append(("H_A/H_E from their LL fields (0.82/47.05) vs the quoted 1.8 %", r, "0.017 - 0.019", 0.017 < r < 0.019))
pc = float(d["per_cell_ab"])
checks.append(("g_r per (001) cell area a^2 in e^2/h (quoted ~0.66)", pc, "0.6 - 0.72", 0.6 < pc < 0.72))
bf = float(d["G_s"] * d["r_N"])
checks.append(("back-flow parameter G_s r_N (Eq. 4 denominator ratio)", bf, "recorded", True))
ratio = float(d["fujiwara_charge"] / d["j_s0_charge"])
checks.append(("Fujiwara et al. estimate (E = 1e4 V/cm) / measured pumped spin current", ratio, "recorded", True))
ratio2 = float(d["ac_same_microwave_charge"] / d["j_s0_charge"])
checks.append(("AC-phase photocurrent with the same microwave field / measured pumped current", ratio2, "< 1e-10",
               ratio2 < 1e-10))
common.report(__file__, checks)
