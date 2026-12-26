"""Characteristic curve of each virtual experiment, for the composite figures (schematic + curve).

    python docs/blender/curvas.py <name>       name in: lockin edge nonlocal lsse nv neutron photo
Writes docs/blender/curvas/<name>.json.  Models and inputs as in examples/experiments (MnPS3 for lock-in, edge and
neutrons; honeycomb FM for nonlocal, LSSE and NV; breathing kagome FM for the photodetection).  Heavy: run on the
cluster (docs/blender/curvas.sbatch)."""
import json, os, sys
import numpy as np
from qinetic import config as C, QKTGrid
from qinetic.experiments import runners as R

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
EX = os.path.join(ROOT, "examples")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "curvas")


def mnps3():
    cfg = C.load(os.path.join(EX, "mnps3_experiments.toml")); return C.model_from_config(cfg), cfg


def fm(bdg=False):
    cfg = C.load(os.path.join(EX, "fm_honeycomb.toml")); cfg["model"]["bdg"] = bdg
    cfg["units"] = {"energy_meV": 1.0, "length_A": 3.5, "layer_spacing_A": 6.5}
    return C.model_from_config(cfg), cfg


def lockin():
    m, cfg = mnps3()
    d, _ = R.lockin(m, cfg, {"T": 30.0, "angles": {"start": 0.0, "stop": 360.0, "num": 49}, "N": 90})
    return dict(angle_deg=d["angles"], dT_perp_2w_K=np.real(d["dT_perp_2w"]), T_K=30.0, model="MnPS3 monolayer")


def edge():
    m, cfg = mnps3()
    d, _ = R.edge(m, cfg, {"T": [10.0, 20.0, 40.0], "tau_ps": 10.0, "width_um": 20.0, "gradT_K_per_mm": 1.0,
                           "lambda_um": 1.0, "N": 90})
    return dict(y_um=np.asarray(d["y_m"]) * 1e6, T_K=d["T"], Sz=np.asarray(d["profile"]), model="MnPS3 monolayer")


def neutron():
    m, cfg = mnps3()
    ex = [e for e in cfg["experiment"] if e["type"] == "neutron"][0]
    d, _ = R.neutron(m, cfg, dict(ex, n=160))
    return dict(x=d["x"], ticks=d["ticks"], labels=["Γ", "K", "M", "Γ"], omega_meV=d["omega"], I=d["intensity"],
                model="MnPS3 monolayer, T = 5 K")


def nonlocal_():
    m, cfg = fm()
    d, _ = R.nonlocal_(m, cfg, {"T": 150.0, "tau_s": 1e-13, "lambda_m_um": 2.0, "film_nm": 200.0, "kappa": 7.0,
                                "distances_um": list(np.geomspace(0.5, 16.0, 18)), "N": 90})
    return dict(d_um=np.asarray(d["d_m"]) * 1e6, R1=np.abs(d["R_1w"]), lambda_um=2.0, model="honeycomb FM, 150 K")


def lsse():
    from qinetic.experiments import nonlocal_pt as NL, spin_seebeck as SS
    m, cfg = fm(); g = QKTGrid(m, N=90, shift=0.5)
    pt = NL.PtContact(width=300e-9, thickness=7e-9, g_s=9.6e12)
    t = np.geomspace(0.05e-6, 20e-6, 16); V = []
    for tt in t:
        r = SS.lsse_from_engine(g, np.array([150.0]), 1e-13, tt, pt, energy_unit=R.MEV, length_unit=3.5e-10,
                                layer_spacing=6.5e-10, lambda_m=2e-6)
        V.append(float(np.asarray(r["sigma_sse"])[0]))
    return dict(t_um=t * 1e6, sigma_sse=np.array(V), lambda_um=2.0, model="honeycomb FM, 150 K")


def nv():
    from qinetic.experiments import nv_relaxometry as NV
    B = 0.05; fms = NV.nv_frequencies(B)
    cfg = C.load(os.path.join(EX, "fm_honeycomb.toml")); cfg["model"]["bdg"] = True; cfg["model"]["S"] = 1.5
    cfg["interaction"][0]["J"] = -1.0; cfg["interaction"][1]["D"] = 0.05
    cfg["field"]["Bz"] = 2.0 * NV.MU_B * B / NV.MEV; a = 3.96
    cfg["lattice"]["a1"] = list(np.array(cfg["lattice"]["a1"]) * a); cfg["lattice"]["a2"] = list(np.array(cfg["lattice"]["a2"]) * a)
    cfg["lattice"]["sites"] = (np.array(cfg["lattice"]["sites"]) * a).tolist()
    m = C.model_from_config(cfg); hs = np.geomspace(2e-9, 50e-9, 14); G = []
    for f in fms:
        E = NV.HBAR * 2 * np.pi * f / NV.MEV
        G.append([NV.relaxation_rate(m, h, f, 10.0, linewidth=0.01 * E, nq=300, ntheta=12)[1]["gamma"] for h in hs])
    return dict(h_nm=hs * 1e9, f_GHz=np.array(fms) / 1e9, Gamma=np.array(G), model="honeycomb FM (CrI3-like), B = 0.05 T, 10 K")


def photo():
    from qinetic.experiments import photocurrent_detection as PD
    cfg = C.load(os.path.join(EX, "kagome_breathing_fm.toml")); g = QKTGrid(C.model_from_config(cfg), N=40, shift=0.0)
    cp = PD.Coupling("ac"); T, gam = 0.5, 0.1
    w = np.linspace(0.5, 7.5, 15)
    J = np.array([PD.bulk_photocurrent(g, x, PD.linear(0.0), T, gam, cp)["total"][0] for x in w])
    r = PD.polarization_response(g, w[int(np.argmax(np.abs(J)))], T, gam, cp)["total"]
    th = np.linspace(0, np.pi, 91); Jth = PD.current_vs_angle(r, th)[:, 0]
    return dict(theta_deg=np.degrees(th), Jx=Jth / np.abs(Jth).max(), f_THz=PD.code_to_frequency(w[int(np.argmax(np.abs(J)))], 1.0) / 1e12,
                model="breathing kagome FM, AC coupling")


FUN = {"lockin": lockin, "edge": edge, "neutron": neutron, "nonlocal": nonlocal_, "lsse": lsse, "nv": nv, "photo": photo}
if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for name in sys.argv[1:]:
        d = FUN[name]()
        conv = lambda v: (np.asarray(v).real.tolist() if isinstance(v, (np.ndarray, list, tuple)) and not isinstance(v, str)
                          else (float(v) if isinstance(v, (np.floating, float, int)) else v))
        json.dump({k: conv(v) for k, v in d.items()}, open(os.path.join(OUT, f"{name}.json"), "w"))
        print("->", name)
