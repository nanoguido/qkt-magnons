"""
Virtual experiments from the input file: one [[experiment]] table per set-up, `type` selects it.

    [units]                      energy_meV (energy unit of the couplings), length_A (length unit of the lattice),
                                 layer_spacing_A (for sheet -> bulk quantities)
    [[experiment]]
    type = "neutron" | "nv" | "edge" | "lockin" | "nonlocal" | "spin_seebeck" | "photodetector"
    ... parameters of the set-up (SI or the units named in the key), see the functions below

Each run writes <folder>/experiment_<n>_<type>.json and a figure.  Temperatures are in kelvin.
"""
import json
import os

import numpy as np

from ..engines.kinetic import QKTGrid
from ..inputs import config as C

from ..units import MEV, KB, HBAR  # noqa: E402


def _pt(ex, used):
    """The `pt` table of an experiment; keys this set-up does not use are reported instead of silently ignored."""
    import warnings
    p = ex.get("pt", {})
    extra = sorted(set(p) - set(used))
    if extra:
        warnings.warn(f"experiment {ex.get('type')}: pt keys {extra} are not used by this set-up "
                      f"(it uses {sorted(used)})", stacklevel=2)
    return p


def _pt_contact(ex):
    """Pt strip of the nonlocal and spin Seebeck set-ups (nonlocal_pt.PtContact; defaults: Cornelissen et al.)."""
    from . import nonlocal_pt as NL
    p = _pt(ex, ("width_nm", "thickness_nm", "g_s", "theta_SH", "sigma_c", "lambda_e_nm"))
    return NL.PtContact(width=float(p.get("width_nm", 300.0)) * 1e-9, thickness=float(p.get("thickness_nm", 7.0)) * 1e-9,
                        g_s=float(p.get("g_s", 9.6e12)), theta=float(p.get("theta_SH", 0.11)),
                        sigma_e=float(p.get("sigma_c", 2.0e6)), lambda_s=float(p.get("lambda_e_nm", 1.5)) * 1e-9)


def _units(cfg):
    u = cfg.get("units", {})
    if "energy_meV" not in u or "length_A" not in u:
        raise C.ConfigError("[[experiment]] needs [units] energy_meV and length_A (physical units of the model)")
    return float(u["energy_meV"]), float(u["length_A"]), float(u.get("layer_spacing_A", 6.5))


def _code_T(TK, E0):
    return TK * KB / (E0 * MEV)


def _code_tau(tau_s, E0):
    return tau_s * E0 * MEV / HBAR


def _span(v):
    if isinstance(v, dict):
        return np.linspace(float(v["start"]), float(v["stop"]), int(v["num"]))
    return np.atleast_1d(np.asarray(v, float))


def _fig():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


# ------------------------------------------------------------------ inelastic neutron scattering
def neutron(model, cfg, ex):
    """path = [[qx, qy], ...] (lattice units of the file), labels, omega (energy units), T (K), fwhm (energy units),
    ion (form factor, e.g. 'Mn2+'; optional)."""
    from . import neutron as NE
    E0, A0, _ = _units(cfg)
    if not model.bdg:
        raise C.ConfigError("[[experiment]] neutron: set [model] bdg = true")
    pts = [np.asarray(p, float) + 1e-6 for p in C._need(ex, "path", "experiment neutron")]
    om = _span(C._need(ex, "omega", "experiment neutron"))
    x, ticks, om, I = NE.spectrum_along_path(model, pts, om, n=int(ex.get("n", 120)),
                                             T=_code_T(float(ex.get("T", 0.0)), E0), fwhm=float(ex.get("fwhm", 0.05)),
                                             ion=ex.get("ion"), length_unit_angstrom=A0)
    plt = _fig(); fig, ax = plt.subplots(figsize=(5, 3.6))
    ax.pcolormesh(x, om, I.T, shading="auto", cmap="viridis", vmax=np.percentile(I, 99.5))
    ax.set_xticks(ticks); ax.set_xticklabels(ex.get("labels", [""] * len(ticks)))
    ax.set_ylabel(f"energy ({E0:g} meV)"); ax.set_title("LSWT neutron intensity", fontsize=9)
    return dict(x=x, ticks=ticks, omega=om, intensity=I), fig


# ------------------------------------------------------------------ NV relaxometry
def nv(model, cfg, ex):
    """heights_nm = [...], frequencies_GHz = [...] (or B_T: the two ESR lines of a field along the NV axis),
    T (K), linewidth (fraction of the NV energy), nq, ntheta."""
    from . import nv_relaxometry as NV
    E0, A0, _ = _units(cfg)
    if not model.bdg:
        raise C.ConfigError("[[experiment]] nv: set [model] bdg = true")
    hs = _span(C._need(ex, "heights_nm", "experiment nv")) * 1e-9
    fs = (np.array(NV.nv_frequencies(float(ex["B_T"]))) if "B_T" in ex
          else _span(C._need(ex, "frequencies_GHz", "experiment nv")) * 1e9)
    T = float(ex.get("T", 10.0)); lw = float(ex.get("linewidth", 0.01))
    rates = []
    for f in fs:
        E = NV.HBAR * 2 * np.pi * f / (E0 * MEV)
        rates.append([NV.relaxation_rate(model, h, f, T, length_unit=A0 * 1e-10, energy_unit=E0 * MEV,
                                         linewidth=lw * E, nq=int(ex.get("nq", 300)),
                                         ntheta=int(ex.get("ntheta", 12)))[1]["gamma"] for h in hs])
    plt = _fig(); fig, ax = plt.subplots(figsize=(4.4, 3.4))
    for f, r in zip(fs, rates):
        ax.loglog(hs * 1e9, r, "o-", label=f"{f / 1e9:.3f} GHz")
    ax.set_xlabel("NV height (nm)"); ax.set_ylabel(r"$\Gamma$ (1/s)"); ax.legend(fontsize=7)
    return dict(heights_m=hs, frequencies_Hz=fs, rate=np.array(rates)), fig


# ------------------------------------------------------------------ spin Nernst edge accumulation
def edge(model, cfg, ex):
    """T = [...] (K), tau_ps, width_um, gradT_K_per_mm, lambda_um (spin diffusion length); optional Pt contacts:
    pt = {G_s_over_chi, thickness_nm, lambda_e_nm, sigma_c, theta_SH, length_mm}."""
    from . import edge_accumulation as E
    E0, A0, LA = _units(cfg)
    g = QKTGrid(model, N=int(ex.get("N", 90)), shift=C.grid_shift(model))
    tau = _code_tau(float(ex.get("tau_ps", 10.0)) * 1e-12, E0)
    w = float(ex.get("width_um", 20.0)) * 1e-6; dxT = float(ex.get("gradT_K_per_mm", 1.0)) * 1e3
    y = np.linspace(-w / 2, w / 2, 201); out = dict(T=[], alpha_xy=[], profile=[], V_ISHE=[])
    for TK in _span(C._need(ex, "T", "experiment edge")):
        mag = E.coefficients_from_engine(g, _code_T(TK, E0), tau, E0, A0, LA,
                                         length=float(ex.get("lambda_um", 1.0)) * 1e-6)
        r = E.solve(mag, w, dxT)
        V = np.nan
        if "pt" in ex:
            p = _pt(ex, ("G_s_over_chi", "thickness_nm", "lambda_e_nm", "sigma_c", "theta_SH", "length_mm"))
            pt = E.MetalContact(G_s=float(p.get("G_s_over_chi", 1000.0)) * mag.chi,
                                thickness=float(p.get("thickness_nm", 10.0)) * 1e-9,
                                lambda_e=float(p.get("lambda_e_nm", 1.5)) * 1e-9, sigma_c=float(p.get("sigma_c", 5e6)),
                                theta_SH=float(p.get("theta_SH", 0.1)), length=float(p.get("length_mm", 1.0)) * 1e-3)
            V = E.solve(mag, w, dxT, pt, pt).V_top
        out["T"].append(TK); out["alpha_xy"].append(mag.alpha_xy); out["profile"].append(r.spin_density(y))
        out["V_ISHE"].append(V)
    plt = _fig(); fig, ax = plt.subplots(figsize=(4.4, 3.4))
    for TK, p in zip(out["T"], out["profile"]):
        ax.plot(y * 1e6, p, label=f"{TK:g} K")
    ax.set_xlabel(r"$y$ ($\mu$m)"); ax.set_ylabel(r"$S^z$ ($\hbar$/m$^3$)"); ax.legend(fontsize=7)
    out["y_m"] = y
    return out, fig


# ------------------------------------------------------------------ Hall bar with an AC heater, lock-in
def lockin(model, cfg, ex):
    """T (K), tau_ps, length_um, width_um, thickness_nm, angles (deg, bar vs crystal), current_uA, heater_ohm,
    kappa_phonon (W/mK), heat_capacity (J/m^3K), frequency_Hz."""
    from . import lockin_2omega as X
    E0, A0, LA = _units(cfg)
    g = QKTGrid(model, N=int(ex.get("N", 90)), shift=C.grid_shift(model))
    TK = float(ex.get("T", 30.0)); tau = _code_tau(float(ex.get("tau_ps", 10.0)) * 1e-12, E0)
    L = float(ex.get("length_um", 200.0)) * 1e-6; W = float(ex.get("width_um", 40.0)) * 1e-6
    t = float(ex.get("thickness_nm", 50.0)) * 1e-9; I = float(ex.get("current_uA", 20.0)) * 1e-6
    tens = X.tensors_from_engine(g, _code_T(TK, E0), tau, E0, A0, t, layer_spacing_A=LA,
                                 kappa_phonon=float(ex.get("kappa_phonon", 1.0)), C=float(ex.get("heat_capacity", 1.5e5)))
    om = 2 * np.pi * float(ex.get("frequency_Hz", 13.0))
    angles = _span(ex.get("angles", [0.0, 15.0, 30.0, 45.0, 60.0]))
    out = dict(angles=angles, dT_perp_2w=[], dT_par_w=[])
    for a in angles:
        h = X.Heater(0.95 * L, L, 0.0, W, X.joule_heater(0.0, I, float(ex.get("heater_ohm", 100.0))))
        bar = X.HallBar(L, W, t, [h], angle=a, nx=int(ex.get("nx", 81)), ny=int(ex.get("ny", 17)))
        bar.heaters[0].power = {0: bar.heaters[0].power[0], 1: bar.heaters[0].power[2]}
        r = X.solve(bar, tens, omega=om)
        out["dT_perp_2w"].append(r.transverse(2, 0.5 * L)); out["dT_par_w"].append(r.longitudinal(1, 0.3 * L, 0.7 * L))
    out["dT_perp_2w"] = np.array(out["dT_perp_2w"]); out["dT_par_w"] = np.array(out["dT_par_w"])
    plt = _fig(); fig, ax = plt.subplots(figsize=(4.4, 3.4))
    ax.plot(angles, out["dT_perp_2w"].real * 1e9, "o-")
    ax.set_xlabel("bar angle (deg)"); ax.set_ylabel(r"Re $\Delta T_\perp(2\omega)$ (nK)"); ax.axhline(0, color="0.6", lw=0.5)
    return out, fig


# ------------------------------------------------------------------ nonlocal transport between Pt strips
def nonlocal_(model, cfg, ex):
    """T (K), tau_s, distances_um, lambda_m_um, film_nm, pt = {width_nm, thickness_nm, g_s}, kappa (W/mK)."""
    from . import nonlocal_pt as NL
    E0, A0, LA = _units(cfg)
    g = QKTGrid(model, N=int(ex.get("N", 90)), shift=C.grid_shift(model))
    mk = lambda: _pt_contact(ex)
    bulk = NL.bulk_from_engine(g, float(ex.get("T", 150.0)), float(ex.get("tau_s", 1e-13)), energy_unit=E0 * MEV,
                               length_unit=A0 * 1e-10, layer_spacing=LA * 1e-10, alpha_G=float(ex.get("alpha_G", 1e-3)))
    ch = bulk.channel(kappa=float(ex.get("kappa", 7.0)), lambda_m=float(ex.get("lambda_m_um", 2.0)) * 1e-6)
    d = _span(ex.get("distances_um", {"start": 0.5, "stop": 15.0, "num": 12})) * 1e-6
    film = float(ex.get("film_nm", 200.0)) * 1e-9
    R1 = np.array([NL.lateral_nonlocal(mk(), mk(), ch, x, film).R_per_length for x in d])
    R2 = np.array([NL.lateral_nonlocal(mk(), mk(), ch, x, film, mode="thermal").R_per_length for x in d])
    plt = _fig(); fig, ax = plt.subplots(1, 2, figsize=(8, 3.2))
    ax[0].semilogy(d * 1e6, np.abs(R1), "o-"); ax[0].set_xlabel("d (um)"); ax[0].set_ylabel(r"$|R_{1\omega}|$/length")
    ax[1].plot(d * 1e6, R2, "o-"); ax[1].axhline(0, color="0.6", lw=0.5); ax[1].set_xlabel("d (um)")
    ax[1].set_ylabel(r"$V/I^2$/length (thermal)")
    return dict(d_m=d, R_1w=R1, R_2w=R2, sigma_m=bulk.sigma_m), fig


# ------------------------------------------------------------------ longitudinal spin Seebeck
def spin_seebeck(model, cfg, ex):
    """T = [...] (K), tau_s, film_um, lambda_m_um, pt = {width_nm, thickness_nm, g_s}."""
    from . import nonlocal_pt as NL, spin_seebeck as SS
    E0, A0, LA = _units(cfg)
    g = QKTGrid(model, N=int(ex.get("N", 90)), shift=C.grid_shift(model))
    pt = _pt_contact(ex)
    r = SS.lsse_from_engine(g, _span(C._need(ex, "T", "experiment spin_seebeck")), float(ex.get("tau_s", 1e-13)),
                            float(ex.get("film_um", 1.0)) * 1e-6, pt, energy_unit=E0 * MEV, length_unit=A0 * 1e-10,
                            layer_spacing=LA * 1e-10, lambda_m=float(ex.get("lambda_m_um", 2.0)) * 1e-6)
    plt = _fig(); fig, ax = plt.subplots(figsize=(4.4, 3.4))
    ax.plot(r["T"], np.asarray(r["sigma_sse"]) * 1e9, "o-"); ax.set_xlabel("T (K)"); ax.set_ylabel(r"$\sigma_{SSE}$ (nV/K)")
    return {k: np.asarray(v) for k, v in r.items()}, fig


# ------------------------------------------------------------------ detection of light-driven currents
def photodetector(model, cfg, ex):
    """omega (energy units), T (K), gamma (energy units), coupling 'ac' | 'zeeman' | 'dipole' (dipole in C m),
    E0_V_per_m (field amplitude), pol_angle (deg), pt_length_mm.  The voltage does not depend on the number of
    layers (j_3D = j_2D / layer spacing), so there is no n_layers input."""
    from . import photocurrent_detection as PD
    E0, A0, LA = _units(cfg)
    g = QKTGrid(model, N=int(ex.get("N", 60)), shift=C.grid_shift(model))
    cp = PD.Coupling(ex.get("coupling", "ac"), **({"dipole": float(ex["dipole"])} if "dipole" in ex else {}))
    smp = PD.Sample(energy_meV=E0, length_A=A0, layer_spacing=LA * 1e-10)
    pt = PD.PtDetector(length=float(ex.get("pt_length_mm", 1.0)) * 1e-3)
    I = PD.C_LIGHT * PD.EPS0 * float(ex.get("E0_V_per_m", 1e6)) ** 2 / 2
    pol = PD.linear(np.radians(float(ex.get("pol_angle", 0.0))))
    T = _code_T(float(ex.get("T", 10.0)), E0); gam = float(ex.get("gamma", 0.05))
    om = _span(C._need(ex, "omega", "experiment photodetector"))
    J = np.array([PD.bulk_photocurrent(g, w, pol, T, gam, cp)["total"][0] for w in om])
    V = np.array([PD.detect(j, I, smp, cp, pt)["V_ISHE"] for j in J])
    plt = _fig(); fig, ax = plt.subplots(figsize=(4.4, 3.4))
    ax.semilogy(PD.code_to_frequency(om, E0) / 1e12, np.abs(V), "o-")
    ax.set_xlabel("f (THz)"); ax.set_ylabel(r"$|V_{\rm ISHE}|$ (V)")
    return dict(omega=om, J_code=J, V_ISHE=V), fig


RUNNERS = {"neutron": neutron, "nv": nv, "edge": edge, "lockin": lockin, "nonlocal": nonlocal_,
           "spin_seebeck": spin_seebeck, "photodetector": photodetector}


def run_all(model, cfg, folder, log=print):
    """Run every [[experiment]] table; returns the list of output files."""
    os.makedirs(folder, exist_ok=True)
    files = []
    for k, ex in enumerate(cfg.get("experiment", []), 1):
        typ = ex.get("type")
        if typ not in RUNNERS:
            raise C.ConfigError(f"[[experiment]] #{k}: type must be one of {sorted(RUNNERS)} (got {typ!r})")
        log(f"[experiment] #{k} {typ}")
        data, fig = RUNNERS[typ](model, cfg, ex)
        base = os.path.join(folder, f"experiment_{k}_{typ}")
        out = {}
        for key, v in data.items():                     # complex signals (lock-in X + iY): real part under the key,
            v = np.asarray(v)                           # imaginary part (quadrature) under key + "_imag"
            out[key] = v.real.tolist()
            if np.iscomplexobj(v):
                out[key + "_imag"] = v.imag.tolist()
        with open(base + ".json", "w") as f:
            json.dump(out, f, indent=1)
        fig.tight_layout(); fig.savefig(base + ".png", dpi=150)
        files += [base + ".json", base + ".png"]
        log(f"  -> {base}.json, .png")
    return files
