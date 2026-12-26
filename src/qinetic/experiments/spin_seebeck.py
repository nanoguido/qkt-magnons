"""
Longitudinal spin Seebeck effect (LSSE) in a magnet|Pt bilayer (virtual experiment 4 of docs/experiments_roadmap.md):
a temperature difference across the magnetic film drives a bulk magnon spin current, the magnon accumulation builds up
at the interfaces, part of it flows into the Pt and is converted into an inverse spin Hall voltage.

Model: the one-dimensional magnon chemical-potential diffusion of L. J. Cornelissen, K. J. H. Peters, G. E. W. Bauer,
R. A. Duine and B. J. van Wees, PRB 94, 014412 (2016), Sec. III D (CPBDW), with T_m = T_phonon, a linear phonon
temperature across the film and no Kapitza resistance.  Units and conventions: those of experiments/nonlocal_pt.py
(SI; mu in volts; J = (2e/hbar) j_s in A/m^2; J = -sigma_m d_x mu - (L/T) d_x T).

Geometry: substrate (x = 0, e.g. GGG) | magnet (0 < x < d) | Pt (x > d).  Delta T = T(0) - T(d) (CPBDW: T_L - T_R),
d_x T = -Delta T / d.  Boundary conditions: J(0) = 0 (substrate), J(d) = G mu(d), G = (1/G_N + 1/g_s)^-1 (interface in
series with the spin conductance of the Pt film, PtContact.contact_conductance()).  Solution (C = cosh(d/l_m),
S = sinh(d/l_m)):
    mu(x) = A cosh(x/l_m) - l_m s0 sinh(x/l_m),   s0 = (L/T) d_xT / sigma_m,
    J_int = G l_m (L / T) (Delta T / d) (C - 1) / (sigma_m S + G l_m C),
    E_ISHE = theta <J> / sigma_e,  <J> = J_int (l_s / t) tanh(t / 2 l_s),
    sigma_SSE = d E_ISHE / Delta T  (V/K; CPBDW: d V_ISHE / (t_y Delta T)).
For t >> l_s and spin_factor f = 1/2 this is exactly the closed form of CPBDW Sec. III D (Eq. 30),
    sigma_SSE = g_s l_s l_m L theta (C - 1) / (t sigma_e T [g_s l_m C + sigma_m (1 + 2 g_s l_s / sigma_e) S]).

Sign: L is the signed bulk coefficient for spin along the fixed quantization axis (from the engine: spin in units
of -hbar z).  Reversing the magnetization of a ferromagnet reverses L and therefore V (the LSSE is odd in M).  For a
uniaxial antiferromagnet in the collinear phase, L is odd in the field and vanishes at B = 0; in the spin-flop
(canted) phase the spin charge of the engine is not conserved and the functions return nan (see field_sweep).
"""
import math

import numpy as np

from .nonlocal_pt import PtContact, MagnonChannel, bulk_from_engine, fm_spin_conductance_from_engine

__all__ = ["lsse_1d", "sigma_sse_closed_form", "build_grid", "lsse_from_engine", "field_sweep"]


def lsse_1d(d, channel, pt, delta_T=1.0, npts=0):
    """
    LSSE of a film of thickness d (m) with bulk channel (MagnonChannel: sigma_m, lambda_m, L, T) under Pt (PtContact).
    Returns dict: sigma_sse (V/K), E (V/m), V = E * pt.length, J_int (A/m^2, spin current into the Pt),
    mu_top = mu(d), mu_bottom = mu(0) (V), x, mu (profile on npts points if npts > 0).
    """
    lm, sm = channel.lambda_m, channel.sigma_m
    dTdx = -delta_T / d
    s0 = (channel.L / channel.T) * dTdx / sm                  # = -mu'(0) (zero spin current at the substrate)
    G = pt.contact_conductance()
    x = d / lm
    th, sech = math.tanh(x), 2.0 * math.exp(-x) / (1.0 + math.exp(-2.0 * x))   # overflow-free for d >> l_m
    # written with tanh and 1/cosh: mu(d) = s0 l_m sigma_m (1/C - 1) / (sigma_m tanh + G l_m),  J_int = G mu(d)
    mu_d = s0 * lm * sm * (sech - 1.0) / (sm * th + G * lm)
    mu_0 = s0 * lm * (sm * (1.0 - sech) + G * lm * th) / (sm * th + G * lm)
    J_int = G * mu_d
    E = pt.detection_field(J_int)
    out = dict(sigma_sse=d * E / delta_T, E=E, V=E * pt.length, J_int=J_int, mu_top=mu_d, mu_bottom=mu_0)
    if npts:
        # mu(x) = P exp(-(d - x)/l_m) + Q exp(-x/l_m), with mu(d) = mu_d and mu'(0) = -s0
        u = math.exp(-x)
        P = (mu_d - lm * s0 * u) / (1.0 + u * u)
        Q = P * u + lm * s0
        xs = np.linspace(0.0, d, npts)
        out.update(x=xs, mu=P * np.exp(-(d - xs) / lm) + Q * np.exp(-xs / lm))
    return out


def sigma_sse_closed_form(d, channel, pt):
    """CPBDW Eq. 30 (Sec. III D, t >> l_s):
    sigma_SSE = g_s l_s l_m L theta (C - 1) / (t sigma_e T [g_s l_m C + sigma_m (1 + 2 g_s l_s / sigma_e) S])."""
    lm, sm, gs, ls, se = channel.lambda_m, channel.sigma_m, pt.g_s, pt.lambda_s, pt.sigma_e
    x = d / lm
    th, sech = math.tanh(x), 2.0 * math.exp(-x) / (1.0 + math.exp(-2.0 * x))
    # numerator and denominator divided by cosh(d/l_m)
    return gs * ls * lm * channel.L * pt.theta * (1 - sech) / (
        pt.thickness * se * channel.T * (gs * lm + sm * (1 + 2 * gs * ls / se) * th))


def build_grid(cfg, N=60, shift=0.5):
    """QKTGrid of a configuration dictionary (the input-file format)."""
    from .. import config as Cfg
    from ..engines.kinetic import QKTGrid
    return QKTGrid(Cfg.model_from_config(cfg), N=N, shift=shift)


def lsse_from_engine(g, temperatures, tau, film_thickness, pt, *, energy_unit, length_unit, layer_spacing,
                     tau_mr=None, alpha_G=None, lambda_m=None, g_mix=None, spin_density=None, delta_T=1.0):
    """
    LSSE vs temperature with the bulk coefficients of the engine (nonlocal_pt.bulk_from_engine) for a fixed model g.
      temperatures  K (iterable);  tau  transport relaxation time, s (number or callable tau(T))
      lambda_m      input relaxation length (m, number or callable) when tau_mr / alpha_G are not given
      g_mix, spin_density  if both given, g_s(T) = fm_spin_conductance_from_engine(...) (ferromagnets); otherwise
                    pt.g_s is used at every temperature
    Returns dict of arrays: T, sigma_m, L, lambda_m, g_s, sigma_sse, V.
    """
    from dataclasses import replace
    rows = []
    for T in temperatures:
        t = tau(T) if callable(tau) else tau
        b = bulk_from_engine(g, T, t, energy_unit=energy_unit, length_unit=length_unit, layer_spacing=layer_spacing,
                             tau_mr=tau_mr, alpha_G=alpha_G)
        lam = (lambda_m(T) if callable(lambda_m) else lambda_m) if lambda_m is not None else b.lambda_m
        ch = b.channel(lambda_m=lam)
        p = pt
        if g_mix is not None and spin_density is not None:
            p = replace(pt, g_s=fm_spin_conductance_from_engine(g_mix, b.extra["W"], spin_density))
        r = lsse_1d(film_thickness, ch, p, delta_T) if b.spin_conserved else dict(sigma_sse=np.nan, V=np.nan)
        rows.append((T, b.sigma_m, b.L, lam, p.g_s, r["sigma_sse"], r["V"]))
    a = np.array(rows, float)
    return dict(zip(("T", "sigma_m", "L", "lambda_m", "g_s", "sigma_sse", "V"), a.T))


def field_sweep(cfg, fields, T, tau, film_thickness, pt, *, energy_unit, length_unit, layer_spacing, N=60,
                field_key="Bz", tau_mr=None, alpha_G=None, lambda_m=None, delta_T=1.0):
    """
    LSSE vs magnetic field (engine energy units, cfg['field'][field_key]) at temperature T (K).  Each field builds
    its own model (with `relax` in the configuration the order follows the field: spin-flop, canting).  Where the
    spin charge is not conserved (canted order) the spin coefficients and the signal are nan and spin_conserved is
    False.  Returns dict of arrays: B, gap (engine units), sigma_m, L, lambda_m, sigma_sse, spin_conserved.
    """
    import copy
    rows = []
    for B in fields:
        c = copy.deepcopy(cfg)
        c.setdefault("field", {})[field_key] = float(B)
        g = build_grid(c, N=N)
        b = bulk_from_engine(g, T, tau, energy_unit=energy_unit, length_unit=length_unit,
                             layer_spacing=layer_spacing, tau_mr=tau_mr, alpha_G=alpha_G)
        lam = lambda_m if lambda_m is not None else b.lambda_m
        r = lsse_1d(film_thickness, b.channel(lambda_m=lam), pt, delta_T) if b.spin_conserved else \
            dict(sigma_sse=np.nan)
        rows.append((B, float(np.min(np.abs(g.L))), b.sigma_m, b.L, lam, r["sigma_sse"], float(b.spin_conserved)))
    a = np.array(rows, float)
    out = dict(zip(("B", "gap", "sigma_m", "L", "lambda_m", "sigma_sse", "spin_conserved"), a.T))
    out["spin_conserved"] = out["spin_conserved"].astype(bool)
    return out
