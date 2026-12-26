"""
Known tables and keys of the input file, and the check that flags the unknown ones ("did you mean ...?").

A typo such as `[field] bz = 0.5` used to be ignored silently (the field stayed zero).  `unknown_keys(cfg)` returns one
message per table or key that the code never reads; the command line prints them as warnings before any calculation.
The lists below are the keys the code reads (inputs/config.py, cli/runners.py, experiments/runners.py, models/);
they are the seed of the full schema (types, defaults, units) planned for a later version.
"""
import difflib

_JXX = [f"J{a}{b}" for a in "xyz" for b in "xyz"]

TABLES = {
    "model": {"name", "S", "statistics", "hamiltonian", "quantum_anisotropy", "bdg", "spin_axis"},
    "lattice": {"type", "a", "a1", "a2", "sites", "names", "spins", "directions", "angles", "relax"},
    "interaction": {"type", "shell", "bonds", "direction", "sites", "J", "Jz", "D", "Dp", "frame", "K", "Gamma",
                    "Gamma_p", "theta_z", "layers", "cutoff", "decay_length", "strain_exponent", "strain_decay",
                    *_JXX},
    "anisotropy": {"K", "axis"},
    "field": {"Bz", "B"},
    "strain": {"tensor", "uniaxial", "angle", "poisson", "biaxial", "shear"},
    "layers": {"number", "stacking", "shifts", "interlayer_distance", "sliding", "spins", "directions"},
    "onsite": {"site", "eps"},
    "hopping": {"bonds", "layers", "t", "cutoff", "decay_length", "strain_exponent", "strain_decay"},
    "pairing": {"bonds", "layers", "Delta", "cutoff", "decay_length", "strain_exponent", "strain_decay"},
    "charges": None,                                   # free names (one array per tracked density)
    "phonons": {"masses", "directions", "w0"},
    "force": {"shell", "bonds", "direction", "sites", "longitudinal", "transverse", "out_of_plane", "layers",
              "cutoff", "decay_length", "strain_exponent", "strain_decay", "gruneisen"},
    "magnetoelastic": {"bonds"},
    "calculation": {"temperatures"},
    "units": {"energy_meV", "length_A", "temperature", "tau_ps", "gradT_K_per_um", "phonon_sheet_conductance",
              "layer_spacing_A"},
    "bulk": {"N", "observables", "drives", "orders", "transport", "tau", "relaxation", "ordering", "decompose",
             "exact_tau", "component", "orbital", "heater", "tau1_magnetization"},
    "torus": {"Ny", "Nkx", "tau", "observables"},
    "ribbon": {"Ny", "Nkx", "tau", "observables", "drives", "relaxation", "direction", "profile", "fade",
               "magnetization_centre"},
    "flake": {"Nx", "Ny", "tau", "gradient_axis", "alpha", "relaxed", "radius"},
    "heater": {"radius", "sigma", "tau", "alpha", "local_eq", "phonon_ratio", "tau_mm", "relaxed", "Nx", "Ny"},
    "light": {"omega", "polarization", "gamma", "gamma2", "coupling", "g", "striction", "observables", "N"},
    "experiment": None,                                # per type, below
    "output": {"folder", "plots"},
}

_EXP_COMMON = {"type", "T", "N"}
EXPERIMENTS = {
    "neutron": {"path", "labels", "omega", "fwhm", "ion", "n"},
    "nv": {"heights_nm", "frequencies_GHz", "B_T", "linewidth", "nq", "ntheta"},
    "edge": {"tau_ps", "width_um", "lambda_um", "gradT_K_per_mm", "length_mm", "pt"},
    "lockin": {"tau_ps", "angles", "current_uA", "frequency_Hz", "heat_capacity", "heater_ohm", "kappa_phonon",
               "length_um", "width_um", "thickness_nm", "nx", "ny"},
    "nonlocal": {"tau_s", "alpha_G", "distances_um", "film_nm", "kappa", "lambda_m_um", "pt"},
    "spin_seebeck": {"tau_s", "film_um", "lambda_m_um", "pt"},
    "photodetector": {"omega", "E0_V_per_m", "coupling", "dipole", "gamma", "n_layers", "pol_angle", "pt_length_mm"},
}
PT_KEYS = {"theta_SH", "thickness_nm", "width_nm", "sigma_c", "lambda_e_nm", "G_s_over_chi", "g_s", "length_mm"}
SPAN_KEYS = {"start", "stop", "num"}


def _suggest(key, known):
    m = difflib.get_close_matches(key, sorted(known), n=1, cutoff=0.6)
    if not m:                                          # case slips (bz -> Bz) are below the ratio cutoff
        m = [k for k in known if k.lower() == key.lower()]
    return f" (did you mean '{m[0]}'?)" if m else ""


def _check_keys(where, table, known, out):
    for k in table:
        if k not in known:
            out.append(f"{where}: unknown key '{k}'{_suggest(k, known)}; it is ignored")


def unknown_keys(cfg):
    """Messages for every table or key of the input file that the code does not read."""
    out = []
    for name, val in cfg.items():
        if name not in TABLES:
            out.append(f"unknown table [{name}]{_suggest(name, TABLES)}; it is ignored")
            continue
        known = TABLES[name]
        items = val if isinstance(val, list) else [val]
        for n, t in enumerate(items, 1):
            if not isinstance(t, dict):
                continue
            where = f"[[{name}]] #{n}" if isinstance(val, list) else f"[{name}]"
            if name == "experiment":
                typ = t.get("type")
                if typ not in EXPERIMENTS:
                    continue                           # the runner reports the bad type itself
                _check_keys(f"{where} ({typ})", t, _EXP_COMMON | EXPERIMENTS[typ], out)
                for k, v in t.items():
                    if k == "pt" and isinstance(v, dict):
                        _check_keys(f"{where} ({typ}) pt", v, PT_KEYS, out)
                continue
            if known is not None:
                _check_keys(where, t, known, out)
    return out
