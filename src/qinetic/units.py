"""
Physical constants (CODATA 2018, exact SI values where defined) and the conversion of quantities with units.

Code units: energies in the energy unit E_u of the input (`[units] energy_meV`, so E_u = energy_meV meV), k_B = 1,
hbar = 1, lengths in the unit of the lattice vectors.  Hence

    temperature   T_code = k_B T / E_u
    time          tau_code = tau E_u / hbar
    field         B_code = g mu_B B / E_u          (the Zeeman energy; -B_code S^z favours S^z > 0)
    frequency     omega_code = h f / E_u

In the input file any of these quantities may be written with a unit, e.g. "10 K", "2.5 meV", "1.2 THz", "10 ps",
"2 T"; plain numbers are code units, as before.
"""
import re

import numpy as np

# ------------------------------------------------------------------ constants (SI)
E_CHARGE = 1.602176634e-19      # C (exact)
HPLANCK = 6.62607015e-34        # J s (exact)
HBAR = 1.054571817e-34          # J s (CODATA 2018, as used throughout)
KB = 1.380649e-23               # J / K (exact)
MU_B = 9.2740100783e-24         # J / T
C_LIGHT = 2.99792458e8          # m / s (exact)
MEV = 1.602176634e-22           # J
ANGSTROM = 1e-10                # m

# ------------------------------------------------------------------ unit strings
# dimension -> {unit symbol: value in SI (J for energy, K for temperature, s for time, T for field, Hz for frequency)}
UNITS = {
    "energy": {"meV": MEV, "eV": E_CHARGE, "ueV": 1e-6 * E_CHARGE, "μeV": 1e-6 * E_CHARGE, "J": 1.0,
               "K": KB, "THz": HPLANCK * 1e12, "GHz": HPLANCK * 1e9, "cm-1": HPLANCK * C_LIGHT * 100.0},
    "temperature": {"K": 1.0, "mK": 1e-3},
    "time": {"s": 1.0, "ms": 1e-3, "us": 1e-6, "μs": 1e-6, "ns": 1e-9, "ps": 1e-12, "fs": 1e-15},
    "field": {"T": 1.0, "mT": 1e-3, "G": 1e-4, "Oe": 1e-4},
    "length": {"m": 1.0, "mm": 1e-3, "um": 1e-6, "μm": 1e-6, "nm": 1e-9, "A": 1e-10, "Å": 1e-10},
    "frequency": {"Hz": 1.0, "kHz": 1e3, "MHz": 1e6, "GHz": 1e9, "THz": 1e12},
    "current": {"A": 1.0, "mA": 1e-3, "uA": 1e-6, "μA": 1e-6},
}
_QTY = re.compile(r"^\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*([^\d\s].*?)\s*$")


class UnitError(ValueError):
    pass


def parse(text):
    """'10 K' -> (10.0, 'K').  Raises UnitError for anything else."""
    m = _QTY.match(str(text))
    if not m:
        raise UnitError(f"cannot read {text!r} as a number with a unit (e.g. \"10 K\", \"2.5 meV\")")
    return float(m.group(1)), m.group(2)


def to_code(text, dimension, energy_meV, g=2.0):
    """A quantity with a unit -> code units (see the module docstring).

    dimension: 'energy', 'temperature', 'time' or 'field'.  Temperatures and fields may also be given as energies
    ('1 meV'), energies as temperatures ('10 K' = k_B x 10 K) or frequencies ('1 THz' = h x 1 THz)."""
    if energy_meV is None:
        raise UnitError(f"{text!r}: quantities with units need the energy unit of the input, [units] energy_meV")
    v, u = parse(text)
    Eu = float(energy_meV) * MEV
    if dimension == "time":
        if u not in UNITS["time"]:
            raise UnitError(f"{text!r}: a time needs one of {', '.join(UNITS['time'])}")
        return v * UNITS["time"][u] * Eu / HBAR
    if dimension == "field" and u in UNITS["field"]:
        return g * MU_B * v * UNITS["field"][u] / Eu
    if dimension == "temperature" and u in UNITS["temperature"]:
        return KB * v * UNITS["temperature"][u] / Eu
    if dimension in ("energy", "temperature", "field") and u in UNITS["energy"]:
        return v * UNITS["energy"][u] / Eu
    allowed = sorted(set(UNITS["energy"]) | set(UNITS.get(dimension, {})))
    raise UnitError(f"{text!r}: unit '{u}' is not a unit of {dimension}; use one of {', '.join(allowed)}")


def to_si(text, dimension):
    """A quantity with a unit -> SI value (s, K, T, J) without code units (for the virtual experiments)."""
    v, u = parse(text)
    table = UNITS[dimension]
    if u not in table:
        raise UnitError(f"{text!r}: a {dimension} needs one of {', '.join(table)}")
    return v * table[u]


def temperature_to_code(T_K, energy_meV):
    """Kelvin -> code units."""
    return KB * np.asarray(T_K, float) / (float(energy_meV) * MEV)


def tau_to_code(tau_s, energy_meV):
    """Seconds -> code units (hbar / E_u)."""
    return np.asarray(tau_s, float) * float(energy_meV) * MEV / HBAR
