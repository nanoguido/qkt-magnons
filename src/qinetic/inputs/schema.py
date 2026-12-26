"""
The input file, described once: every table and key with its type, default, unit and meaning.

From this description the package
  * reports unknown tables and keys, with a suggestion ("did you mean 'Bz'?"),
  * checks the types of the values before any calculation (one message per problem),
  * converts quantities written with a unit ("10 K", "2.5 meV", "10 ps", "2 T") to code units,
  * renames deprecated keys to their current name (with a note),
  * writes the reference of the input file (docs/input_reference.md, `qkt schema`).

Key(kind, default, unit, doc):
  kind     number | int | bool | str | numlist (number or one per site) | vector | list | span (number, list or
           {start, stop, num}) | any
  unit     the dimension of a code-unit quantity that may also be written with a unit: energy, temperature, time,
           field; for the virtual experiments ("si" keys) the SI unit the plain number is read in, e.g. ("time", 1e-12)
           for tau_ps.
"""
from dataclasses import dataclass, field
from typing import Any, Optional

import difflib

from .. import units as U


@dataclass
class Key:
    kind: str = "any"
    default: Any = None
    unit: Optional[str] = None          # code-unit dimension (energy, temperature, time, field)
    doc: str = ""
    choices: Optional[tuple] = None
    si: Optional[tuple] = None          # experiments: (dimension, SI value of one plain unit)


@dataclass
class Table:
    doc: str
    keys: dict = field(default_factory=dict)
    array: bool = False                 # [[name]] (several tables) instead of [name]
    free: bool = False                  # any key name (e.g. [charges])


def _K(**kw):
    return Key(**kw)


E, T_, TIME, B = "energy", "temperature", "time", "field"
_JXX = {f"J{a}{b}": _K(kind="number", unit=E, doc=f"component {a}{b} of the exchange tensor") for a in "xyz" for b in "xyz"}
_DIST = {
    "layers": _K(kind="list", doc="interlayer coupling between these two layers, e.g. [0, 1]"),
    "cutoff": _K(kind="number", doc="interlayer: 3D distance up to which pairs are coupled"),
    "decay_length": _K(kind="number", doc="interlayer: J(d) = J exp[-(d - d0)/decay_length]"),
    "strain_exponent": _K(kind="number", doc="strain: coupling ~ (d0/d)^strain_exponent"),
    "strain_decay": _K(kind="number", doc="strain: coupling ~ exp[-(d - d0)/strain_decay]"),
}

TABLES = {
    # ---------------------------------------------------------------- the model
    "model": Table("What the system is.", {
        "name": _K(kind="str", default="model", doc="label used in logs and figures"),
        "hamiltonian": _K(kind="str", default="spins", choices=("spins", "phonons", "quadratic"),
                          doc="spins (spin waves), phonons (masses and springs) or a quadratic model (bosons or fermions)"),
        "statistics": _K(kind="str", default="bose", choices=("bose", "fermi"),
                         doc="quantum statistics (fermi: hamiltonian = \"quadratic\"; with [[pairing]]: superconductor, BdG)"),
        "mu": _K(kind="number", default=0.0, unit=E, doc="chemical potential (fermions)"),
        "S": _K(kind="number", default=1.0, doc="spin length"),
        "quantum_anisotropy": _K(kind="bool", default=True,
                                 doc="K (S^z)^2 -> -K (2S-1) n (true) or the classical -2 K S n (false)"),
        "bdg": _K(kind="bool", default=False, doc="force the BdG (non-collinear) builder"),
        "spin_axis": _K(kind="vector", default=[0, 0, 1], doc="spin component carried by the spin current"),
    }),
    "lattice": Table("Bravais lattice, basis and magnetic order.", {
        "type": _K(kind="str", choices=("square", "square_neel", "triangular", "honeycomb", "kagome", "lieb"),
                   doc="a preset lattice instead of a1, a2, sites"),
        "a": _K(kind="number", default=1.0, doc="nearest-neighbour distance of a preset"),
        "a1": _K(kind="vector", doc="first primitive vector (along x for ribbons and flakes)"),
        "a2": _K(kind="vector", doc="second primitive vector"),
        "sites": _K(kind="list", doc="basis positions"),
        "names": _K(kind="list", doc="site labels"),
        "spins": _K(kind="list", doc="collinear order: +1 (up) or -1 (down) per site"),
        "directions": _K(kind="list", doc="non-collinear order: a 3-vector per site"),
        "angles": _K(kind="list", doc="non-collinear order: [theta, phi] in degrees per site"),
        "relax": _K(kind="any", default=False, doc="true: relax to the nearest stationary point; \"global\": lowest "
                                                    "of several minimizations"),
    }),
    "interaction": Table("One table per coupling; bonds by neighbour shell or listed.", {
        "type": _K(kind="str", choices=("heisenberg", "dmi", "exchange"), doc="kind of coupling"),
        "shell": _K(kind="int", doc="n-th neighbour shell (found from the lattice)"),
        "bonds": _K(kind="list", doc="explicit bonds [i, j, n1, n2, ...]"),
        "direction": _K(kind="vector", doc="keep only bonds parallel to this direction"),
        "sites": _K(kind="list", doc="keep only bonds between these sites"),
        "J": _K(kind="number", unit=E, doc="exchange, J S_i.S_j (J > 0 antiferromagnetic)"),
        "Jz": _K(kind="number", unit=E, doc="XXZ: diag(J, J, Jz)"),
        "D": _K(kind="number", unit=E, doc="out-of-plane DMI, D nu_ij z.(S_i x S_j)"),
        "Dp": _K(kind="number", unit=E, doc="in-plane DMI (jarosite type)"),
        "frame": _K(kind="str", choices=("crystal", "kitaev"), default="crystal", doc="frame of the exchange tensor"),
        "K": _K(kind="number", unit=E, doc="Kitaev coupling (frame = \"kitaev\")"),
        "Gamma": _K(kind="number", unit=E, doc="Gamma coupling"),
        "Gamma_p": _K(kind="number", unit=E, doc="Gamma' coupling"),
        "theta_z": _K(kind="number", doc="rotation of the Kitaev frame about z (degrees)"),
        **_JXX, **_DIST,
    }, array=True),
    "anisotropy": Table("Single-ion anisotropy K (S.u)^2 (also several [[anisotropy]] tables).", {
        "K": _K(kind="numlist", unit=E, doc="K < 0 easy axis; a number or one per site"),
        "axis": _K(kind="vector", default=[0, 0, 1], doc="the axis u"),
    }),
    "field": Table("Magnetic field (Zeeman energy).", {
        "Bz": _K(kind="numlist", unit=B, doc="-Bz S^z: energy, or a field such as \"2 T\" (with [units] g)"),
        "B": _K(kind="list", unit=B, doc="3-vector field (or one per site)"),
    }),
    "strain": Table("Uniform strain; couplings follow the bond lengths.", {
        "tensor": _K(kind="list", doc="2x2 strain tensor"),
        "uniaxial": _K(kind="number", doc="uniaxial strain along angle"),
        "angle": _K(kind="number", doc="direction of the uniaxial strain (degrees)"),
        "poisson": _K(kind="number", doc="Poisson ratio of the uniaxial strain"),
        "biaxial": _K(kind="number", doc="isotropic strain"),
        "shear": _K(kind="number", doc="shear strain"),
    }),
    "layers": Table("Commensurate multilayer of the monolayer.", {
        "number": _K(kind="int", doc="number of layers"),
        "stacking": _K(kind="str", doc="e.g. \"AA\", \"AB\""),
        "shifts": _K(kind="list", doc="in-plane shift of every layer (instead of stacking)"),
        "interlayer_distance": _K(kind="number", default=1.0, doc="layer spacing (lattice length units)"),
        "sliding": _K(kind="vector", doc="extra shift of the top layer"),
        "spins": _K(kind="list", doc="order of every layer (collinear)"),
        "directions": _K(kind="list", doc="order of every layer (non-collinear)"),
    }),
    "onsite": Table("Quadratic model: on-site energy.", {
        "site": _K(kind="int"), "eps": _K(kind="number", unit=E, doc="on-site energy")}, array=True),
    "hopping": Table("Quadratic model: hoppings [i, j, n1, n2, re, im].", {
        "bonds": _K(kind="list"), "t": _K(kind="number", unit=E, doc="interlayer hopping"), **_DIST}, array=True),
    "pairing": Table("Quadratic model: pairings [i, j, n1, n2, re, im].", {
        "bonds": _K(kind="list"), "Delta": _K(kind="number", unit=E, doc="interlayer pairing"), **_DIST}, array=True),
    "charges": Table("Quadratic model: tracked densities, name = one value per site.", free=True),
    "phonons": Table("Phonons: masses and displacement directions.", {
        "masses": _K(kind="list", doc="one mass per site"),
        "directions": _K(kind="str", default="xyz", doc="displacement components kept"),
        "w0": _K(kind="number", default=1.0, doc="frequency unit of the (b, b^dag) basis"),
        "raman": _K(kind="any", unit=E, doc="Raman spin-phonon coupling h (one value or one per site): breaks time "
                                           "reversal, phonon Chern bands and Hall effect"),
    }),
    "force": Table("Phonons: springs on a shell or listed bonds.", {
        "shell": _K(kind="int"), "bonds": _K(kind="list"), "direction": _K(kind="vector"), "sites": _K(kind="list"),
        "longitudinal": _K(kind="number", doc="spring along the bond"),
        "transverse": _K(kind="number", doc="in-plane spring across the bond"),
        "out_of_plane": _K(kind="number", doc="spring along z"),
        "gruneisen": _K(kind="number", doc="strain: spring ~ (d0/d)^gruneisen"), **_DIST,
    }, array=True),
    "magnetoelastic": Table("Magnon-phonon coupling dS_i^T Lambda u_j.", {
        "bonds": _K(kind="list", doc="[i, j, n1, n2, 9 entries of Lambda]")}, array=True),
    # ---------------------------------------------------------------- calculations
    "units": Table("Physical units (needed for quantities written with units and for SI outputs).", {
        "energy_meV": _K(kind="number", doc="the energy unit of the input, in meV"),
        "length_A": _K(kind="number", doc="the length unit of the lattice, in Angstrom"),
        "layer_spacing_A": _K(kind="number", default=6.5, doc="interlayer spacing for 3D densities, Angstrom"),
        "g": _K(kind="number", default=2.0, doc="g factor for fields written in tesla"),
        "temperature": _K(kind="str", default="code", choices=("code", "K"),
                          doc="\"K\": plain temperatures of [calculation] are in kelvin"),
        "tau_ps": _K(kind="any", default=[10.0], doc="relaxation times of physical.csv, ps"),
        "gradT_K_per_um": _K(kind="number", default=1.0, doc="temperature gradient of physical.csv, K/um"),
        "phonon_sheet_conductance": _K(kind="number", doc="W/K, for the transverse temperature difference"),
    }),
    "calculation": Table("Common settings.", {
        "temperatures": _K(kind="span", default=1.0, unit=T_, doc="a number, a list or {start, stop, num}"),
    }),
    "bulk": Table("Infinite crystal: linear and second-order responses.", {
        "N": _K(kind="any", default=150, doc="k grid N x N, or [N1, N2]"),
        "observables": _K(kind="list", doc="\"heat\", \"spin\" or any charge of [charges] (default: heat and every charge of the model)"),
        "drives": _K(kind="list", default=["gradient"],
                     doc="\"gradient\" (temperature), \"force\", \"zeeman\" (field gradient), \"electric\" (E field; "
                         "needs [charges] charge)"),
        "orders": _K(kind="list", default=[1, 2], doc="orders in the gradient"),
        "transport": _K(kind="bool", default=True, doc="remove magnetization currents (transport coefficients)"),
        "tau1_magnetization": _K(kind="bool", doc="remove the curl of the tau-linear magnetization (default: transport)"),
        "tau": _K(kind="list", default=[], unit=TIME, doc="also sum_n tau^n kappa^(n) at these relaxation times"),
        "force_relaxation": _K(kind="str", default="same", choices=("same", "adiabatic"),
                               doc="force drive: every order relaxes at 1/tau (same) or n/tau (adiabatic)"),
        "ordering": _K(kind="str", default="luttinger", choices=("luttinger", "varshney"), doc="force drive source term"),
        "decompose": _K(kind="bool", default=False, doc="split kappa^(0) by origin"),
        "exact_tau": _K(kind="list", unit=TIME, doc="second order without the tau expansion"),
        "component": _K(kind="str", default="x;yy", doc="component of decompose"),
        "orbital": _K(kind="bool", default=False, doc="orbital angular momentum currents"),
        "heater_harmonics": _K(kind="bool", default=False, doc="harmonics of the heat deposited around a spot"),
    }),
    "ribbon": Table("Strip with edges, a temperature profile across it.", {
        "Ny": _K(kind="int", default=80, doc="cells across"), "Nkx": _K(kind="int", default=160),
        "tau": _K(kind="list", default=[5.0], unit=TIME), "observables": _K(kind="list", default=["heat"]),
        "drives": _K(kind="list", default=["gradient"]),
        "force_relaxation": _K(kind="str", default="same", choices=("same", "adiabatic")),
        "direction": _K(kind="str", default="along", choices=("along", "across")),
        "profile": _K(kind="str", default="linear", choices=("linear", "plateau")),
        "fade": _K(kind="number", default=0.25), "magnetization_centre": _K(kind="any"),
    }),
    "polarization": Table("Polarization of the lowest bands of every sector of a conserved charge (e.g. spin).", {
        "charge": _K(kind="str", doc="a charge of [charges] that commutes with H, e.g. \"sz\""),
        "bands_per_sector": _K(kind="int", default=1, doc="lowest bands of every sector"),
        "N": _K(kind="any", default=60, doc="k grid"),
    }),
    "floquet": Table("Periodic drive (light) by Peierls substitution; every calculation uses the high-frequency "
                     "effective model H_0 + sum [H_m, H_-m]/(m omega).", {
        "omega": _K(kind="number", unit=E, doc="drive frequency (photon energy)"),
        "A0": _K(kind="number", doc="amplitude of the Peierls phase per unit length (electrons: e A0 / hbar; "
                                     "magnons: Aharonov-Casher, g mu_B E0 / (hbar c^2))"),
        "polarization": _K(kind="str", default="left", choices=("left", "right", "linear")),
        "angle": _K(kind="number", default=0.0, doc="linear polarization: angle of A to x (degrees)"),
        "harmonics": _K(kind="int", default=3, doc="harmonics m = 1 .. harmonics kept in H_eff"),
    }),
    "meanfield": Table("Self-consistent Hubbard mean field on the quadratic fermion model (models/meanfield.py); the "
                       "converged model replaces [model] for every calculation table.", {
        "U": _K(kind="number", unit=E, doc="on-site Hubbard U (< 0: s-wave pairing, > 0: magnetism)"),
        "order": _K(kind="str", default="para", choices=("para", "bcs", "ferro", "neel"), doc="seed of the order"),
        "T": _K(kind="number", default=0.0, unit=T_, doc="temperature of the self-consistency"),
        "N": _K(kind="int", default=64, doc="k grid N x N"),
        "filling": _K(kind="number", doc="electrons per cell (default: keep [model] mu)"),
        "mixing": _K(kind="number", default=0.5, doc="linear mixing x <- (1-a) x + a x_out"),
        "tol": _K(kind="number", default=1e-10), "max_iter": _K(kind="int", default=2000),
        "hartree": _K(kind="bool", default=True, doc="false: reduced BCS (Hartree shift absorbed into mu)"),
        "spins": _K(kind="list", doc="[[up, down], ...] orbitals of the Hubbard sites (default [0,1], [2,3], ...)"),
        "pattern": _K(kind="list", doc="neel: sign of every Hubbard site (default +1, -1, ...)"),
        "seed": _K(kind="number", default=0.3, doc="size of the initial symmetry breaking"),
    }),
    "hallbar": Table("Six-terminal Hall bar (multi-terminal Landauer-Buttiker, Hermitian models).", {
        "Nx": _K(kind="int", default=30, doc="device length (cells along a1)"),
        "Ny": _K(kind="int", default=12, doc="device width (cells along a2)"),
        "width": _K(kind="int", default=4, doc="side leads: window width (cells along a1)"),
        "energies": _K(kind="list", default=[0.0, 0.0, 1], doc="[E_min, E_max, points] (fermions: from mu)"),
        "disorder": _K(kind="number", default=0.0, doc="Anderson disorder W in the device"),
        "samples": _K(kind="int", default=1, doc="disorder samples averaged"),
        "seed": _K(kind="int", default=0),
        "eta": _K(kind="number", default=1e-8, doc="imaginary part of the energy"),
    }),
    "transport": Table("Two-terminal Landauer-Buttiker transport along a1 (Hermitian models).", {
        "Ny": _K(kind="int", default=20, doc="cells across the ribbon (along a2)"),
        "Nx": _K(kind="int", default=1, doc="device length in principal layers"),
        "energies": _K(kind="list", default=[-1.0, 1.0, 201], doc="[E_min, E_max, points] (fermions: from mu)"),
        "disorder": _K(kind="number", default=0.0, doc="Anderson disorder W: on-site energies in [-W/2, W/2]"),
        "samples": _K(kind="int", default=1, doc="disorder samples averaged"),
        "seed": _K(kind="int", default=0),
        "charge": _K(kind="str", doc="resolve T by a diagonal charge arriving in the right lead, e.g. \"sz\""),
        "eta": _K(kind="number", default=1e-8, doc="imaginary part of the energy"),
        "andreev": _K(kind="bool", default=False,
                      doc="superconductors: normal metal - superconductor junction, conductance G(eV) in e^2/h"),
        "barrier": _K(kind="number", default=0.0, doc="andreev: tunnel barrier on the last normal layer"),
        "lead_mu": _K(kind="number", doc="andreev: chemical potential of the normal lead (default: the model's)"),
    }),
    "josephson": Table("Josephson junction S | N | S cut along a1 from a superconductor (geometries/josephson.py): "
                       "Andreev levels E_n(phi) and current I(phi) at every temperature of [calculation].", {
        "n_left": _K(kind="int", default=40, doc="cells of the left superconductor along a1 (>> coherence length)"),
        "n_right": _K(kind="int", doc="cells of the right superconductor (default: n_left)"),
        "n_normal": _K(kind="int", default=0, doc="cells of the normal region (no pairing); 0: direct S-S contact"),
        "barrier": _K(kind="number", default=0.0, unit=E,
                      doc="on-site potential U of the normal region (n_normal = 0: of the last left cell)"),
        "Ny": _K(kind="int", default=1, doc="cells across (along a2); 1 for a wire"),
        "phases": _K(kind="list", default=[0.0, 2.0, 81], doc="[phi_min, phi_max, points], phi in units of pi"),
        "levels": _K(kind="int", default=4, doc="lowest non-negative BdG levels reported at every phi"),
        "follow": _K(kind="bool", default=False,
                     doc="follow one Andreev level adiabatically (fixed fermion parity; 4 pi periodic if "
                         "topological); needs a small phase step"),
    }),
    "finite": Table("Spectrum of a finite system (Hermitian models): edge and corner states.", {
        "geometry": _K(kind="str", default="flake", choices=("flake", "ribbon")),
        "Nx": _K(kind="int", default=10, doc="flake: cells along a1"),
        "Ny": _K(kind="int", default=10, doc="cells along a2"),
        "Nkx": _K(kind="int", default=200, doc="ribbon: k points along a1"),
        "charge": _K(kind="str", doc="a diagonal charge of [charges] resolved per state, e.g. \"sz\""),
        "corner_radius": _K(kind="number", doc="flake: corner region radius (default: the largest lattice vector)"),
        "edge_width": _K(kind="number", doc="edge region width (default: half the largest lattice vector)"),
        "corner_threshold": _K(kind="number", default=0.5, doc="corner state: weight near one corner above this"),
    }),
    "pump": Table("Thouless pump: parameters varied over one adiabatic cycle, pumped charge.", {
        "vary": _K(kind="list", doc="[{path = \"onsite.0.eps\", offset, cos, sin}]: x(phi) = offset + cos cos phi + "
                                    "sin sin phi; path: dotted keys and list indices of the input"),
        "steps": _K(kind="int", default=48, doc="phases per cycle"),
        "N": _K(kind="any", default=[60, 1], doc="k grid [N1, N2]"),
        "direction": _K(kind="int", default=0, doc="0: along a1, 1: along a2"),
        "bands": _K(kind="list", doc="band group (default: the filled bands, fermions)"),
        "shift": _K(kind="number", default=0.0, doc="k-grid offset"),
    }),
    "torus": Table("Ribbon closed along y with a sinusoidal temperature.", {
        "Ny": _K(kind="int", default=120), "Nkx": _K(kind="int", default=80),
        "tau": _K(kind="list", default=[0.0, 1.0], unit=TIME), "observables": _K(kind="list", default=["heat"]),
    }),
    "flake": Table("Finite flake with the temperature on every site.", {
        "Nx": _K(kind="int"), "Ny": _K(kind="int", default=20), "tau": _K(kind="number", default=5.0, unit=TIME),
        "gradient_axis": _K(kind="str", default="y", choices=("x", "y")), "alpha": _K(kind="number", default=0.0),
        "relax_order": _K(kind="bool", default=False, doc="relax the classical order site by site (free edges)"),
        "radius": _K(kind="number", doc="cut a disk of this radius"),
    }),
    "heater": Table("Disk heated by a laser spot, solved self-consistently.", {
        "radius": _K(kind="number", default=20.0), "sigma": _K(kind="number"),
        "tau": _K(kind="number", default=1.0, unit=TIME), "alpha": _K(kind="number", default=0.0),
        "local_eq": _K(kind="str", default="weyl", choices=("weyl", "kubo-mori")),
        "phonon_ratio": _K(kind="number", default=1.0), "tau_mm": _K(kind="number", unit=TIME),
        "relax_order": _K(kind="bool", default=False, doc="relax the classical order site by site (free edges)"),
        "Nx": _K(kind="int"), "Ny": _K(kind="int"),
    }),
    "light": Table("DC photocurrents and absorption.", {
        "omega": _K(kind="span", unit=E, doc="photon energy: number, list or {start, stop, num}; e.g. \"1.2 THz\""),
        "polarization": _K(kind="list", default=["x"], doc="\"x\", \"y\", \"sigma+\", \"sigma-\""),
        "gamma": _K(kind="number", default=0.05, unit=E, doc="damping"),
        "gamma2": _K(kind="number", unit=E, doc="damping of the second-order density matrix (default gamma)"),
        "coupling": _K(kind="str", default="ac", choices=("ac", "zeeman_z", "striction")),
        "g": _K(kind="list", doc="zeeman_z: g factor per site"), "striction": _K(kind="list"),
        "observables": _K(kind="list", default=["spin"]), "N": _K(kind="any", default=120),
    }),
    "experiment": Table("Virtual experiments: type and its parameters (lab units in the key names).", {}, array=True),
    "output": Table("Where results go.", {
        "folder": _K(kind="str", doc="output folder (default results/<input name>)"),
        "plots": _K(kind="bool", default=True, doc="write figures"),
    }),
}

# ---------------------------------------------------------------- virtual experiments
_S = lambda dim, f, d="", default=None: Key(kind="any", si=(dim, f), doc=d, default=default)
_EXP_COMMON = {"type": Key(kind="str"), "N": Key(kind="int", doc="k grid")}
EXPERIMENTS = {
    "neutron": {"path": Key(kind="list"), "labels": Key(kind="list"), "omega": Key(kind="span", doc="energy units"),
                "T": _S("temperature", 1.0, "K", 0.0), "fwhm": Key(kind="number", default=0.05), "ion": Key(kind="str"),
                "n": Key(kind="int", default=120)},
    "nv": {"heights_nm": _S("length", 1e-9), "frequencies_GHz": _S("frequency", 1e9), "B_T": _S("field", 1.0),
           "T": _S("temperature", 1.0, "K", 10.0), "linewidth": Key(kind="number", default=0.01),
           "nq": Key(kind="int", default=300), "ntheta": Key(kind="int", default=12)},
    "edge": {"T": _S("temperature", 1.0, "K"), "tau_ps": _S("time", 1e-12, "", 10.0),
             "width_um": _S("length", 1e-6, "", 20.0), "lambda_um": _S("length", 1e-6, "", 1.0),
             "gradT_K_per_mm": Key(kind="number", default=1.0), "length_mm": _S("length", 1e-3), "pt": Key(kind="any")},
    "lockin": {"T": _S("temperature", 1.0, "K", 30.0), "tau_ps": _S("time", 1e-12, "", 10.0),
               "angles": Key(kind="span"), "current_uA": _S("current", 1e-6, "", 20.0),
               "frequency_Hz": _S("frequency", 1.0, "", 13.0), "heat_capacity": Key(kind="number", default=1.5e5),
               "heater_ohm": Key(kind="number", default=100.0), "kappa_phonon": Key(kind="number", default=1.0),
               "length_um": _S("length", 1e-6, "", 200.0), "width_um": _S("length", 1e-6, "", 40.0),
               "thickness_nm": _S("length", 1e-9, "", 50.0), "nx": Key(kind="int"), "ny": Key(kind="int")},
    "nonlocal": {"T": _S("temperature", 1.0, "K", 150.0), "tau_s": _S("time", 1.0, "", 1e-13),
                 "alpha_G": Key(kind="number", default=1e-3), "distances_um": _S("length", 1e-6),
                 "film_nm": _S("length", 1e-9, "", 200.0), "kappa": Key(kind="number", default=7.0),
                 "lambda_m_um": _S("length", 1e-6, "", 2.0), "pt": Key(kind="any")},
    "spin_seebeck": {"T": _S("temperature", 1.0, "K"), "tau_s": _S("time", 1.0, "", 1e-13),
                     "film_um": _S("length", 1e-6, "", 1.0), "lambda_m_um": _S("length", 1e-6, "", 2.0),
                     "pt": Key(kind="any")},
    "photodetector": {"omega": Key(kind="span"), "T": _S("temperature", 1.0, "K", 10.0),
                      "E0_V_per_m": Key(kind="number", default=1e6), "coupling": Key(kind="str", default="ac"),
                      "dipole": Key(kind="number"), "gamma": Key(kind="number", default=0.05),
                      "pol_angle": Key(kind="number", default=0.0),
                      "pt_length_mm": _S("length", 1e-3, "", 1.0)},
}
PT_KEYS = {"theta_SH": Key(kind="number"), "thickness_nm": _S("length", 1e-9), "width_nm": _S("length", 1e-9),
           "sigma_c": Key(kind="number"), "lambda_e_nm": _S("length", 1e-9), "G_s_over_chi": Key(kind="number"),
           "g_s": Key(kind="number"), "length_mm": _S("length", 1e-3)}
# one name per concept: `tau` (with a unit) is accepted by every experiment and stored under the key it reads
_EXP_TAU = {t: next((k for k in keys if k.startswith("tau_")), None) for t, keys in EXPERIMENTS.items()}

# deprecated names: (table, old) -> new
DEPRECATED = {("bulk", "relaxation"): "force_relaxation", ("ribbon", "relaxation"): "force_relaxation",
              ("bulk", "heater"): "heater_harmonics",
              ("flake", "relaxed"): "relax_order", ("heater", "relaxed"): "relax_order"}


def suggest(key, known):
    m = difflib.get_close_matches(key, sorted(known), n=1, cutoff=0.6)
    if not m:                                          # case slips (bz -> Bz) fall below the ratio cutoff
        m = [k for k in known if k.lower() == key.lower()]
    return f" (did you mean '{m[0]}'?)" if m else ""


# ---------------------------------------------------------------- reference page
def _fmt_default(k):
    if k.default is None:
        return ""
    return "`" + (repr(k.default).replace("'", '"') if not isinstance(k.default, bool) else str(k.default).lower()) + "`"


def _fmt_unit(k):
    if k.unit:
        return {"energy": "energy (`\"meV\"`, `\"K\"`, `\"THz\"`)", "temperature": "temperature (`\"K\"`)",
                "time": "time (`\"ps\"`)", "field": "field (`\"T\"`) or energy"}[k.unit]
    if k.si:
        return f"{k.si[0]}"
    return ""


def _rows(keys):
    out = ["| key | type | default | unit | meaning |", "|---|---|---|---|---|"]
    for n, k in keys.items():
        doc = k.doc
        if k.choices:
            doc = (doc.rstrip(".") + ". " if doc else "") + f"One of {', '.join(f'`{c}`' for c in k.choices)}."
        out.append(f"| `{n}` | {k.kind} | {_fmt_default(k)} | {_fmt_unit(k)} | {doc} |")
    return out


def reference_markdown():
    """The reference of the input file, generated from this module (docs/input_reference.md)."""
    L = ["# Input file reference", "",
         "Generated from `src/qinetic/inputs/schema.py` (`qkt schema`); do not edit by hand.", "",
         "Plain numbers are in code units: energies in the unit of the input, `k_B = hbar = 1`. Quantities may also "
         "be written with a unit, e.g. `J = \"2.5 meV\"`, `temperatures = [\"10 K\", \"20 K\"]`, `tau = [\"10 ps\"]`, "
         "`Bz = \"2 T\"`; this needs `[units] energy_meV` (and `g` for fields, default 2). Unknown keys are reported "
         "with a suggestion.", ""]
    for name, t in TABLES.items():
        L += [f"## `[{'[' if t.array else ''}{name}{']' if t.array else ''}]`", "", t.doc, ""]
        if t.free:
            L += ["Any key name: one value per site.", ""]
        elif t.keys:
            L += _rows(t.keys) + [""]
    L += ["## Virtual experiments (`[[experiment]]` by `type`)", "",
          "Common keys: `type`, `N` (k grid). The plain numbers are in the unit named in the key (`tau_ps` in ps, "
          "`width_um` in micrometres, `T` in kelvin); any of them may be written with a unit instead "
          "(`width_um = \"0.03 mm\"`). `tau = \"200 fs\"` is accepted by every type that has a relaxation time.", ""]
    for typ, keys in EXPERIMENTS.items():
        L += [f"### `{typ}`", ""] + _rows(keys) + [""]
    L += ["### `pt` (metal contact, inside an experiment table)", ""] + _rows(PT_KEYS) + [""]
    return "\n".join(L)
