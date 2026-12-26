"""qinetic: quantum kinetic theory of magnon heat, spin and light responses in collinear and non-collinear magnets.

Layout (one-way dependencies):  inputs -> models -> engines -> geometries / analysis -> exporters;  cli orchestrates.
    models      builders that return a QuadraticModel (spins -> magnons; quadratic bosons and fermions next)
    engines     the quantum kinetic equation (kinetic) and the physical coefficients (responses)
    geometries  ribbons, tori, flakes and local heating
    analysis    decompositions, edges, harmonics, units, other works
    inputs      TOML input files
    exporters   tables and figures
The flat names of earlier versions (qinetic.engine, qinetic.realspace, qinetic.config, ...) still work.
"""
from .models import QuadraticModel, Species
from .models.lattice import Lattice
from .models.spins.collinear import Interaction, build_model, kane_mele_nu
from .engines.kinetic import QKTGrid
from .engines import responses
from .geometries import realspace, heater
from .inputs import config
from . import analysis
from .analysis import literature
from .models.spins import noncollinear

__version__ = "0.5.0"
__all__ = ["Lattice", "QuadraticModel", "Species", "Interaction", "build_model", "kane_mele_nu", "QKTGrid", "responses",
           "realspace", "heater", "config", "analysis", "literature", "noncollinear"]
