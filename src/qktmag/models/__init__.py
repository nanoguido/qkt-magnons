"""Model builders: every builder returns a QuadraticModel (model.py).  Spins -> magnons (spins/); quadratic
bosons and fermions, phonons: next versions."""
from .model import QuadraticModel, Species

__all__ = ["QuadraticModel", "Species"]
