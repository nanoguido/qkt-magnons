"""Compatibility alias: qktmag.lattice is qktmag.models.lattice (layout of version 0.5)."""
import sys
from .models import lattice as _module

sys.modules[__name__] = _module
