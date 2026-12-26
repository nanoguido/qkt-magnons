"""Compatibility alias: qinetic.lswt is qinetic.models.spins.collinear (layout of version 0.5)."""
import sys
from .models.spins import collinear as _module

sys.modules[__name__] = _module
