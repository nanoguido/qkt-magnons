"""Compatibility alias: qinetic.noncollinear is qinetic.models.spins.noncollinear (layout of version 0.5)."""
import sys
from .models.spins import noncollinear as _module

sys.modules[__name__] = _module
