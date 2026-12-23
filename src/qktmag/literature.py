"""Compatibility alias: qktmag.literature is qktmag.analysis.literature (layout of version 0.5)."""
import sys
from .analysis import literature as _module

sys.modules[__name__] = _module
