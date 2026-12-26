"""Compatibility alias: qinetic.config is qinetic.inputs.config (layout of version 0.5)."""
import sys
from .inputs import config as _module

sys.modules[__name__] = _module
