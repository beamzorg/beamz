"""Preserve beamz._cuda imports without sharing files with legacy wheels."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("beamz_cuda._cuda")
