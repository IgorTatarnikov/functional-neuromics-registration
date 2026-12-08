"""Proposers: each turns bound features into ranked Hits (ranked within the
proposer only)."""

from .base import Hit, Proposer, edge_flags
from .cellfft import CellFFT
from .patchncc import PatchNCC
