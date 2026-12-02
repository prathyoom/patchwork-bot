"""Backward-compatible catalogue import; use :mod:`patchwork.catalog`."""

from patchwork.catalog import PATCHES
from patchwork.state import Patch

__all__ = ["PATCHES", "Patch"]
