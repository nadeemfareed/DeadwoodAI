"""DeadwoodAI: automated deadwood segmentation and geospatial analysis."""

from __future__ import annotations

try:
    from importlib.metadata import PackageNotFoundError, version
except ImportError:  # pragma: no cover
    from importlib_metadata import PackageNotFoundError, version

try:
    __version__ = version("deadwoodai")
except PackageNotFoundError:
    # Source-tree fallback. Keep synchronized with pyproject.toml.
    __version__ = "0.2.0"

__all__ = ["__version__"]
