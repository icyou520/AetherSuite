"""Remesher: one-click, diagnosis-driven remeshing for broken 3D models."""

from .config import Settings
from .pipeline import remesh_file, remesh_mesh

__version__ = "0.6.0"
__all__ = ["Settings", "remesh_file", "remesh_mesh", "__version__"]
