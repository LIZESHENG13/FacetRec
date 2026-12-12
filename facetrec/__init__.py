"""FacetRec for sequential recommendation."""

from .encoder import build_history_encoder
from .model import FacetRec

__all__ = ["FacetRec", "build_history_encoder"]
