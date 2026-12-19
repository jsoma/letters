"""Lexicon — Semantic Name Explorer package."""

from name_explorer.angles import expand_angles
from name_explorer.availability import AvailabilityChecker, check_availability, normalize_package_name
from name_explorer.embedder import Embedder, OnnxEmbedder
from name_explorer.engine import LexiconEngine

__all__ = [
    "AvailabilityChecker",
    "Embedder",
    "LexiconEngine",
    "OnnxEmbedder",
    "check_availability",
    "expand_angles",
    "normalize_package_name",
]
