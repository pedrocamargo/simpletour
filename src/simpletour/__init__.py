"""Simple tour-based travel demand model: highly performant, easy to estimate and calibrate."""

from importlib.metadata import version as _version

from simpletour._data.skims import SkimStore
from simpletour._diagram import choice_tree
from simpletour._model import DemandModel, read_person_types
from simpletour._terms import MODES, PERSON_TYPES

__all__ = ["MODES", "PERSON_TYPES", "DemandModel", "SkimStore", "choice_tree", "read_person_types"]
__version__ = _version("simpletour")  # set in meson.build
