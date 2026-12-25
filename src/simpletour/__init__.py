"""Simple tour-based travel demand model: highly performant, easy to estimate and calibrate."""

from importlib.metadata import version as _version

from simpletour._checks import check_model
from simpletour._data.skims import SkimStore
from simpletour._model import DemandModel, read_person_types
from simpletour._terms import MODES, PERSON_TYPES
from simpletour._views import choice_tree, departure_surface, distance_decay, model_diagram, values_of_time
from simpletour._welfare import consumer_surplus

__all__ = [
    "MODES",
    "PERSON_TYPES",
    "DemandModel",
    "SkimStore",
    "check_model",
    "choice_tree",
    "consumer_surplus",
    "departure_surface",
    "distance_decay",
    "model_diagram",
    "read_person_types",
    "values_of_time",
]
__version__ = _version("simpletour")  # set in meson.build
