"""Simple tour-based travel demand model: highly performant, easy to estimate and calibrate."""

from importlib.metadata import version as _version

from simpletour._checks import check_model
from simpletour._data.skims import SkimStore
from simpletour._model import DemandModel, read_person_types
from simpletour._synthesis import SyntheticPopulation, synthesise_population
from simpletour._terms import MODES, PERSON_TYPES
from simpletour._views import choice_tree, departure_surface, distance_decay, model_diagram, values_of_time

__all__ = [
    "MODES",
    "PERSON_TYPES",
    "DemandModel",
    "SkimStore",
    "SyntheticPopulation",
    "check_model",
    "choice_tree",
    "departure_surface",
    "distance_decay",
    "model_diagram",
    "read_person_types",
    "synthesise_population",
    "values_of_time",
]
__version__ = _version("simpletour")  # set in meson.build
