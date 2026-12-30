"""Simple tour-based travel demand model: highly performant, easy to estimate and calibrate."""

from importlib.metadata import version as _version

from simpletour import estimation, synthesis
from simpletour._checks import check_model
from simpletour._data.settings import Measure, Period, Settings
from simpletour._data.skims import SkimStore
from simpletour._model import DemandModel, read_person_types
from simpletour._scenarios import compare
from simpletour._views import (
    choice_tree,
    departure_shares,
    departure_terms,
    distance_decay,
    model_diagram,
    values_of_time,
)
from simpletour._welfare import consumer_surplus
from simpletour.visitors import VisitorModel

__all__ = [
    "DemandModel",
    "Measure",
    "Period",
    "Settings",
    "SkimStore",
    "VisitorModel",
    "check_model",
    "choice_tree",
    "compare",
    "consumer_surplus",
    "departure_shares",
    "departure_terms",
    "distance_decay",
    "estimation",
    "model_diagram",
    "read_person_types",
    "synthesis",
    "values_of_time",
]
__version__ = _version("simpletour")  # set in meson.build
