"""Estimation of the model's coefficients from a survey, on the data that the engine itself computes.

A `Survey` is a population with observed choices. A data function per step returns its `EstimationData`, a `Spec`
says which places of the coefficient file are free, and `estimate` runs Biogeme. Only `estimate`,
`estimate_usual_location`, `check`, `biogeme` and the betas of `Spec` (`free`, `beta` and `hours`) need Biogeme: the
survey and the data functions run without it.
"""

from simpletour.estimation._car_ownership import car_ownership
from simpletour.estimation._departure_time import departure_time
from simpletour.estimation._destination import (
    estimate_usual_location,
    school_location,
    tour_destination,
    work_location,
)
from simpletour.estimation._mode_choice import mode_choice
from simpletour.estimation._spec import EstimationData, Result, Spec, biogeme, check, estimate, hats, steps
from simpletour.estimation._survey import Survey
from simpletour.estimation._tour_frequency import tour_frequency

__all__ = [
    "EstimationData",
    "Result",
    "Spec",
    "Survey",
    "biogeme",
    "car_ownership",
    "check",
    "departure_time",
    "estimate",
    "estimate_usual_location",
    "hats",
    "mode_choice",
    "school_location",
    "steps",
    "tour_destination",
    "tour_frequency",
    "work_location",
]
