"""Estimation of the model's coefficients from a survey, on the data that the engine itself computes.

A `Survey` is a population with observed choices. A data function per step returns its `EstimationData`, a `Spec`
says which keys of the coefficient file are free, and `estimate` runs Biogeme. Only `estimate`,
`estimate_usual_location`, `check_likelihood`, `to_biogeme` and the betas of `Spec` (`free`, `beta`, `hours` and
`survey_term`) need Biogeme: the survey and the data functions run without it.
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
from simpletour.estimation._out_of_home import (
    out_of_home_departure,
    out_of_home_destination,
    out_of_home_mode,
    out_of_home_number,
    out_of_home_purposes,
    out_of_home_targets,
)
from simpletour.estimation._spec import (
    EstimationData,
    HourBasis,
    Result,
    Spec,
    check_likelihood,
    estimate,
    piecewise_constant,
    piecewise_linear,
    to_biogeme,
)
from simpletour.estimation._survey import Survey
from simpletour.estimation._tour_frequency import tour_frequency
from simpletour.estimation._visitors import visitor_survey, visitor_tours
from simpletour.estimation._work_from_home import work_from_home

__all__ = [
    "EstimationData",
    "HourBasis",
    "Result",
    "Spec",
    "Survey",
    "car_ownership",
    "check_likelihood",
    "departure_time",
    "estimate",
    "estimate_usual_location",
    "mode_choice",
    "out_of_home_departure",
    "out_of_home_destination",
    "out_of_home_mode",
    "out_of_home_number",
    "out_of_home_purposes",
    "out_of_home_targets",
    "piecewise_constant",
    "piecewise_linear",
    "school_location",
    "to_biogeme",
    "tour_destination",
    "tour_frequency",
    "visitor_survey",
    "visitor_tours",
    "work_from_home",
    "work_location",
]
