"""Tour destinations and the usual work and school locations: one grouped choice over zones."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from simpletour.estimation._spec import EstimationData
    from simpletour.estimation._survey import Survey


def tour_destination(survey: Survey, purpose: str, alternatives: int | None = None) -> EstimationData:
    """The destinations of the purpose's tours, with the places of `tour_destination.yml`

    Parameters
    ----------
    survey : Survey
        The observed tours.
    purpose : str
        A purpose without a usual location.
    alternatives : int, optional
        None takes every zone; k takes the chosen zone and k draws with replacement from the model's probabilities, with
        the correction of the sampling.
    """
    raise NotImplementedError


def work_location(survey: Survey, alternatives: int | None = None) -> EstimationData:
    """The usual work zones of the workers with a `work_zone_id`, with the places of `work_location.yml`

    `alternatives` as in `tour_destination`.
    """
    raise NotImplementedError


def school_location(survey: Survey, level: str, alternatives: int | None = None) -> EstimationData:
    """The usual school zones of the students of the level with a `school_zone_id`, `school_location.yml`

    `alternatives` as in `tour_destination`.
    """
    raise NotImplementedError
