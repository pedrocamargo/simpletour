"""The departure hours of a purpose's tours, given their observed modes."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from simpletour.estimation._spec import EstimationData
    from simpletour.estimation._survey import Survey


def departure_time(survey: Survey, purpose: str) -> EstimationData:
    """The choice among the 300 hour pairs of the purpose's tours with an observed mode and hours

    The hour terms of `departure_mode.yml` are its places, `departure.<purpose>.out_hour`, `.ret_hour` and `.duration`;
    `Spec.hours` puts them on bases.
    """
    raise NotImplementedError
