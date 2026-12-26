"""The cars of each household."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from simpletour.estimation._spec import EstimationData
    from simpletour.estimation._survey import Survey


def car_ownership(survey: Survey) -> EstimationData:
    """One row per household over 0, 1, 2 and 3+ cars, with the places of `car_ownership.yml`"""
    raise NotImplementedError
