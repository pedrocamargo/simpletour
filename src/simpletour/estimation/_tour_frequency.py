"""The number of tours of a purpose of each person."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from simpletour.estimation._spec import EstimationData
    from simpletour.estimation._survey import Survey


def tour_frequency(survey: Survey, purpose: str) -> EstimationData:
    """The purpose's chain of binary logits, one row per person and instance, with the places of `tour_frequency.yml`"""
    raise NotImplementedError
