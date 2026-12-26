"""The mode of the tours, with the hour terms held."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from simpletour.estimation._spec import EstimationData
    from simpletour.estimation._survey import Survey


def mode_choice(survey: Survey) -> EstimationData:
    """The nested logit over the mode table's tree of the tours with an observed destination and mode, all purposes

    Its places are the level-of-service terms, constants, person terms and scales of `departure_mode.yml`. Where
    `time_scale` moves, the hour terms of the purpose move with it.
    """
    raise NotImplementedError
