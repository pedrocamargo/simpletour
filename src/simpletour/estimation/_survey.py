"""A survey as a population with observed choices, and the context that the steps run on."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from simpletour._context import ModelContext
    from simpletour._data.containers import Tours
    from simpletour._model import DemandModel


class Survey:
    """A household travel survey in the layout of the model's population and tours.

    The survey must hold every person of its households. The model's current coefficients are read by every data
    function: the survey keeps the model, not a copy of them.

    Parameters
    ----------
    model : DemandModel
        A model with skims.
    households : str or Path
        Parquet or CSV in the population layout: `household_id`, `home_zone_id`, `income`, the observed `cars`, any
        column that a coefficient file names, and optionally `weight`.
    persons : str or Path
        `person_id` or `PNUM`, `household_id`, `age`, `worker`, `student`, `industry` and any named column; optionally
        `work_zone_id`, `school_zone_id`, `works_from_home` (-1 or null: unknown) and `weight`.
    tours : str or Path
        `person_id`, `purpose`, `destination_id`, `mode`, `out_clock_hour` and `ret_clock_hour`, as in tours.parquet,
        with -1 or null for unknown; optionally `instance` and `weight`.

    Attributes
    ----------
    model : DemandModel
    tours : Tours
        The observed tours, sorted by person, purpose and instance: `person_index`, `household_index`, `purpose`,
        `instance`, `origin`, `destination` (-1 unknown), `mode` (the row in the mode table, -1 unknown), `out_hour` and
        `ret_hour` (from `day_start`, -1 unknown).
    weights : dict of str to np.ndarray
        float64 `households`, `persons` and `tours`, in the order of the population and of `tours`; 1 by default.
    """

    model: DemandModel
    tours: Tours
    weights: dict[str, np.ndarray]

    def __init__(self, model: DemandModel, households: str | Path, persons: str | Path, tours: str | Path) -> None:
        raise NotImplementedError

    def context(self, expected_usual: bool = False) -> ModelContext:
        """A new context for the steps, with the survey's population and the model's current coefficients

        It holds the model's settings, land use, skims, stations, fare zones and shadow prices, and the observed `cars`
        with their `segment`. `work_zone` and `school_zone` are the observed zone indices, -1 where unknown, and
        `wfh_tier` is 0 except for an observed full-time home worker.

        Parameters
        ----------
        expected_usual : bool, default False
            For car ownership and tour frequency, where every worker and student gets the expected logsum over the
            location model's probabilities: `work_zone` and `school_zone` then hold the home zone as a placeholder (an
            observed full-time home worker keeps `location.HOME`), and `usual_logsum` holds the expected logsums,
            float32 (persons with a zone, car sufficiencies).
        """
        raise NotImplementedError
