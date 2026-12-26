"""A survey as a population with observed choices, and the context that the steps run on."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype

from simpletour import _terms as terms
from simpletour._context import ModelContext
from simpletour._data.containers import Tours
from simpletour._data.landuse import read_table
from simpletour._data.population import Population
from simpletour._steps import destination, location, logsums

if TYPE_CHECKING:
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
        `work_zone_id`, `school_zone_id`, `works_from_home` (-1 or null: unknown), `commutes_today` (0 for a hybrid
        worker at home on the day; 1 or null otherwise), `free_parking` (1 parks free at work, 0 pays; -1 or null: drawn
        as in a run) and `weight`.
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
        own = model._context
        self.model = model
        population = Population.read(Path(households), Path(persons), own.landuse, own.settings)
        self._population = population
        # The observed usual locations. Only workers and students have them.
        n, columns = len(population.person_id), population.person_columns
        unknown = np.full(n, np.nan)
        self._home_worker = (population.worker > 0) & (columns.get("works_from_home", unknown) == 1)
        self._commutes_today = columns.get("commutes_today", unknown) != 0
        self._zones = {}
        for usual, has in (("work", population.worker > 0), ("school", population.student > 0)):
            ids = columns.get(f"{usual}_zone_id", unknown)
            zones = _zone_index(own.landuse.zone_ids, ids, f"{Path(persons).name}: unknown {usual}_zone_id")
            self._zones[usual] = np.where(has, zones, -1).astype(np.int32)
        self.tours, tour_weights = self._read_tours(Path(tours))
        hh_weights = population.hh_columns.get("weight", np.ones(len(population.household_id)))
        self.weights = {
            "households": np.nan_to_num(hh_weights, nan=1.0),
            "persons": np.nan_to_num(columns.get("weight", np.ones(n)), nan=1.0),
            "tours": tour_weights,
        }

    def _read_tours(self, path: Path) -> tuple[Tours, np.ndarray]:
        """The observed tours in the order of the engine's, and their weights"""
        own, population, where = self.model._context, self._population, path.name
        settings, modes = own.settings, own.settings._mode_table
        table = read_table(path, ("person_id",), "tours")
        for column in ("purpose", "destination_id", "mode", "out_clock_hour", "ret_clock_hour"):
            if column not in table:
                raise ValueError(f"{where}: missing column {column!r}")

        person = pd.Index(population.person_id).get_indexer(table.person_id)
        if (person < 0).any():
            raise ValueError(f"{where}: unknown person_id {table.person_id[person < 0].iloc[0]}")
        purpose = _rows(table["purpose"], settings.purposes, np.arange(len(settings.purposes)), where)
        if (purpose < 0).any():
            raise ValueError(f"{where}: every tour needs a purpose")
        mode = _rows(table["mode"], modes.names, modes.code, where)
        destinations = table.destination_id.to_numpy(np.float64, na_value=np.nan)
        destinations = _zone_index(own.landuse.zone_ids, destinations, f"{where}: unknown destination_id")
        hours = []
        for column in ("out_clock_hour", "ret_clock_hour"):
            clock = table[column].to_numpy(np.float64, na_value=-1)
            clock = np.where(np.isnan(clock), -1, clock)
            if (bad := ~np.isin(clock, np.arange(-1, terms.HOURS))).any():
                raise ValueError(f"{where}: {column} must be a clock hour or -1, got {clock[bad][0]:g}")
            hours.append(np.where(clock < 0, -1, (clock - settings.day_start) % terms.HOURS))
        if "instance" in table:
            instance = table.instance.to_numpy()
        else:  # in file order
            instance = pd.DataFrame({"person": person, "purpose": purpose}).groupby(["person", "purpose"]).cumcount()
            instance = instance.to_numpy() + 1

        order = np.lexsort((instance, purpose, person))
        tours = Tours.empty(len(order))
        tours.person_index[:] = person[order]
        tours.household_index[:] = population.household_index[tours.person_index]
        tours.purpose[:] = purpose[order]
        tours.instance[:] = instance[order]
        tours.origin[:] = population.home_zone[tours.household_index]
        tours.destination[:] = destinations[order]
        tours.mode[:] = mode[order]
        tours.out_hour[:], tours.ret_hour[:] = (hour[order] for hour in hours)
        code = settings._purpose_codes[tours.purpose]
        tours.tour_id[:] = population.person_id[tours.person_index] * 100 + code * 10 + tours.instance
        weights = table["weight"].to_numpy(np.float64, na_value=1) if "weight" in table else np.ones(len(table))
        return tours, np.nan_to_num(weights, nan=1.0)[order]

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
        self.model._ready()
        own, population = self.model._context, self._population
        ctx = ModelContext(
            own.settings,
            own.coefficients,
            own.landuse,
            population,
            own.skims,
            own.stations,
            own.centroid_ids,
            own.zone_fares,
        )
        ctx.shadow_prices = dict(own.shadow_prices)
        ctx.cars = population.cars_synthetic.copy()
        ctx.segment = population.car_sufficiency(ctx.cars)
        ctx.wfh_tier = np.where(self._home_worker, location.FULL_TIME, location.COMMUTE).astype(np.int8)
        ctx.work_zone = np.where(self._home_worker, location.HOME, self._zones["work"]).astype(np.int32)
        ctx.school_zone = self._zones["school"].copy()
        if expected_usual:
            for usual in ctx.settings.usual_location:
                if usual:
                    _expect_usual(ctx, usual)
        return ctx


# Put every worker (or student) who goes out at their home zone, and keep the expected logsum of the location model in
# place of that at the zone, for each car sufficiency
def _expect_usual(ctx: ModelContext, usual: str) -> None:
    population = ctx.population
    choice = (location.work_choice if usual == "work" else location.school_choice)(ctx)
    zone = ctx.work_zone if usual == "work" else ctx.school_zone
    goes = zone[choice.persons] != location.HOME
    persons, kind = choice.persons[goes], choice.kind[goes]
    origin = population.home_zone[population.household_index[persons]]
    zone[persons] = origin
    purpose = ctx.settings.usual_location.index(usual)
    logsums.need(ctx, purpose)
    base = choice.base + ctx.shadow_prices.get(usual, 0.0)
    table = np.empty((persons.size, terms.N_SEGMENTS), np.float32)
    for sufficiency in range(terms.N_SEGMENTS):
        segment = ctx.person_segment(np.full(len(population.household_id), sufficiency, np.int8), persons)
        grouped = destination.GroupedChoice(
            ctx,
            destination.distance_terms(ctx),
            origin=origin,
            kind=kind,
            segment=segment,
            purpose_of_kind=np.full(len(base), purpose),
            coefficients=choice.coefficients,
        )
        table[:, sufficiency] = grouped.mean_logsums(base)
    ctx.usual_logsum[usual] = table


def _zone_index(zone_ids: np.ndarray, ids: np.ndarray, message: str) -> np.ndarray:
    """The zone index of each id, int32; -1 for the id -1 and for null"""
    ids = np.where(np.isnan(ids), -1, ids)
    index = pd.Index(zone_ids).get_indexer(ids).astype(np.int32)
    if (bad := (index < 0) & (ids != -1)).any():
        raise ValueError(f"{message} {ids[bad][0]:g}")
    return index


def _rows(values: pd.Series, names: tuple[str, ...], codes: np.ndarray, where: str) -> np.ndarray:
    """The row of each value, which is a name or the output's code; -1 for -1 and for null"""
    unknown = (values.isna() | values.isin([-1, "-1"])).to_numpy(bool)
    rows = pd.Index(codes if is_numeric_dtype(values) else names).get_indexer(values)
    if (bad := (rows < 0) & ~unknown).any():
        raise ValueError(f"{where}: unknown {values.name} {values[bad].iloc[0]!r}")
    return np.where(unknown, -1, rows)
