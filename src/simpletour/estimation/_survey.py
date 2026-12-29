"""A survey as a population with observed choices, and the context that the steps run on."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from simpletour import _terms as terms
from simpletour._context import ModelContext
from simpletour._data.containers import Tours
from simpletour._data.landuse import read_table
from simpletour._data.population import Population
from simpletour._steps import destination, location, logsums
from simpletour.estimation import _out_of_home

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
    households : pd.DataFrame, str or Path
        A table, or Parquet or CSV, in the population layout: `household_id`, `home_zone_id`, `income`, the observed
        `cars`, any column that a coefficient file names, and optionally `weight`.
    persons : pd.DataFrame, str or Path
        `person_id` or `PNUM`, `household_id`, `age`, `worker`, `student`, `industry` and any named column; optionally
        `work_zone_id`, `school_zone_id`, `works_from_home` (-1 or null: unknown), `wfh_tier` (with hybrid tiers, for
        `work_from_home`, and for who works from home full time without `works_from_home`), `commutes_today` (0 for a
        hybrid worker at home on the day; 1 or null otherwise), `free_parking` (1 parks free at work, 0 pays; -1 or
        null: drawn as in a run) and `weight`.
    tours : pd.DataFrame, str or Path
        `person_id`, `purpose` and `mode` (names), `destination_id`, `out_hour` and `ret_hour` (clock hours), as in
        `model.tours`, with null (or -1 for the numbers) for unknown; optionally `instance` and `weight`.
    trips : pd.DataFrame, str or Path, optional
        For the out-of-home tours, the trips of the persons, each person's rows in travel order: `person_id`,
        `destination_id`, `dest_purpose` (a purpose, `home` or null), `mode` and `hour`, the clock hour of departure,
        with null (or -1 for the numbers) for unknown.

    Attributes
    ----------
    model : DemandModel
    weights : dict of str to np.ndarray
        float64 `households`, `persons` and `tours`, in the order of the population and of `tours`; 1 by default.
    """

    model: DemandModel
    weights: dict[str, np.ndarray]

    def __init__(
        self,
        model: DemandModel,
        households: pd.DataFrame | str | Path,
        persons: pd.DataFrame | str | Path,
        tours: pd.DataFrame | str | Path,
        trips: pd.DataFrame | str | Path | None = None,
    ) -> None:
        own = model._context
        self.model = model
        households, persons, tours = (
            t if isinstance(t, pd.DataFrame) else Path(t) for t in (households, persons, tours)
        )
        population = Population.read(households, persons, own.landuse, own.settings)
        self._population = population
        # The observed usual locations. Only workers and students have them.
        n, columns = len(population.person_id), population.person_columns
        unknown = np.full(n, np.nan)
        home = columns.get("works_from_home")
        if home is None:  # with hybrid tiers, wfh_tier says it too
            hybrid = own.coefficients.work_location["work_from_home"]["hybrid"]
            home = columns.get("wfh_tier", unknown) if hybrid else unknown
        self._home_worker = (population.worker > 0) & (home == location.FULL_TIME)
        self._commutes_today = columns.get("commutes_today", unknown) != 0
        self._zones = {}
        where = getattr(persons, "name", "persons")
        for usual, has in (("work", population.worker > 0), ("school", population.student > 0)):
            ids = columns.get(f"{usual}_zone_id", unknown)
            zones = _zone_index(own.landuse.zone_ids, ids, f"{where}: unknown {usual}_zone_id")
            self._zones[usual] = np.where(has, zones, -1).astype(np.int32)
        self._tours, tour_weights, self._tour_columns = self._read_tours(tours)
        if trips is not None and not isinstance(trips, pd.DataFrame):
            trips = Path(trips)
        self._trips = None if trips is None else self._read_trips(trips)
        hh_weights = population.hh_columns.get("weight", np.ones(len(population.household_id)))
        self.weights = {
            "households": np.nan_to_num(hh_weights, nan=1.0),
            "persons": np.nan_to_num(columns.get("weight", np.ones(n)), nan=1.0),
            "tours": tour_weights,
        }

    @property
    def tours(self) -> pd.DataFrame:
        """The observed tours, sorted by person, purpose and instance

        `tour_id`, `person_id`, `household_id`, `purpose`, `instance`, `destination_id`, `mode`, `out_hour` and
        `ret_hour`, by name and clock hour as in `model.tours`; unknown values are null, or -1 for the ids and hours.
        """
        tours, population, settings = self._tours, self._population, self.model.settings
        modes = settings._mode_table.names
        zone_ids = np.append(self.model.zone_ids, -1)  # -1 for an unknown destination
        clock = [
            np.where(hour < 0, -1, (hour + settings.day_start) % terms.HOURS)
            for hour in (tours.out_hour, tours.ret_hour)
        ]
        return pd.DataFrame(
            {
                "tour_id": tours.tour_id,
                "person_id": population.person_id[tours.person_index],
                "household_id": population.household_id[tours.household_index],
                "purpose": pd.Categorical.from_codes(tours.purpose, settings.purposes),
                "instance": tours.instance,
                "destination_id": zone_ids[tours.destination],
                "mode": pd.Categorical.from_codes(tours.mode, modes),
                "out_hour": clock[0].astype(np.int8),
                "ret_hour": clock[1].astype(np.int8),
            }
        )

    @property
    def out_of_home_tours(self) -> pd.DataFrame:
        """The out-of-home tours found in the trips, in the order of their anchor tours and in travel order

        One starts at the primary destination of a tour of an anchor purpose (`anchors` of `out_of_home.yml`; work and
        education without the file), during that tour, and returns to it. `anchor_tour_id`, `person_id`,
        `household_id`, `anchor_purpose`, `purpose`, `anchor_zone_id`, `destination_id`, `mode`, `out_hour`, `ret_hour`
        and `duration`, the hours between the two. An unknown `mode` is null; other unknown values are -1.
        """
        found, tours, settings = _out_of_home.out_of_home_tours(self), self._tours, self.model.settings
        anchor = found.tour.to_numpy()
        zone_ids = np.append(self.model.zone_ids, -1)  # -1 for an unknown destination
        out, ret = found.out_hour.to_numpy(), found.ret_hour.to_numpy()

        def clock(hour: np.ndarray) -> np.ndarray:
            return np.where(hour < 0, -1, (hour + settings.day_start) % terms.HOURS).astype(np.int8)

        return pd.DataFrame(
            {
                "anchor_tour_id": tours.tour_id[anchor],
                "person_id": self._population.person_id[tours.person_index[anchor]],
                "household_id": self._population.household_id[tours.household_index[anchor]],
                "anchor_purpose": pd.Categorical.from_codes(tours.purpose[anchor], settings.purposes),
                "purpose": pd.Categorical.from_codes(found.purpose, settings.purposes),
                "anchor_zone_id": zone_ids[tours.destination[anchor]],
                "destination_id": zone_ids[found.destination],
                "mode": pd.Categorical.from_codes(found["mode"], settings._mode_table.names),
                "out_hour": clock(out),
                "ret_hour": clock(ret),
                "duration": np.where((out < 0) | (ret < out), -1, ret - out).astype(np.int8),
            }
        )

    def _read_trips(self, path: Path | pd.DataFrame) -> pd.DataFrame:
        """The trips by row of the person, with zone, purpose (-2 home, -1 unknown) and mode indices and hours from
        `day_start` (-1 unknown)"""
        own, where = self.model._context, getattr(path, "name", "trips")
        settings = own.settings
        table = read_table(path, ("person_id",), "trips")
        for column in ("destination_id", "dest_purpose", "mode", "hour"):
            if column not in table:
                raise ValueError(f"{where}: missing column {column!r}")
        person = pd.Index(self._population.person_id).get_indexer(table.person_id)
        if (person < 0).any():
            raise ValueError(f"{where}: unknown person_id {table.person_id[person < 0].iloc[0]}")
        destinations = table.destination_id.to_numpy(np.float64, na_value=np.nan)
        purpose = _rows(table["dest_purpose"], (*settings.purposes, "home"), where)
        hour = _hours(table["hour"], settings.day_start, where)
        trips = pd.DataFrame(
            {
                "person": person,
                "destination": _zone_index(own.landuse.zone_ids, destinations, f"{where}: unknown destination_id"),
                "purpose": np.where(purpose == len(settings.purposes), _out_of_home.HOME, purpose),
                "mode": _rows(table["mode"], settings._mode_table.names, where),
                "hour": hour,
            }
        )
        return trips.sort_values("person", kind="stable", ignore_index=True)

    def _values(
        self,
        column: str,
        *,
        households: np.ndarray | None = None,
        persons: np.ndarray | None = None,
        tours: np.ndarray | None = None,
    ) -> np.ndarray:
        """float64: a column of the survey's tables at the rows of some data: of their `tours`, else of their
        `persons`, else of their households; each int row indices, `households` needed without `persons`"""
        population = self._population
        if tours is not None and column in self._tour_columns:
            values = self._tour_columns[column][tours]
        elif persons is not None and column in population.person_columns:
            values = population.person_columns[column][persons]
        elif column in population.hh_columns:
            of_rows = population.household_index[persons] if households is None else households
            values = population.hh_columns[column][of_rows]
        else:
            tables = ["tours"] * (tours is not None) + ["persons"] * (persons is not None) + ["households"]
            raise ValueError(f"no numeric column {column!r} in the survey's {', '.join(tables)}")
        if missing := int(np.count_nonzero(~np.isfinite(values))):
            raise ValueError(f"survey column {column!r} is missing for {missing} of the observations")
        return values

    def _read_tours(self, path: Path | pd.DataFrame) -> tuple[Tours, np.ndarray, dict[str, np.ndarray]]:
        """The observed tours in the order of the engine's, their weights and the table's numeric columns"""
        own, population, where = self.model._context, self._population, getattr(path, "name", "tours")
        settings, modes = own.settings, own.settings._mode_table
        table = read_table(path, ("person_id",), "tours")
        for column in ("purpose", "destination_id", "mode", "out_hour", "ret_hour"):
            if column not in table:
                raise ValueError(f"{where}: missing column {column!r}")

        person = pd.Index(population.person_id).get_indexer(table.person_id)
        if (person < 0).any():
            raise ValueError(f"{where}: unknown person_id {table.person_id[person < 0].iloc[0]}")
        purpose = _rows(table["purpose"], settings.purposes, where)
        if (purpose < 0).any():
            raise ValueError(f"{where}: every tour needs a purpose")
        mode = _rows(table["mode"], modes.names, where)
        destinations = table.destination_id.to_numpy(np.float64, na_value=np.nan)
        destinations = _zone_index(own.landuse.zone_ids, destinations, f"{where}: unknown destination_id")
        hours = [_hours(table[column], settings.day_start, where) for column in ("out_hour", "ret_hour")]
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
        numeric = table.select_dtypes(["number", "bool", "boolean"])
        columns = {str(name): values.to_numpy(np.float64, na_value=np.nan)[order] for name, values in numeric.items()}
        return tours, np.nan_to_num(weights, nan=1.0)[order], columns

    def _context(self, *, expected_usual: bool = False) -> ModelContext:
        """A new context for the steps, with the survey's population and the model's current coefficients

        It holds the model's settings, land use, skims, stations, fare zones and shadow prices, and the observed `cars`
        with their car sufficiency (`segment`). `work_zone` and `school_zone` are the observed zone indices, -1 where
        unknown, and `wfh_tier` is 0 except for an observed full-time home worker.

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
            origin=origin,
            kind=kind,
            segment=segment,
            purpose_of_kind=np.full(len(base), purpose),
            coefficients=choice.coefficients,
            persons=persons,
        )
        table[:, sufficiency] = grouped.mean_logsums(base)
    ctx.usual_logsum[usual] = table


def _hours(values: pd.Series, day_start: int, where: str) -> np.ndarray:
    """The hours from `day_start` of clock hours; -1 for -1 and for null"""
    clock = values.to_numpy(np.float64, na_value=-1)
    clock = np.where(np.isnan(clock), -1, clock)
    if (bad := ~np.isin(clock, np.arange(-1, terms.HOURS))).any():
        raise ValueError(f"{where}: {values.name} must be a clock hour or -1, got {clock[bad][0]:g}")
    return np.where(clock < 0, -1, (clock - day_start) % terms.HOURS)


def _zone_index(zone_ids: np.ndarray, ids: np.ndarray, message: str) -> np.ndarray:
    """The zone index of each id, int32; -1 for the id -1 and for null"""
    ids = np.where(np.isnan(ids), -1, ids)
    index = pd.Index(zone_ids).get_indexer(ids).astype(np.int32)
    if (bad := (index < 0) & (ids != -1)).any():
        raise ValueError(f"{message} {ids[bad][0]:g}")
    return index


def _rows(values: pd.Series, names: tuple[str, ...], where: str) -> np.ndarray:
    """The row of each name; -1 for null"""
    unknown = values.isna().to_numpy(bool)
    rows = pd.Index(names).get_indexer(values)
    if (bad := (rows < 0) & ~unknown).any():
        raise ValueError(f"{where}: unknown {values.name} {values[bad].iloc[0]!r}; expected one of {', '.join(names)}")
    return np.where(unknown, -1, rows)
