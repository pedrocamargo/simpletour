"""The demand model of a region: its inputs and skims, its choices and trips, and their outputs."""

from __future__ import annotations

import dataclasses
import logging
import time
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from simpletour import _calibration, _checks, _scenarios, _welfare
from simpletour import _terms as terms
from simpletour import _trips as trips
from simpletour._context import ModelContext
from simpletour._data.centroids import Stations, read_centroids
from simpletour._data.containers import STOP_NAMES, Trips
from simpletour._data.landuse import LandUse, read_table
from simpletour._data.modes import ModeTable
from simpletour._data.population import Population
from simpletour._data.settings import Coefficients, Settings, load_coefficients, load_settings, load_zone_fares
from simpletour._data.skims import SkimStore, _index
from simpletour._engine import _rng
from simpletour._steps import (
    cars,
    departure_mode,
    location,
    logsums,
    long_term,
    out_of_home,
    parking,
    stops,
    tours,
)

if TYPE_CHECKING:
    from aequilibrae.matrix import AequilibraeMatrix

logger = logging.getLogger("simpletour")


class DemandModel:
    """The demand model of a region: its inputs and skims, and the choices and trips of its synthetic population.

    Loading it reads and checks the settings file, the coefficient files, the land use, the households, the persons and
    the optional centroids table, and logs the warnings of [](`~simpletour.check_model`). Where the settings give
    `long_term_decisions`, it loads them as `load_long_term_decisions` does. Set the level of service with the setters
    of `skims`, then `run` the model. It can run again after the skims change, as in every iteration of a demand-supply
    feedback loop: the shadow prices of the usual locations and of the lots carry over.

    Skims and trip matrices are AequilibraE matrices over `centroid_ids`: the zones, then the other centroids
    (stations, traffic generators, etc.), in the order of the centroids table.
    Each zone's candidate stations of every station-access mode are fixed the first time the model uses its skims: by
    the car time of the first period, or for bike-and-ride by the bike distance. So set the free-flow road skims and
    the walk and bike distances before the first run.

    Parameters
    ----------
    settings_path : str or Path
        The YAML settings file; relative paths in it resolve from its folder.
    threads : int, optional
        The threads of the steps, in place of the settings' `threads`; results don't depend on them.
    """

    def __init__(self, settings_path: str | Path, *, threads: int | None = None) -> None:
        settings = load_settings(settings_path)
        if threads is not None:
            settings = dataclasses.replace(settings, threads=threads)
        landuse = LandUse.read(settings.landuse_sources)
        coefficients = load_coefficients(settings, landuse)
        population = Population.read(settings.households_path, settings.persons_path, landuse, settings)
        self._open(settings, landuse, coefficients, population)
        if settings.long_term_paths:
            self.load_long_term_decisions(*settings.long_term_paths)

    def _open(
        self,
        settings: Settings,
        landuse: LandUse,
        coefficients: Coefficients,
        population: Population,
        skims: SkimStore | None = None,
    ) -> None:
        # The centroids, fares, warnings, skims (new ones without `skims`) and context of a model
        table = settings._mode_table
        centroid_ids, stations = read_centroids(settings.centroids_path, landuse.zone_ids, table, settings.file)
        zone_fares = load_zone_fares(settings, landuse, stations)
        warnings = _checks._warnings(settings.file, settings, landuse, stations, coefficients)
        for warning in warnings.itertuples(index=False):
            logger.warning("%s: %s = %s: %s", *warning)
        skims = skims or SkimStore(
            centroid_ids,
            len(landuse.zone_ids),
            stations.index,
            [period.name for period in settings.periods],
            settings.transit_periods,
            settings._transit_period_of,
            settings.intrazonal_ratio,
            transit_groups=table.transit_groups,
            bike_to_stations=terms.KINDS.index("bike_and_ride") in table.kind,
        )
        self._context = ModelContext(
            settings, coefficients, landuse, population, skims, stations, centroid_ids, zone_fares
        )
        _rng.set_num_threads(settings.threads)

    def __repr__(self) -> str:
        return f"DemandModel({len(self._context.tours):,} tours, {len(self._context.trips):,} trips)"

    @property
    def settings(self) -> Settings:
        """The checked settings file, a [](`~simpletour.Settings`), such as its `periods` and `purposes`"""
        return self._context.settings

    @property
    def modes(self) -> pd.DataFrame:
        """The modes of the settings by name, with their `code`, `kind`, `nest`, assignment classes and `transit_group`

        One row per mode, in the order of the settings. Columns as the settings name them: `code`, the mode's code;
        `kind`; `nest`, `root` under the root; `assignment` and `access_assignment`, the assignment classes of its trips
        and of a station-access mode's trips between home and the station; and `transit_group`, that of a mode with
        transit legs. None where a mode has none.
        """
        table = self.settings._mode_table

        def named(values: np.ndarray, names: Sequence[str], start: int = 0) -> list[str | None]:
            return [names[value - start] if value >= start else None for value in values.tolist()]

        frame = {
            "code": table.code,
            "kind": named(table.kind, terms.KINDS),
            "nest": [name or "root" for name in named(table.nest, table.nests)],
            "assignment": named(table.assignment, table.classes, 1),
            "access_assignment": named(table.access_assignment, table.classes, 1),
            "transit_group": named(table.transit, table.transit_groups),
        }
        return pd.DataFrame(frame, index=pd.Index(table.names, name="mode"))

    @property
    def vot_bands(self) -> int:
        """The VoT bands: the income bands where `cost` in departure_mode.yml differs between them or a purpose has
        `cost_income_elasticity`, else 1"""
        return self._context.bands

    @property
    def zone_ids(self) -> np.ndarray:
        """int64[Z], the zone ids in ascending order"""
        return self._context.landuse.zone_ids

    @property
    def centroid_ids(self) -> np.ndarray:
        """int64[N], the zones, then the other centroids (stations, traffic generators, etc.) in table order"""
        return self._context.centroid_ids

    @property
    def station_ids(self) -> np.ndarray:
        """int64[S], the ids of the stations, which the transit skims must cover besides the zones

        The centroids that are a station of any station-access mode (park-and-ride, kiss-and-ride or bike-and-ride),
        in centroid order.
        """
        return self._context.stations.centroid_id

    @property
    def skims(self) -> SkimStore:
        """The level of service between centroids, which its setters fill"""
        return self._context.skims

    @property
    def landuse(self) -> pd.DataFrame:
        """The numeric columns of the land use table, by zone id"""
        landuse = self._context.landuse
        return pd.DataFrame(landuse.columns, index=pd.Index(landuse.zone_ids, name="zone_id"))

    @property
    def coefficients(self) -> dict[str, dict]:
        """The coefficient files by name, as YAML data with the model's current values

        After `calibrate`, the calibrated values, as `write_coefficients` would write them.
        """
        return _calibration.coefficient_files(self._context)

    @property
    def shadow_prices(self) -> pd.DataFrame:
        """The shadow prices of the usual locations by sector or school level and zone, which the next run starts from

        One row per usual location, sector or school level, and zone: `usual_location`, `work` or `school`;
        `category`, the sector or school level; `zone_id`; and `shadow_price`. None before the first shadow pricing.
        """
        ctx, frames = self._context, []
        for name, groups in (("work", ctx.settings.sectors), ("school", ctx.settings.school_levels)):
            if name in ctx.shadow_prices:
                prices = ctx.shadow_prices[name]
                frames.append(
                    pd.DataFrame(
                        {
                            "usual_location": name,
                            "category": np.repeat(groups, prices.shape[1]),
                            "zone_id": np.tile(self.zone_ids, len(groups)),
                            "shadow_price": prices.ravel(),
                        }
                    )
                )
        columns = ["usual_location", "category", "zone_id", "shadow_price"]
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=columns)

    def run(self) -> None:
        """Make every choice and build the trips, on the current skims

        Runs `run_long_term`, unless the long-term decisions were loaded, and `run_short_term`. It needs road skims in
        every period.
        """
        if not self._context.fixed_long_term:
            self.run_long_term()
        self.run_short_term()

    def run_long_term(self) -> None:
        """Who works from home and on how many days, the usual work and school zones, and the cars of every household

        The zones are shadow priced to employment and enrolment. Simulating them undoes `load_long_term_decisions`, so
        `run` simulates them again.

        A model with no cars yet, from neither an earlier run nor a load, chooses the zones and cars twice: the first
        zones read the synthetic cars, the second the cars of the model, as those of every later run do.
        """
        self._drive(long_term.run, "logsums", "location", "cars")

    def run_short_term(self) -> None:
        """The tours, their destinations, departure times, modes and stops, the out-of-home tours and the trips

        Calls `choose_tours`, `choose_departure_and_mode`, `choose_stops`, `choose_out_of_home` and `build_trips`. The
        long-term decisions must have been made or loaded.
        """
        self.choose_tours()
        self.choose_departure_and_mode()
        self.choose_stops()
        self.choose_out_of_home()
        self.build_trips()

    def load_long_term_decisions(self, households: str | Path, persons: str | Path) -> None:
        """Take long-term decisions that `write_outputs` wrote, which `run` then keeps

        The Parquet files of `write_outputs` carry the seed of their run, which must be that of the settings, as a base
        and its scenarios share their seed. Files without one, such as CSV files, load as they are.

        Parameters
        ----------
        households : str or Path
            A household_choices file, Parquet or CSV: the `household_id` and `cars` of every household of this model and
            no other, with cars from 0 to 3. Car sufficiency follows from the cars; `car_sufficiency` is not read.
        persons : str or Path
            A person_choices file: the `person_id`, `work_zone_id` and `school_zone_id` (-1: none) and `works_from_home`
            of every person of this model and no other, and its `wfh_tier` where the model has hybrid tiers of work from
            home. Only workers have a work zone or work from home, and where work is a purpose every worker does; only
            students have a school zone; a worker of a hybrid tier has a work zone.
        """
        ctx, population = self._context, self._context.population
        households, persons = Path(households), Path(persons)
        seed = ctx.settings.seed
        household = _choices(households, "household_id", ("cars",), population.household_id, seed)
        hybrid = ctx.coefficients.work_location["work_from_home"]["hybrid"]
        columns = ("work_zone_id", "school_zone_id", "works_from_home", *(["wfh_tier"] if hybrid else []))
        person = _choices(persons, "person_id", columns, population.person_id, seed)
        zones = {}
        for column in ("work_zone_id", "school_zone_id"):
            ids = person[column].to_numpy()
            zones[column] = pd.Index(self.zone_ids).get_indexer(ids).astype(np.int32)  # -1 for the id -1 too
            unknown = ids[(zones[column] < 0) & (ids != -1)]
            if unknown.size:
                raise ValueError(f"{persons.name}: unknown {column} {unknown[0]}")
        cars_ = household["cars"].to_numpy()
        if (bad := ~np.isin(cars_, np.arange(cars.N_CARS))).any():
            raise ValueError(f"{households.name}: cars must be 0 to {cars.N_CARS - 1}, got {cars_[bad][0]}")
        worker = population.worker > 0
        works = (zones["work_zone_id"] >= 0) | person["works_from_home"].to_numpy(bool)
        work_zone = np.where(person["works_from_home"], location.HOME, zones["work_zone_id"]).astype(np.int32)
        binary = np.where(work_zone == location.HOME, location.FULL_TIME, location.COMMUTE)  # the tier without hybrid
        tier = person["wfh_tier"].to_numpy() if hybrid else binary
        in_hybrid = (work_zone >= 0) & (tier > location.FULL_TIME) & (tier <= location.FULL_TIME + len(hybrid))
        wrong = {
            "has a work zone or works from home but isn't a worker": works & ~worker,
            "has a school zone but isn't a student": (zones["school_zone_id"] >= 0) & (population.student == 0),
            "has a wfh_tier that its work zone and works_from_home rule out": (tier != binary) & ~in_hybrid,
        }
        if "work" in ctx.settings.usual_location:
            wrong["is a worker without a work zone who doesn't work from home"] = worker & ~works
        for problem, persons_ in wrong.items():
            if persons_.any():
                raise ValueError(f"{persons.name}: person {population.person_id[persons_][0]} {problem}")
        ctx.cars = cars_.astype(np.int8)
        ctx.segment = population.car_sufficiency(ctx.cars)
        ctx.work_zone, ctx.wfh_tier = work_zone, tier.astype(np.int8)
        ctx.school_zone = zones["school_zone_id"]
        ctx.usual_logsum.clear()  # of the zones these replace
        ctx.fixed_long_term = True

    def choose_tours(self) -> None:
        """The tours of every person, by purpose, and their destinations

        Tour frequency goes through the purposes in the order of the settings. Work and education tours go to the usual
        zones, the others choose theirs, and the tours that find none are dropped. The long-term decisions must have
        been made or loaded.
        """
        self._drive(tours.run, "frequency", "destination", "logsums")

    def choose_departure_and_mode(self) -> None:
        """The departure periods and hours, the mode, and the stations of a station-access mode of every tour

        Drops the tours without an available mode. The lots of a parked mode over capacity get a price, adjusted until
        their expected use is within capacity.
        """
        self._step("departure_mode", departure_mode.run)
        logsums.reset(self._context)  # the lot prices may have moved: logsums held by a read since the tours are stale

    def choose_stops(self) -> None:
        """The stops of every tour, on the way out and back"""
        self._step("stops", stops.run)

    def choose_out_of_home(self) -> None:
        """The out-of-home tours from the primary destination of the tours of the anchor purposes of out_of_home.yml,
        with their purposes, destinations, hours and modes; none without the file"""
        self._step("out_of_home", out_of_home.run)

    def build_trips(self) -> None:
        """The trips of the tours and the out-of-home tours"""
        self._step("trips", trips.build)

    @property
    def tours(self) -> pd.DataFrame:
        """The tours, one row per tour, with the columns of [Outputs](../files/outputs.qmd#tours)

        As tours.parquet holds them: `tour_id`, `person_id`, `household_id`; `purpose`; `instance`, from 1, of the
        person's tours of the purpose; `mode`; `origin_id`, the home zone, and `destination_id`; `out_period` and
        `ret_period`, those of the departures from home and back; `out_hour` and `ret_hour`, their clock hours;
        `out_station_id` and `ret_station_id`, the station of a station-access mode on each leg (the lot both ways where
        the mode parks); the purpose and zone of the stop on each leg, `stop_out_purpose`, `stop_out_zone_id`,
        `stop_ret_purpose` and `stop_ret_zone_id`, with those of the further stops where stops.yml has a
        `max_per_leg` above 1, `stop_out2_purpose` onwards; and `income_band`, the household's, from 1. Purposes,
        modes and periods are categoricals in the order of the settings, missing where there is none; ids are -1 where
        there is none.
        """
        return pd.DataFrame(self._tour_columns())

    def _tour_columns(self) -> dict[str, Any]:
        # Of `tours`; some are arrays of the model itself
        ctx, tours = self._context, self._context.tours
        population, settings = ctx.population, ctx.settings
        zone_ids, station_ids, purposes = self.zone_ids, ctx.stations.centroid_id, settings.purposes
        periods = [period.name for period in settings.periods]
        further = {}  # the stops of each leg after the first
        for k in range(1, ctx.coefficients.stops["max_per_leg"]):
            for leg, names in enumerate(STOP_NAMES):
                stops = tours.stops(leg)
                # none before the stops are chosen
                purpose, zone = stops[k] if k < len(stops) else (np.full(len(tours), -1, np.int32),) * 2
                further[f"stop_{names[k]}_purpose"] = _named(purpose, purposes)
                further[f"stop_{names[k]}_zone_id"] = _ids(zone_ids, zone)
        return {
            "tour_id": tours.tour_id,
            "person_id": population.person_id[tours.person_index],
            "household_id": population.household_id[tours.household_index],
            "purpose": _named(tours.purpose, purposes),
            "instance": tours.instance,
            "mode": _named(tours.mode, settings._mode_table.names),
            "origin_id": _ids(zone_ids, tours.origin),
            "destination_id": _ids(zone_ids, tours.destination),
            "out_period": _named(tours.out_period, periods),
            "ret_period": _named(tours.ret_period, periods),
            "out_hour": _clock_hours(settings, tours.out_hour),
            "ret_hour": _clock_hours(settings, tours.ret_hour),
            "out_station_id": _ids(station_ids, tours.out_station),
            "ret_station_id": _ids(station_ids, tours.ret_station),
            "stop_out_purpose": _named(tours.stop_out_purpose, purposes),
            "stop_out_zone_id": _ids(zone_ids, tours.stop_out_zone),
            "stop_ret_purpose": _named(tours.stop_ret_purpose, purposes),
            "stop_ret_zone_id": _ids(zone_ids, tours.stop_ret_zone),
            **further,
            "income_band": population.income_band[tours.household_index] + 1,
        }

    @property
    def out_of_home_tours(self) -> pd.DataFrame:
        """The out-of-home tours, one row per tour, with the columns of
        [Outputs](../files/outputs.qmd#out-of-home-tours)

        As out_of_home_tours.parquet holds them: `tour_id`; `anchor_tour_id`, the tour of `tours` during whose stay it
        is made; `person_id`, `household_id`; `purpose`; `anchor_zone_id`, the primary destination of the anchor tour,
        where it starts and ends; `destination_id`; `mode`; `out_hour` and `ret_hour`, the clock hours of leaving the
        anchor and of being back; and `out_period` and `ret_period`, theirs. None in a model without out_of_home.yml.
        """
        return pd.DataFrame(self._out_of_home_columns())

    def _out_of_home_columns(self) -> dict[str, Any]:
        ctx, tours, own = self._context, self._context.tours, self._context.out_of_home
        population, settings, anchor = ctx.population, ctx.settings, own.anchor_index
        periods = [period.name for period in settings.periods]
        return {
            "tour_id": own.tour_id,
            "anchor_tour_id": tours.tour_id[anchor],
            "person_id": population.person_id[tours.person_index[anchor]],
            "household_id": population.household_id[tours.household_index[anchor]],
            "purpose": _named(own.purpose, settings.purposes),
            "anchor_zone_id": _ids(self.zone_ids, tours.destination[anchor]),
            "destination_id": _ids(self.zone_ids, own.destination),
            "mode": _named(own.mode, settings._mode_table.names),
            "out_hour": _clock_hours(settings, own.out_hour),
            "ret_hour": _clock_hours(settings, own.ret_hour),
            "out_period": _named(own.out_period, periods),
            "ret_period": _named(own.ret_period, periods),
        }

    @property
    def trips(self) -> pd.DataFrame:
        """The trips of the tours, one row per trip, with the columns of [Outputs](../files/outputs.qmd#trips)

        As trips.parquet holds them, in tour order, then travel order: `trip_id`, `tour_id`, `person_id`,
        `household_id`; the tour's `purpose` and `mode`; `leg`, 0 outbound and 1 return; `origin_id` and
        `destination_id`, centroids, a station's where the trip ends or starts at one; `dest_purpose`, the purpose at
        the trip's destination, `home` on the way back; `period` and `hour`, the clock hour, of the departure from home
        or back; `assignment_class`, missing where the trip is not assigned; and `income_band`, the household's, from 1.
        Purposes, modes, periods and classes are categoricals in the order of the settings. The trips of the
        out-of-home tours come last, with their `tour_id`, `purpose` and `mode`.
        """
        return pd.DataFrame(self._trip_columns())

    def _trip_columns(self) -> dict[str, Any]:
        # Of `trips`; some are arrays of the model itself
        ctx, tours, trip = self._context, self._context.tours, self._context.trips
        population, settings = ctx.population, ctx.settings
        tour, purposes, table = trip.tour_index, settings.purposes, settings._mode_table
        home = np.where(trip.dest_purpose >= 0, trip.dest_purpose, len(purposes))
        return {
            "trip_id": trip.trip_id,
            "tour_id": trip.trip_id // 10,  # that of an out-of-home tour is not its anchor's, at `tour`
            "person_id": population.person_id[tours.person_index[tour]],
            "household_id": population.household_id[tours.household_index[tour]],
            "purpose": _named(trip.purpose, purposes),
            "mode": _named(trip.mode, table.names),
            "leg": trip.leg,
            "origin_id": self.centroid_ids[trip.origin],
            "destination_id": self.centroid_ids[trip.destination],
            "dest_purpose": _named(home, [*purposes, "home"]),
            "period": _named(trip.period, [period.name for period in settings.periods]),
            "hour": _clock_hours(settings, trip.hour),
            "assignment_class": _named(trip.assignment_class.astype(np.int16) - 1, table.classes),
            "income_band": population.income_band[tours.household_index[tour]] + 1,
        }

    @property
    def households(self) -> pd.DataFrame:
        """The households and their cars, with the columns of [Outputs](../files/outputs.qmd#households)

        `household_id`, `home_zone_id`, `income` and `income_band`, from 1; then, after `run`, `run_long_term` or
        `load_long_term_decisions`, `cars` (0 to 3, 3 for three or more) and `car_sufficiency`: 0 no car, 1 fewer cars
        than adults, 2 at least one car per adult.
        """
        ctx, population = self._context, self._context.population
        columns = {
            "household_id": population.household_id,
            "home_zone_id": self.zone_ids[population.home_zone],
            "income": population.income,
            "income_band": population.income_band + 1,
        }
        if ctx.cars.size:
            columns |= {"cars": ctx.cars, "car_sufficiency": ctx.segment}
        return pd.DataFrame(columns)

    @property
    def persons(self) -> pd.DataFrame:
        """The persons and their usual locations, with the columns of [Outputs](../files/outputs.qmd#persons)

        `person_id`, `household_id`, `age`, `worker`, `student` and `industry`, as the persons file codes them, and
        `person_type`, a categorical of the model's person types. Then, after `run`, `run_long_term` or
        `load_long_term_decisions`: the usual `work_zone_id` and `school_zone_id` (-1: none), and `works_from_home`,
        who works from home full time. Where the model has hybrid tiers of work from home, also `wfh_tier`, 1 for full
        time, 2 onwards the hybrid tiers in the order of `work_location.yml` and 0 for everyone else, and
        `commutes_today`, who goes to their work zone on the simulated day. Where `skims.free_parking_column` is set,
        also `free_parking`, who pays no parking at work.
        """
        ctx, population, zone_ids = self._context, self._context.population, self.zone_ids
        columns = {
            "person_id": population.person_id,
            "household_id": population.household_id[population.household_index],
            "age": population.age,
            "worker": population.worker,
            "student": population.student,
            "industry": population.industry,
            "person_type": _named(population.person_type, ctx.settings.person_types),
        }
        if ctx.work_zone.size:
            columns |= {
                "work_zone_id": _ids(zone_ids, ctx.work_zone),
                "school_zone_id": _ids(zone_ids, ctx.school_zone),
                "works_from_home": ctx.work_zone == location.HOME,
            }
            if ctx.coefficients.work_location["work_from_home"]["hybrid"]:
                columns |= {"wfh_tier": ctx.wfh_tier, "commutes_today": location.commutes_today(ctx)}
            if ctx.settings.free_parking_column:
                columns["free_parking"] = parking.free(ctx)
        return pd.DataFrame(columns)

    def trip_matrices(
        self, period: str, classes: Sequence[str] | None = None, *, by_vot_band: bool = False
    ) -> AequilibraeMatrix:
        """Trip matrices of one period by assignment class, float64 over `centroid_ids`

        A class holds the trips of the modes that name it in `assignment` and, for a station-access mode, its trips
        between home and the station where it names it in `access_assignment`. A class that `car_driver` feeds holds
        vehicle trips, one that `car_passenger`, transit, `walk` or `bike` feeds person trips. The `access_assignment`
        of a `kiss_and_ride` mode holds the two trips, from home to the station and back, of the unsimulated driver of
        each leg.

        Parameters
        ----------
        period : str
            A period of the settings.
        classes : list of str, optional
            The classes to build, by name; all of them by default.
        by_vot_band : bool
            In a model with VoT bands (`vot_bands` above 1), a class that `car_driver` feeds comes once per band, as
            `<class>_vot1`, `<class>_vot2` and, with three bands, `<class>_vot3`: the trips of the travellers of each
            band, their trips to park-and-ride and those of their kiss-and-ride drivers included. The other classes
            come whole. False sums the bands.

        Returns
        -------
        aequilibrae.matrix.AequilibraeMatrix
            A core per class, by name, in the order of `classes`, or by default in the order in which the modes of the
            settings first name them; the cores of a class by band in the order of the bands.
        """
        from aequilibrae.matrix import AequilibraeMatrix

        p = _index(self.skims.periods, period, "period")
        matrix = AequilibraeMatrix(index=self.centroid_ids)
        matrix.update(trips.demand(self._context, p, classes, by_vot_band))
        return matrix

    def mode_logsums(self, purpose: str) -> np.ndarray:
        """The mode choice logsums of a purpose: those of departure time and mode, on the current skims and lot prices

        float32 (origin zone, logsum segment, destination zone), a read-only copy, with the zones in `zone_ids` order.
        The logsum segments: 0 no car, 1 fewer cars than adults, 2 at least one car per adult, then 3 and 4 as 1 and 2
        for persons under the driving age. Where person types have fares of their own, these five are repeated for each
        distinct fare, the general one first; where `cost` in departure_mode.yml differs between income bands, those of
        the fares are repeated for each band: segment ((band - 1) * fares + fare) * 5 + the segment of the car
        sufficiency, with the bands from 1 and the fares from 0.

        The steps compute the logsums as they reach them, for as many purposes at a time as fit in the settings'
        `logsum_memory`. This computes those of the purpose's group, unless they are held. After a run, the lot prices
        are those that the run ended with, which the next run starts from; the run's own choices read the logsums of the
        prices it started from.

        Parameters
        ----------
        purpose : str
            A purpose of the settings.
        """
        ctx = self._context
        index = _index(ctx.settings.purposes, purpose, "purpose")
        self._ready()
        position = logsums.need(ctx, index)
        logsums_ = ctx.logsums[:, position].copy()
        logsums_.flags.writeable = False
        return logsums_

    def person_logsums(self) -> pd.DataFrame:
        """The expected tours of every person and the utility of a tour, by purpose, which `consumer_surplus` compares

        Expectations on the current skims, lot prices and long-term decisions, with nothing drawn: after `run`,
        `run_long_term` or `load_long_term_decisions`, which with `load_state` give them without simulating. It
        costs a pass of the logsums, which the steps compute as they reach them, and leaves the choices as they are.
        The utility of a tour is in the units of the departure-time and mode choice, converted to minutes of car time
        and to currency: only its differences between runs with the same coefficients mean anything. The Welfare and
        accessibility page of the documentation (https://pedrocamargo.github.io/simpletour/concepts/welfare.html)
        defines it.

        Returns
        -------
        pandas.DataFrame
            One row per person: `person_id`, `home_zone_id`, `income_band` (from 1; 1 without
            `population.income_bands`) and, per purpose, `<purpose>_tours`, the expected tours, and the utility of a
            tour in `<purpose>_minutes` and `<purpose>_currency`, float32: over the purpose's `|car_time|`, and over its
            `|cost|` in the person's income band, in departure_mode.yml. The utility is NaN for a person who can't make
            such a tour, without a usual zone or a destination within reach.
        """
        self._ready()
        return _welfare.tables(self._context)[0]

    def zone_accessibility(self) -> pd.DataFrame:
        """The utility of a tour by home zone and logsum segment, in minutes of car time, on the current skims

        That of `person_logsums` for each purpose without a usual location: its tour destination logsum over the
        logsum coefficient, or, for a purpose with `logsum: 0` in tour_destination.yml, the mean of its destination
        logsums over the destination probabilities. It needs no long-term decisions. The destination terms are the
        entry's own, with its `segments` by car sufficiency and, where the parts have an income band, by income band.

        Returns
        -------
        pandas.DataFrame
            `zone_id`, `purpose`, the logsum segment (that of `mode_logsums`) in its parts, and `minutes`, float32:
            NaN where no destination is within reach. The parts: `income_band`, from 1, where `cost` in
            departure_mode.yml differs between the bands, else 1; `fare_class`, from 0, the general fare, where person
            types have fares of their own; `car_sufficiency`, 0 no car, 1 fewer cars than adults, 2 at least one car per
            adult; and `under_driving_age`.
        """
        self._ready()
        return _welfare.accessibility(self._context)

    def summary(self) -> pd.DataFrame:
        """Tours, trips, distances and parking payments by purpose, mode and period

        The table that [](`~simpletour.compare`) compares between runs.
        A trip's distance is the road distance of its period between its ends, and for a trip of a walk or bike mode
        the walk or bike distance, both on the current skims.

        Returns
        -------
        pandas.DataFrame
            One row per `purpose`, `mode` and `period`, by name: `tours`, the tours that leave home in the period;
            `trips`, the trips of the tours' purpose and mode that start in it; `person_km`, their distance; and
            `vehicle_km`, that of the trips in an assignment class that a `car_driver` mode feeds, with the drive there
            and back of kiss-and-ride drivers, as `trip_matrices` holds them; and `parking_paid`, what the tours that
            leave home in the period pay for parking, in currency, after `parking_share` and free parking.
        """
        return _scenarios.summary(self._context)

    def elasticities(
        self, tests: Sequence[str] | None = None, *, change: float = 0.1, long_term: bool = False
    ) -> pd.DataFrame:
        """The arc elasticities of the model's choices to its level of service and prices, on fixed skims

        Each test changes one input by the factor `1 + change`, runs the short-term steps and takes the summary. The
        base is the same steps on the unchanged inputs, and every run starts from the same lot prices and long-term
        decisions, so that only the changed input differs. Where lot prices still move, the base is therefore not
        exactly the summary of the run before. The skims are fixed: these are the demand model's own responses, without
        the change of congestion, so a test with feedback is a scenario run and [](`~simpletour.compare`). The model
        ends as it began: its skims, settings, land use, long-term decisions, shadow and lot prices, tours and trips.

        Parameters
        ----------
        tests : list of str, optional
            Any of the following, all by default. A test of something that the model doesn't have is skipped.

            - `car_time`: road times, between zones and to and from stations.
            - `car_cost`: `operating_cost_per_km`.
            - `toll`: road tolls.
            - `parking_cost`: the land use's parking cost column, and its hourly rate and cap.
            - `transit_fare`: every fare, those between fare zones included.
            - `transit_time`: transit in-vehicle time.
            - `transit_wait`: transit waiting time, the effect of headways.
        change : float
            The relative change of each input.
        long_term : bool
            False holds the usual locations, the tiers of work from home and the cars: a short-run elasticity. True
            makes the long-term decisions again under each change.

        Returns
        -------
        pandas.DataFrame
            One row per test, measure (`tours`, `trips`, `person_km`, `vehicle_km` and, where anything is paid,
            `parking_paid`) and mode, with `all` for the modes together: `test`, `measure`, `mode`, `base`, `scenario`
            and `elasticity = ln(scenario / base) / ln(1 + change)`, NaN where the base is 0.
        """
        return _scenarios.elasticities(self, tests, change, long_term)

    def write_outputs(
        self, folder: str | Path, *, iteration: int | None = None, logsums: bool = False, summary: bool = False
    ) -> None:
        """Write tours.parquet, trips.parquet, household_choices.parquet and person_choices.parquet

        The tables of `tours`, `trips`, `households` and `persons`, which `run()` fills, with the seed of the settings
        in their metadata. Purposes, modes, periods and classes are dictionary columns. A model with out-of-home tours
        also writes out_of_home_tours.parquet, the table of `out_of_home_tours`.

        Parameters
        ----------
        folder : str or Path
            Created if missing.
        iteration : int, optional
            That of a feedback loop, added to every file name as `_iter_<nn>`, such as tours_iter_01.parquet.
        logsums : bool
            Also write person_logsums.parquet and zone_accessibility.parquet, the tables of `person_logsums` and
            `zone_accessibility`, from one pass of the logsums. The person logsums carry the digests of the long-term
            decisions and of the destination utilities that `consumer_surplus` compares.
        summary : bool
            Also write summary.parquet, the table of `summary`.
        """
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        suffix = "" if iteration is None else f"_iter_{iteration:02d}"
        metadata = {b"seed": str(self.settings.seed).encode()}

        def write(name: str, frame: pd.DataFrame) -> None:
            table = pa.Table.from_pandas(frame, preserve_index=False)
            digests = {str(key).encode(): str(value).encode() for key, value in frame.attrs.items()}
            table = table.replace_schema_metadata(table.schema.metadata | metadata | digests)
            pq.write_table(table, folder / f"{name}{suffix}.parquet")

        # One table at a time, without copies: together, those of a large region need more memory than the feedback loop
        write("tours", pd.DataFrame(self._tour_columns(), copy=False))
        write("trips", pd.DataFrame(self._trip_columns(), copy=False))
        if self._context.coefficients.out_of_home:
            write("out_of_home_tours", pd.DataFrame(self._out_of_home_columns(), copy=False))
        write("household_choices", self.households)
        write("person_choices", self.persons)
        if logsums:
            self._ready()
            person_logsums, zone_accessibility = _welfare.tables(self._context)
            write("person_logsums", person_logsums)
            write("zone_accessibility", zone_accessibility)
        if summary:
            write("summary", self.summary())

    def save_state(self, path: str | Path) -> None:
        """Write the shadow prices and the candidate stations, for `load_state`

        Call it after the skims are set: it fixes the candidate stations if they aren't yet. The skims are not in it:
        save them with `skims.save`, or keep those of the assignment.

        Parameters
        ----------
        path : str or Path
            The state file, such as state.npz, written as NumPy's .npz; its folder is created if missing. It holds the
            seed, the zone and station ids, the shadow prices of the usual locations, `lot_price_<mode>` for each
            parked mode with a capacity and `candidates_<mode>` for each station-access mode.
        """
        path = Path(path)
        self._set_candidates()
        stations, table = self._context.stations, self.settings._mode_table
        arrays: dict[str, Any] = {
            "seed": np.uint64(self.settings.seed),
            "zone_id": self.zone_ids,
            "station_id": stations.centroid_id,
            **{f"lot_price_{name}": price for name, price in _lot_prices(table, stations).items()},
            **{f"candidates_{name}": stations.candidates[name] for name in _station_access(table)},
            **self._context.shadow_prices,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as file:
            np.savez(file, **arrays)

    def load_state(self, path: str | Path, *, warm_start: bool = False) -> None:
        """Take the shadow prices, lot prices and candidate stations that `save_state` wrote

        The state must have been saved with the seed of these settings, as a base and its scenarios share their seed.
        The skims are the caller's to set, before or after.

        Parameters
        ----------
        path : str or Path
            The state file of a model with the same zones.
        warm_start : bool
            False: take its candidate stations, to calibrate on; the stations must be the same. True: take the shadow
            prices and lot prices, as a scenario does from its base, and fix the candidate stations from this model's
            own skims: set its free-flow road skims and its walk and bike distances first, and the base's road skims
            after. Stations are matched by centroid id; the lots of a parked mode that the state doesn't have, and new
            stations, keep their prices.
        """
        path = Path(path)
        ctx, stations, table = self._context, self._context.stations, self.settings._mode_table
        with np.load(path) as state:
            if not np.array_equal(state["zone_id"], self.zone_ids):
                raise ValueError(f"{path.name}: its zones are not those of this model")
            seed = int(state["seed"])
            if seed != self.settings.seed:
                own = self.settings.seed
                raise ValueError(f"{path.name}: saved with seed {seed}, but the seed of the settings is {own}")
            position = pd.Index(state["station_id"]).get_indexer(stations.centroid_id)  # -1: a new station
            known = position >= 0
            if warm_start:
                if not np.isfinite(self.skims._road[0, 0]).any():
                    raise ValueError("load_state(warm_start=True): set the free-flow road skims first")
                self._set_candidates()  # from this model's own skims, before the base's road skims replace them
            elif np.array_equal(state["station_id"], stations.centroid_id):
                stations.candidates = {name: state[f"candidates_{name}"] for name in _station_access(table)}
            else:
                raise ValueError(f"{path.name}: its stations are not those of this model")
            for name, price in _lot_prices(table, stations).items():
                if f"lot_price_{name}" in state:
                    price[known] = state[f"lot_price_{name}"][position[known]]
            ctx.shadow_prices = {name: state[name] for name in ("work", "school") if name in state}
            ctx.current_shadow_prices = False
            ctx.skims_version = -1  # what was computed from the earlier prices and candidates goes

    def calibrate(self, targets_path: str | Path, *, max_iterations: int = 10, tolerance: float = 0.01) -> pd.DataFrame:
        """Adjust the coefficients until the model reproduces the targets on the current skims

        Each iteration makes every choice, then moves the constants, the hour, duration and same-district terms, the
        stop purpose weights, the scale of the distance terms of the location choices and the slope of a mode's
        `distance` term towards their targets, by the change of each target's log-odds or log ratio, no step longer
        than 2 in logs. Targets are of tours or of trips. The rule of each, and what calibration leaves alone, are on
        the page Calibration targets of the documentation
        (https://pedrocamargo.github.io/simpletour/files/calibration-targets.html).

        Long-term decisions that were loaded stay as they are, and each iteration makes the short-term choices only.
        Targets of car ownership, of work from home and of the distances and same-district shares of work and school
        raise a ValueError then.

        The model keeps the calibrated coefficients, which `write_coefficients` writes, and the choices of the last
        iteration, whose trips it builds.

        Parameters
        ----------
        targets_path : str or Path
            YAML file of targets.
        max_iterations : int
            Largest number of adjustments of the coefficients.
        tolerance : float
            Stop once every model value is within this share of its target, or of its goal where that differs.

        Returns
        -------
        pandas.DataFrame
            One row per target: measure, purpose ("all" for car ownership, work from home and trip distances by mode,
            for mode, destination purpose and stops-per-leg shares under `all`, and for a zone target that names none),
            category (person type, "all" or a group of choosers as column=code, mode, clock hour, leg, number of stops,
            number of cars, tier, destination purpose or zone id; the group of an hour or mode share is in its purpose,
            as work.car_sufficiency=0, and of car ownership and work from home is the purpose), target, goal (what it
            was met against where that differs from the target, as where shares are rescaled, else NaN), and the initial
            and final model values. Its `attrs["history"]` holds the model values of every iteration: a table with a
            row per target, in the same order, and a column per iteration from 0.
        """
        self._prepare()
        self._context.trips = Trips.empty(0)
        report = _calibration.calibrate(self._context, targets_path, max_iterations, tolerance)
        self.build_trips()  # the choices of the last iteration are those of the final coefficients
        return report

    def write_coefficients(self, folder: str | Path) -> None:
        """Write the coefficient files with the model's current values

        Values that differ from the files of the settings become entries of their purpose; files with such values lose
        their comments. Changed shifts of the hour terms by mode go to the CSV of `mode_departure` in
        departure_mode.yml, `mode_departure.csv` where it names none.

        Parameters
        ----------
        folder : str or Path
            Created if missing; the coefficients folder of the settings or of `load_coefficients` too, whose files
            are then replaced.
        """
        _calibration.write_coefficients(self._context, folder)

    def load_coefficients(self, folder: str | Path) -> None:
        """Take the coefficient files of a folder in place of those of the settings

        They are read and checked as on loading the model, and the settings' `coefficients_folder` follows. The choices
        of earlier steps stay until a step replaces them.

        Parameters
        ----------
        folder : str or Path
            A folder of every coefficient file, as `write_coefficients` writes it.
        """
        ctx = self._context
        settings = dataclasses.replace(ctx.settings, coefficients_folder=Path(folder))
        ctx.coefficients = load_coefficients(settings, ctx.landuse)
        ctx.settings = settings
        ctx.current_shadow_prices = False
        logsums.reset(ctx)
        ctx.measures.clear()

    def _step(self, name: str, step: Callable[[ModelContext], object]) -> None:
        self._ready()
        self._context.trips = Trips.empty(0)  # of the choices that the step replaces
        start = time.perf_counter()
        step(self._context)
        logger.info("%s: %.2f s", name, time.perf_counter() - start)

    def _drive(self, driver: Callable[..., None], *names: str) -> None:
        # A driver of several steps, which adds up the seconds of each: logged once, in the order of `names`, if it ran
        self._ready()
        self._context.trips = Trips.empty(0)
        seconds: dict[str, float] = {}

        @contextmanager
        def timer(name: str) -> Generator[None]:
            start = time.perf_counter()
            yield
            seconds[name] = seconds.get(name, 0.0) + time.perf_counter() - start

        driver(self._context, timer)
        for name in names:
            if name in seconds:
                logger.info("%s: %.2f s", name, seconds[name])

    def _ready(self) -> None:
        # Before a step or a read: the threads, and a fresh start on skims that changed since they were last read
        if self._context.skims_version != self.skims.version:
            self._prepare()
        _rng.set_num_threads(self.settings.threads)

    def _prepare(self) -> None:
        # Before the first step or read on new skims: what was computed from the earlier ones goes; the choices and
        # trips of a run stay until a step replaces them
        skims = self.skims
        missing = [
            name for name, road in zip(skims.periods, skims._road, strict=True) if not np.isfinite(road[0]).any()
        ]
        if missing:
            raise ValueError(f"no road skims for {', '.join(missing)}: set them with skims.set_road, or load_state")
        self._set_candidates()
        ctx = self._context
        logsums.reset(ctx)
        ctx.od_terms.clear()
        ctx.mode_distance.clear()
        ctx.measures.clear()
        ctx.skims_version = skims.version

    def _set_candidates(self) -> None:
        # Once, when the model has skims: fixed, so that the choice sets don't change between runs
        stations, skims = self._context.stations, self.skims
        if not stations.candidates and np.isfinite(skims._road[0, 0]).any():
            stations.set_mode_candidates(self.settings._mode_table, skims._road_zs[0, 0], skims._bike_zs)


def read_person_types(settings_path: str | Path) -> pd.Series:
    """The person type that a model with these settings gives every person of its synthetic population

    Reads and checks the land use and the household and person tables as `DemandModel` does, without coefficients,
    so that a population can be looked at while its model is being built.

    Parameters
    ----------
    settings_path : str or Path
        The settings file, which names the land use and the population files.

    Returns
    -------
    pandas.Series
        Categorical, with the model's person types as categories, indexed by person_id.
    """
    settings = load_settings(settings_path)
    landuse = LandUse.read(settings.landuse_sources)
    population = Population.read(settings.households_path, settings.persons_path, landuse, settings)
    types = _named(population.person_type, settings.person_types)
    return pd.Series(types, index=pd.Index(population.person_id, name="person_id"), name="person_type")


def _choices(path: Path, key: str, columns: tuple[str, ...], ids: np.ndarray, seed: int) -> pd.DataFrame:
    # The rows of a file of long-term decisions in the order of `ids`, which the file's `key` must hold once each
    table = read_table(path, (key, *columns), "long_term_decisions")
    metadata = pq.read_schema(path).metadata if path.suffix.lower() == ".parquet" else None
    saved = int((metadata or {}).get(b"seed", seed))
    if saved != seed:
        raise ValueError(f"{path.name}: written with seed {saved}, but the seed of the settings is {seed}")
    found = table[key]
    unknown = found[~found.isin(ids) | found.duplicated()]
    if len(unknown):
        problem = "duplicated" if unknown.iloc[0] in ids else "this model has no"
        raise ValueError(f"{path.name}: {problem} {key} {unknown.iloc[0]}")
    missing = ids[~np.isin(ids, found)]
    if missing.size:
        raise ValueError(f"{path.name}: no row for {key} {missing[0]} of this model")
    return table.set_index(key).loc[ids]


def _clock_hours(settings: Settings, hour: np.ndarray) -> np.ndarray:
    """Clock hours 0..23 of hour indices, which count from `day_start`; -1 where the index is"""
    clock = (hour.astype(np.int16) + settings.day_start) % terms.HOURS
    return np.where(hour >= 0, clock, -1).astype(np.int8)


def _named(index: np.ndarray, names: Sequence[str]) -> pd.Categorical:
    """A categorical of names from their positions, missing where the position is -1"""
    return pd.Categorical.from_codes(index, categories=list(names))


def _station_access(table: ModeTable) -> list[str]:
    """The names of the station-access modes"""
    return [name for name, stations in zip(table.names, table.stations, strict=True) if stations]


def _lot_prices(table: ModeTable, stations: Stations) -> dict[str, np.ndarray]:
    """The lot prices of each parked mode with a capacity, by name: views of `stations.shadow_price`"""
    prices = np.atleast_2d(stations.shadow_price)  # a row by parked mode, in table order
    parked = np.flatnonzero(table.parked)
    return {table.names[m]: prices[a] for a, m in enumerate(parked) if table.capacity[m]}


def _ids(ids: np.ndarray, index: np.ndarray) -> np.ndarray:
    # The id of each index, -1 where the index is negative
    return np.where(index >= 0, np.append(ids, -1)[index], -1)
