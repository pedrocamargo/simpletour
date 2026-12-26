"""The demand model of a region: its inputs and skims, its choices and trips, and their outputs."""

from __future__ import annotations

import dataclasses
import json
import logging
import time
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from simpletour import _calibration, _checks, _scenarios, _welfare
from simpletour import _terms as terms
from simpletour import _trips as trips
from simpletour._context import ModelContext
from simpletour._data.centroids import Stations, read_centroids
from simpletour._data.containers import Trips
from simpletour._data.landuse import LandUse, read_table
from simpletour._data.modes import ModeTable
from simpletour._data.population import Population
from simpletour._data.settings import Settings, load_coefficients, load_settings, load_zone_fares
from simpletour._data.skims import SkimStore, _index
from simpletour._engine import _rng
from simpletour._steps import cars, departure_mode, detours, location, logsums, long_term, parking, tours

logger = logging.getLogger("simpletour")


class DemandModel:
    """The demand model of a region: its inputs and skims, and the choices and trips of its synthetic population.

    Loading it reads and checks the settings file, the coefficient files, the land use, the households, the persons and
    the optional centroids table, and logs the warnings of [](`~simpletour.check_model`). Where the settings give
    `long_term_decisions`, it loads them as `load_long_term_decisions` does. Set the level of service with the setters
    of `skims`, or take that of a saved state with `load_state`, then `run` the model. It can run again after the skims
    change, as in every iteration of a demand-supply feedback loop: the shadow prices of the usual locations and of the
    lots carry over.

    Skim arrays and trip matrices are over `centroid_ids`: the zones, then the other centroids (stations, traffic
    generators, etc.), in the order of the centroids table.
    Each zone's candidate stations of every station-access mode are fixed the first time the model uses its skims: by
    the car time of the first period, or for bike-and-ride by the bike distance. So set the free-flow road skims and
    the walk and bike distances before the first run.

    Parameters
    ----------
    settings_path : str or Path
        The YAML settings file; relative paths in it resolve from its folder.
    """

    def __init__(self, settings_path: str | Path) -> None:
        settings = load_settings(settings_path)
        table = settings.mode_table
        landuse = LandUse.read(settings.landuse_sources)
        coefficients = load_coefficients(settings, landuse)
        population = Population.read(settings.households_path, settings.persons_path, landuse, settings)
        centroid_ids, stations = read_centroids(settings.centroids_path, landuse.zone_ids, table, settings.file)
        zone_fares = load_zone_fares(settings, landuse, stations)
        warnings = _checks._warnings(Path(settings_path).name, settings, landuse, stations, coefficients)
        for warning in warnings.itertuples(index=False):
            logger.warning("%s: %s = %s: %s", *warning)
        skims = SkimStore(
            len(landuse.zone_ids),
            len(centroid_ids),
            stations.index,
            [period.name for period in settings.periods],
            settings.transit_periods,
            settings.transit_period_of,
            settings.intrazonal_ratio,
            transit_groups=table.transit_groups,
            bike_to_stations=terms.KINDS.index("bike_and_ride") in table.kind,
        )
        self._context = ModelContext(
            settings, coefficients, landuse, population, skims, stations, centroid_ids, zone_fares
        )
        _rng.set_num_threads(settings.threads)
        if settings.long_term_paths:
            self.load_long_term_decisions(*settings.long_term_paths)

    def __repr__(self) -> str:
        return f"DemandModel({len(self._context.tours):,} tours, {len(self._context.trips):,} trips)"

    @property
    def settings(self) -> Settings:
        """The checked settings, of which run modules use `periods`, `modes` and `transit_periods`

        Each of `periods` has a `name` and a `capacity_factor`. The settings.yml page of the documentation
        (https://pedrocamargo.github.io/simpletour/files/settings.html) describes them all.
        """
        return self._context.settings

    @property
    def modes(self) -> dict[int, str]:
        """The names of the modes by their code, the `mode` of the tours and trips, in the order of the settings

        tours.parquet and trips.parquet carry it in their schema metadata, as JSON under `modes`, so that a file reads
        without its settings.
        """
        table = self.settings.mode_table
        return dict(zip(table.code.tolist(), table.names, strict=True))

    @property
    def zone_ids(self) -> np.ndarray:
        """int64[Z], the zone ids in ascending order"""
        return self._context.landuse.zone_ids

    @property
    def centroid_ids(self) -> np.ndarray:
        """int64[N], the zones, then the other centroids (stations, traffic generators, etc.) in table order"""
        return self._context.centroid_ids

    @property
    def transit_access_ids(self) -> np.ndarray:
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

    def destination_logsums(self, purpose: str) -> np.ndarray:
        """The destination logsums of a purpose: those of departure time and mode, on the current skims and lot prices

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

    def run(self) -> None:
        """Make every choice and build the trips, on the current skims

        Runs `long_term_decisions`, unless those were loaded, and `short_term_decisions`. It needs road skims in every
        period.
        """
        if not self._context.fixed_long_term:
            self.long_term_decisions()
        self.short_term_decisions()

    def long_term_decisions(self) -> None:
        """Who works from home and on how many days, the usual work and school zones, and the cars of every household

        The zones are shadow priced to employment and enrolment. Simulating them undoes `load_long_term_decisions`, so
        `run` simulates them again.

        A model with no cars yet, from neither an earlier run nor a load, chooses the zones and cars twice: the first
        zones read the synthetic cars, the second the cars of the model, as those of every later run do.
        """
        self._drive(long_term.run, "logsums", "location", "cars")

    def short_term_decisions(self) -> None:
        """The tours, their destinations, departure times, modes and stops, and the trips

        Calls `choose_tours`, `choose_departure_and_mode`, `choose_stops` and `build_trips`. The long-term decisions
        must have been made or loaded.
        """
        self.choose_tours()
        self.choose_departure_and_mode()
        self.choose_stops()
        self.build_trips()

    def load_long_term_decisions(self, households: str | Path, persons: str | Path) -> None:
        """Take long-term decisions that `write_outputs` wrote, which `run` then keeps

        The Parquet files of `write_outputs` carry the seed of their run, which must be that of the settings, as a base
        and its scenarios share their seed. Files without one, such as CSV files, load as they are.

        Parameters
        ----------
        households : str or Path
            A household_choices file, Parquet or CSV: the `household_id` and `cars` of every household of this model and
            no other, with cars from 0 to 3. Car sufficiency follows from the cars; `segment` is not read.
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
        self._step("detours", detours.run)

    def build_trips(self) -> None:
        """The trips of the tours"""
        self._step("trips", trips.build)

    @property
    def tours(self) -> pd.DataFrame:
        """The tours, with the columns of tours.parquet: the model's indices and mode codes, then ids and clock hours

        In a model with VoT bands, also `vot_band`, the traveller's band from 1, as in the names of `trip_matrices`.
        """
        return pd.DataFrame(vars(self._context.tours) | self._tour_columns())

    @property
    def trips(self) -> pd.DataFrame:
        """The trips, with the columns of trips.parquet: the model's indices and mode codes, then ids and clock hours

        In a model with VoT bands, also `vot_band`, the traveller's band from 1, as in the names of `trip_matrices`.
        """
        return pd.DataFrame(vars(self._context.trips) | self._trip_columns())

    @property
    def households(self) -> pd.DataFrame:
        """The cars of every household, and its car sufficiency segment, filled by `run()` or a load"""
        ctx = self._context
        return pd.DataFrame({"household_id": ctx.population.household_id, "cars": ctx.cars, "segment": ctx.segment})

    @property
    def persons(self) -> pd.DataFrame:
        """The usual work and school zone ids of every person (-1: none), and who works from home full time

        Where the model has hybrid tiers of work from home, also `wfh_tier`, 1 for full time, 2 onwards the hybrid tiers
        in the order of `work_location.yml` and 0 for everyone else, and `commutes_today`, who goes to their work zone
        on the simulated day. Where `skims.free_parking_column` is set, also `free_parking`, who pays no parking at
        work. Filled by `run()` or `load_long_term_decisions`.
        """
        ctx, zone_ids = self._context, self.zone_ids
        columns = {
            "person_id": ctx.population.person_id,
            "work_zone_id": _ids(zone_ids, ctx.work_zone),
            "school_zone_id": _ids(zone_ids, ctx.school_zone),
            "works_from_home": ctx.work_zone == location.HOME,
        }
        if ctx.coefficients.work_location["work_from_home"]["hybrid"]:
            columns |= {"wfh_tier": ctx.wfh_tier, "commutes_today": location.commutes_today(ctx)}
        if ctx.settings.free_parking_column:
            columns["free_parking"] = parking.free(ctx)
        return pd.DataFrame(columns)

    def trip_matrices(self, period: str, classes: Sequence[str] | None = None) -> dict[str, np.ndarray]:
        """Trip matrices of one period by assignment class, float64 (N, N) over `centroid_ids`

        A class holds the trips of the modes that name it in `assignment` and, for a station-access mode, its trips
        between home and the station where it names it in `access_assignment`. A class that `car_driver` feeds holds
        vehicle trips, one that `car_passenger`, transit, `walk` or `bike` feeds person trips. The `access_assignment`
        of a `kiss_and_ride` mode holds the two trips, from home to the station and back, of the unsimulated driver of
        each leg.

        In a model with VoT bands, where `cost` in departure_mode.yml differs between the income bands, a class that
        `car_driver` feeds comes once per band, as `<class>_vot1`, `<class>_vot2` and, with three bands,
        `<class>_vot3`: the trips of the travellers of each band, their trips to park-and-ride and those of their
        kiss-and-ride drivers included. The other classes come whole.

        Parameters
        ----------
        period : str
            A period of the settings.
        classes : list of str, optional
            The classes to build, by name; all of them by default.

        Returns
        -------
        dict of str to np.ndarray
            The matrix of each class, by name, in the order of `classes`, or by default in the order in which the modes
            of the settings first name them; the matrices of a class by band in the order of the bands.
        """
        return trips.demand(self._context, _index(self.skims.periods, period, "period"), classes)

    def person_logsums(self) -> pd.DataFrame:
        """The expected tours of every person and the utility of a tour, by purpose, which `consumer_surplus` compares

        Expectations on the current skims, lot prices and long-term decisions, with nothing drawn: after `run`,
        `long_term_decisions` or `load_long_term_decisions`, which with `load_state` give them without simulating. It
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

    def accessibility(self) -> pd.DataFrame:
        """The utility of a tour by home zone and logsum segment, in minutes of car time, on the current skims

        That of `person_logsums` for each purpose without a usual location: its tour destination logsum over the
        logsum coefficient, or, for a purpose with `logsum: 0` in tour_destination.yml, the mean of its destination
        logsums over the destination probabilities. It needs no long-term decisions.

        Returns
        -------
        pandas.DataFrame
            `zone_id`, `purpose`, `segment` (the logsum segment of `destination_logsums`) and `minutes`, float32: NaN
            where no destination is within reach.
        """
        self._ready()
        return _welfare.accessibility(self._context)

    def summary(self) -> pd.DataFrame:
        """Tours, trips, distances and parking payments by purpose, mode and period, which [](`~simpletour.compare`)
        compares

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

    def write_outputs(self, folder: str | Path, suffix: str = "", logsums: bool = False, summary: bool = False) -> None:
        """Write tours.parquet, trips.parquet, household_choices.parquet and person_choices.parquet

        `run()` fills what they hold. The tours and trips carry the names of the modes by code (`modes`), the household
        and person choices the seed of the settings.

        Parameters
        ----------
        folder : str or Path
            Created if missing.
        suffix : str
            Added to every file name before `.parquet`, such as "_iter_01".
        logsums : bool
            Also write person_logsums.parquet and zone_accessibility.parquet, the tables of `person_logsums` and
            `accessibility`, from one pass of the logsums. The person logsums carry the digests of the long-term
            decisions and of the destination utilities that `consumer_surplus` compares.
        summary : bool
            Also write summary.parquet, the table of `summary`.
        """
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        modes = {b"modes": json.dumps(self.modes).encode()}
        self._context.tours.to_parquet(folder / f"tours{suffix}.parquet", modes, **self._tour_columns())
        self._context.trips.to_parquet(folder / f"trips{suffix}.parquet", modes, **self._trip_columns())
        frames = {"household_choices": self.households, "person_choices": self.persons}
        if logsums:
            self._ready()
            frames["person_logsums"], frames["zone_accessibility"] = _welfare.tables(self._context)
        if summary:
            frames["summary"] = self.summary()
        seed = {b"seed": str(self.settings.seed).encode()}
        for name, frame in frames.items():
            table = pa.Table.from_pandas(frame, preserve_index=False)
            digests = {str(key).encode(): str(value).encode() for key, value in frame.attrs.items()}
            table = table.replace_schema_metadata(table.schema.metadata | seed | digests)
            pq.write_table(table, folder / f"{name}{suffix}.parquet")

    def save_state(self, folder: str | Path) -> None:
        """Write the skims, the shadow prices and the candidate stations, for `load_state`

        Call it after the skims are set.

        Parameters
        ----------
        folder : str or Path
            Created if missing. It gets the skims folder and state.npz: the seed, the zone and station ids, the shadow
            prices of the usual locations, `lot_price_<mode>` for each parked mode with a capacity and
            `candidates_<mode>` for each station-access mode.
        """
        folder = Path(folder)
        self._set_candidates()
        stations, table = self._context.stations, self.settings.mode_table
        self.skims._save(folder / "skims")
        arrays: dict[str, Any] = {
            "seed": np.uint64(self.settings.seed),
            "zone_id": self.zone_ids,
            "station_id": stations.centroid_id,
            **{f"lot_price_{name}": price for name, price in _lot_prices(table, stations).items()},
            **{f"candidates_{name}": stations.candidates[name] for name in _station_access(table)},
            **self._context.shadow_prices,
        }
        np.savez(folder / "state.npz", **arrays)

    def load_state(self, folder: str | Path, warm_start: bool = False) -> None:
        """Take the skims and shadow prices that `save_state` wrote

        The state must have been saved with the seed of these settings, as a base and its scenarios share their seed.

        Parameters
        ----------
        folder : str or Path
            Folder of the saved state, of a model with the same zones and periods.
        warm_start : bool
            False: take all its skims and candidates, to calibrate on; the stations and transit groups must be the
            same. True: keep this model's skims but take the road skims, which depend on demand, and the shadow prices,
            as a scenario does from its base. Stations are matched by centroid id, and new ones keep their own skims;
            the lots of a parked mode that the state doesn't have keep their prices. Set this model's free-flow road
            skims and its walk and bike distances first: the candidate stations are fixed from them here.
        """
        folder = Path(folder)
        ctx, skims, stations, table = self._context, self.skims, self._context.stations, self.settings.mode_table
        if warm_start:  # only the skims it takes
            saved = {name: np.load(folder / "skims" / f"{name}.npy") for name in ("road", "road_zs", "road_sz")}
        else:
            saved = skims._read(folder / "skims")
        with np.load(folder / "state.npz") as state:
            if not np.array_equal(state["zone_id"], self.zone_ids) or saved["road"].shape != skims.road.shape:
                raise ValueError(f"{folder}: its zones or periods are not those of this model")
            if "transit" in saved and saved["transit"].shape != skims.transit.shape:
                raise ValueError(f"{folder}: its transit periods or groups are not those of this model")
            seed = int(state["seed"])
            if seed != self.settings.seed:
                own = self.settings.seed
                raise ValueError(f"{folder}: saved with seed {seed}, but the seed of the settings is {own}")
            position = pd.Index(state["station_id"]).get_indexer(stations.centroid_id)  # -1: a new station
            known = position >= 0
            if warm_start:
                self._set_candidates()  # from this model's own skims, before the saved ones replace them
                skims.road[:] = saved["road"]
                skims.road_zs[..., known] = saved["road_zs"][..., position[known]]
                skims.road_sz[:, :, known] = saved["road_sz"][:, :, position[known]]
            elif np.array_equal(state["station_id"], stations.centroid_id):
                for name, values in saved.items():
                    setattr(skims, name, values)
                stations.candidates = {name: state[f"candidates_{name}"] for name in _station_access(table)}
            else:
                raise ValueError(f"{folder}: its stations are not those of this model")
            skims.version += 1
            for name, price in _lot_prices(table, stations).items():
                if f"lot_price_{name}" in state:
                    price[known] = state[f"lot_price_{name}"][position[known]]
            ctx.shadow_prices = {name: state[name] for name in ("work", "school") if name in state}
            ctx.current_shadow_prices = False

    def calibrate(self, targets_path: str | Path, max_iterations: int = 10, tolerance: float = 0.01) -> pd.DataFrame:
        """Adjust the coefficients until the model reproduces the targets on the current skims

        Each iteration makes every choice, then adjusts the coefficients of every target:

        - tour frequency constants (or person-type terms) by ln(target / model) over the rate's sensitivity to them;
        - mode constants by the scale of the mode's nest (1 under the root) times ln(target / model), less the same for
          the modes without a target; a share of all tours together (`mode_shares` under `all`) moves the mode's
          constants of every purpose;
        - outbound and return hour terms, and the duration terms of `tour_durations`, likewise, with the time scale in
          place of the nest scale;
        - the constants of working from home and of every hybrid tier alike, by the change of the log-odds of the share
          of workers at home on the day (`work_from_home: {worked_at_home: ...}`);
        - car ownership constants by the same logit update, relative to no car, whose constant stays;
        - the constants of work from home, full time and in each hybrid tier, likewise, relative to commuting every day;
        - stop frequency constants of a leg by the change of the log-odds of a stop on it;
        - the zone constants of a zone target's purposes, in the tour destination and stop location choices, by
          ln(target / model);
        - destination distance terms (for work and education: those of the usual location) are multiplied by
          (model / target) squared, because the mean distance responds weakly to them: the mode logsum also deters
          distance. In large regions it responds more strongly and the square overshoots, so a purpose's exponent is
          halved when its mean distance crosses the target, and doubled back up to 2 while it stays on one side.

        No step is longer than 2 in logs, as a rate near saturation or a value near zero would call for one that
        overshoots. A mode or hour share of exactly zero, which no tour can take, is left alone. A mode that parks takes
        no step up while every open lot of it that some zone has as a candidate has a price: its lots hold the mode's
        tours, and a higher constant would only lower their prices by as much. A purpose's share may then stay below its
        target, as other purposes keep the spaces they hold.

        The alternatives without a target take the share that the targets leave. Where they have none, as with modes
        that are not available, the targets of the others are rescaled to add up to 1.

        Long-term decisions that were loaded stay as they are, and each iteration makes the short-term choices only.
        Targets of car ownership, of work from home and of the distances to work and school raise a ValueError then.

        The model keeps the calibrated coefficients, which `write_coefficients` writes, and the choices of the last
        iteration; `run` it again for their trips.

        Parameters
        ----------
        targets_path : str or Path
            YAML file of targets, as in the Model files section of the documentation
            (https://pedrocamargo.github.io/simpletour/).
        max_iterations : int
            Largest number of adjustments of the coefficients.
        tolerance : float
            Stop once every model value is within this share of its target.

        Returns
        -------
        pandas.DataFrame
            One row per target: measure, purpose ("all" for car ownership and work from home, and for a zone target
            that names none), category (person type or "all", mode, clock hour, leg, number of cars, tier or zone id),
            target, and the initial and final model values.
        """
        self._prepare()
        self._context.trips = Trips.empty(0)
        return _calibration.calibrate(self._context, targets_path, max_iterations, tolerance)

    def write_coefficients(self, folder: str | Path) -> None:
        """Write a copy of the coefficient files that holds the model's current values

        Values that differ from the files of the settings become entries of their purpose; files with such values lose
        their comments.

        Parameters
        ----------
        folder : str or Path
            Created if missing; not the coefficients folder of the settings.
        """
        _calibration.write_coefficients(self._context, folder)

    def read_coefficients(self, folder: str | Path) -> None:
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
        missing = [name for name, road in zip(skims.periods, skims.road, strict=True) if not np.isfinite(road[0]).any()]
        if missing:
            raise ValueError(f"no road skims for {', '.join(missing)}: set them with skims.set_road, or load_state")
        self._set_candidates()
        ctx = self._context
        logsums.reset(ctx)
        ctx.od_terms = None
        ctx.skims_version = skims.version

    def _set_candidates(self) -> None:
        # Once, when the model has skims: fixed, so that the choice sets don't change between runs
        stations, skims = self._context.stations, self.skims
        if not stations.candidates and np.isfinite(skims.road[0, 0]).any():
            stations.set_mode_candidates(self.settings.mode_table, skims.road_zs[0, 0], skims.bike_zs)

    def _tour_columns(self) -> dict[str, np.ndarray]:
        ctx, tours = self._context, self._context.tours
        population, zone_ids, station_ids = ctx.population, self.zone_ids, ctx.stations.centroid_id
        columns = {
            "mode": _codes(self.settings.mode_table, tours.mode),
            "person_id": population.person_id[tours.person_index],
            "household_id": population.household_id[tours.household_index],
            "origin_id": zone_ids[tours.origin],
            "destination_id": zone_ids[tours.destination],
            "stop_out_zone_id": _ids(zone_ids, tours.stop_out_zone),
            "stop_ret_zone_id": _ids(zone_ids, tours.stop_ret_zone),
            "out_station_id": _ids(station_ids, tours.out_station),
            "ret_station_id": _ids(station_ids, tours.ret_station),
            "out_clock_hour": _clock_hours(self.settings, tours.out_hour),
            "ret_clock_hour": _clock_hours(self.settings, tours.ret_hour),
        }
        if ctx.bands > 1:  # the VoT band of each tour's traveller, from 1
            columns["vot_band"] = population.income_band[tours.household_index] + 1
        return columns

    def _trip_columns(self) -> dict[str, np.ndarray]:
        ctx, tours, trip = self._context, self._context.tours, self._context.trips
        columns = {
            "mode": _codes(self.settings.mode_table, trip.mode),
            "person_id": ctx.population.person_id[tours.person_index[trip.tour_index]],
            "household_id": ctx.population.household_id[tours.household_index[trip.tour_index]],
            "origin_id": self.centroid_ids[trip.origin],
            "destination_id": self.centroid_ids[trip.destination],
            "clock_hour": _clock_hours(self.settings, trip.hour),
        }
        if ctx.bands > 1:  # the VoT band of each trip's traveller, from 1
            columns["vot_band"] = ctx.population.income_band[tours.household_index[trip.tour_index]] + 1
        return columns


def read_person_types(
    settings_path: str | Path, households_path: str | Path, persons_path: str | Path, zone_ids: np.ndarray
) -> pd.Series:
    """The person type that a model with these settings gives every person of a synthetic population

    Reads and checks the household and person tables as `DemandModel` does, without coefficients or land use, so that a
    population can be looked at while its model is being built.

    Parameters
    ----------
    settings_path : str or Path
        The settings file, whose school levels and industry sectors the persons are checked against.
    households_path, persons_path : str or Path
        The population tables, Parquet or CSV.
    zone_ids : array of int
        The zones that households may live in.

    Returns
    -------
    pandas.Series
        Categorical, with the model's person types as categories, indexed by person_id.
    """
    landuse = LandUse(np.asarray(zone_ids, np.int64), {})
    settings = load_settings(settings_path)
    population = Population.read(Path(households_path), Path(persons_path), landuse, settings)
    types = pd.Categorical.from_codes(population.person_type, categories=settings.person_types)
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
    """Clock hours 0..23 of hour indices, which count from `day_start`"""
    return ((hour.astype(np.int16) + settings.day_start) % terms.HOURS).astype(np.int8)


def _codes(table: ModeTable, mode: np.ndarray) -> np.ndarray:
    """The codes of the modes of tours or trips, from their rows in the table; -1 where the row is -1"""
    return np.append(table.code, -1).astype(np.int8)[mode]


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
