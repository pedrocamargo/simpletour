"""The visitor model: synthetic visitor parties through the steps of the demand model, and their gateway trips."""

from __future__ import annotations

import copy
import dataclasses
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from simpletour import _scenarios
from simpletour import _terms as terms
from simpletour._context import ModelContext
from simpletour._data.containers import Trips
from simpletour._data.landuse import LandUse
from simpletour._data.settings import Coefficients, Settings, _read_yaml, check_mapping, load_coefficients
from simpletour._data.skims import SkimStore, _index
from simpletour._model import DemandModel, _clock_hours, _named
from simpletour._steps import parking
from simpletour.visitors import _calibration, _files, _gateways, _parties

if TYPE_CHECKING:
    from collections.abc import Callable

    from aequilibrae.matrix import AequilibraeMatrix


class VisitorModel(DemandModel):
    """The demand model of the visitors of a region on one day: synthetic parties, their tours and trips, and the trips
    of those who arrive or leave through a gateway

    A party is the unit of every choice: its members travel together. Its steps and coefficient files are those of
    [](`~simpletour.DemandModel`), with the segments and day visitors of visitors.yml as person types and the choice of
    cars of car_ownership.yml as that of a hire car (or of having a car). Set the level of service with the setters of
    `skims`, then `run` the model.

    Parameters
    ----------
    settings_path : str or Path
        A settings file as `DemandModel` reads it, with the visitors' purposes, none with a usual location, and modes,
        none with station access. Its `inputs.households`, `inputs.persons`, `population` and `long_term_decisions` are
        not read. Its `coefficients` folder holds visitors.yml besides the coefficient files; work_location.yml and
        school_location.yml are not needed.
    skims : SkimStore, optional
        The `skims` of another model, such as that of the residents, to share: of the same centroids, periods and
        transit groups.
    threads : int, optional
        The threads of the steps, in place of the settings' `threads`.
    """

    def __init__(
        self, settings_path: str | Path, *, skims: SkimStore | None = None, threads: int | None = None
    ) -> None:
        settings = _files.load_visitor_settings(Path(settings_path).resolve())
        if threads is not None:
            settings = dataclasses.replace(settings, threads=threads)
        if any(settings.usual_location):
            where = f"{settings.file}: purposes"
            raise ValueError(f"{where}: visitors have no usual location; name a purpose of business trips business")
        if any(settings._mode_table.stations):
            raise ValueError(f"{settings.file}: modes: visitors have no modes with station access")

        landuse = LandUse.read(settings.landuse_sources)
        self._visitors, coefficients, self._table, population = self._read(settings, landuse)
        self._loaded = copy.deepcopy(_calibrated(self._visitors))
        self._open(settings, landuse, coefficients, population, skims)
        self._gateway = Trips.empty(0)
        if skims is not None:
            periods = tuple(period.name for period in settings.periods)
            groups = settings._mode_table.transit_groups
            found = (skims.periods, skims.transit_periods, skims.transit_groups, skims._ratio)
            if (
                found != (periods, settings.transit_periods, groups, settings.intrazonal_ratio)
                or not np.array_equal(skims._transit_period_of, settings._transit_period_of)
                or not np.array_equal(skims.centroid_ids, self.centroid_ids)
            ):
                differ = "centroids, periods, transit periods, transit groups or intrazonal ratio"
                raise ValueError(f"skims: of other {differ} than the visitor settings")
            stations = self._context.stations  # none of the visitors', while shared skims may hold the residents'
            stations.capacity = stations.daily_cost = stations.shadow_price = np.zeros((0, skims._road_zs.shape[3]))

    def __repr__(self) -> str:
        parties, tours = len(self._table), len(self._context.tours)
        return f"VisitorModel({parties:,} parties, {tours:,} tours, {len(self._context.trips):,} trips)"

    @staticmethod
    def _read(
        settings: Settings, landuse: LandUse
    ) -> tuple[_files.Visitors, Coefficients, pd.DataFrame, _parties.Parties]:
        """visitors.yml and the coefficient files of the settings' folder, the parties and their population"""
        if (settings.coefficients_folder / "out_of_home.yml").exists():
            raise ValueError("out_of_home.yml: visitors make no out-of-home tours: take it out of their coefficients")
        path = settings.coefficients_folder / _files.FILE
        visitors = _files.parse(check_mapping(_read_yaml(path), _files.FILE), settings, landuse)
        if visitors.names != list(settings.person_types):
            names = ", ".join(settings.person_types)
            raise ValueError(f"{_files.FILE}: segments: a model of the segments {names} can't take others")
        # The columns that the coefficient files may name are checked on the population of the day
        table = _parties.synthesise(visitors, settings, landuse)
        population = _parties.population(table, visitors, settings, landuse)
        persons = pd.DataFrame(index=range(len(population.person_id)))
        coefficients = load_coefficients(settings, landuse, frames=(pd.DataFrame(population.hh_columns), persons))
        if visitors.value_of_time is not None:  # the cost of every purpose from its car time
            departure = coefficients.departure_mode
            cost = departure.mode_terms[:, terms.MODE_TERMS.index("car_time")] * 60 / visitors.value_of_time
            departure.mode_terms[:, terms.MODE_TERMS.index("cost")] = cost
            departure.cost_by_band = np.repeat(cost[:, None], departure.cost_by_band.shape[1], axis=1)
        return visitors, coefficients, table, population

    def _new_parties(self, synthesised: tuple[pd.DataFrame, _parties.Parties] | None = None) -> None:
        """Synthesise the parties again, or take those `synthesised`, and drop the choices"""
        ctx = self._context
        if synthesised is None:
            table = _parties.synthesise(self._visitors, ctx.settings, ctx.landuse)
            synthesised = table, _parties.population(table, self._visitors, ctx.settings, ctx.landuse)
        self._table, population = synthesised
        self._context = ModelContext(
            ctx.settings,
            ctx.coefficients,
            ctx.landuse,
            population,
            ctx.skims,
            ctx.stations,
            ctx.centroid_ids,
            ctx.zone_fares,
        )
        self._gateway = Trips.empty(0)

    def run_short_term(self) -> None:
        """The tours, their destinations, departure times, modes and stops, the trips and the gateway trips"""
        super().run_short_term()
        self.choose_gateway_trips()

    def choose_gateway_trips(self) -> None:
        """The mode and hour of the trips of the parties that arrive or leave through a gateway

        `choose_tours`, `choose_departure_and_mode` and `run_long_term` drop them: call this after those.
        """
        self._ready()
        self._gateway = _gateways.choose(self._context, self._visitors, self._table)

    def _step(self, name: str, step: Callable[[ModelContext], object]) -> None:
        if name == "departure_mode":
            self._gateway = Trips.empty(0)
        super()._step(name, step)

    def _drive(self, driver: Callable[..., None], *names: str) -> None:
        self._gateway = Trips.empty(0)
        super()._drive(driver, *names)

    @property
    def parties(self) -> pd.DataFrame:
        """The parties of the day, one row each

        `party_id`; `zone_id`, the lodging zone (the gateway's for day visitors); `segment` (for day visitors, their
        entry), `party_type`, `adults`, `children`, `party_size`, `lodging`, `nights` and `income`; `arrival_gateway`
        and `departure_gateway`, missing for those that neither arrive nor leave and for day visitors; and, after `run`
        or `run_long_term`, `cars`, those hired or brought.
        """
        table = self._table
        columns = {
            "party_id": table.party_id,
            "zone_id": table.home_zone_id,
            "segment": table.segment,
            "party_type": table.party_type,
            "adults": table.adults,
            "children": table.children,
            "party_size": table.adults + table.children,
            "lodging": table.lodging,
            "nights": table.nights,
            "income": table.income,
            "arrival_gateway": table.arrival_gateway,
            "departure_gateway": table.departure_gateway,
        }
        if self._context.cars.size:
            columns["cars"] = self._context.cars
        return pd.DataFrame(columns)

    def _tour_columns(self) -> dict[str, Any]:
        columns = super()._tour_columns()
        ctx = self._context
        party = ctx.tours.person_index
        own = {
            "tour_id": columns["tour_id"],
            "party_id": columns["person_id"],
            "segment": _named(ctx.population.person_type[party], ctx.settings.person_types),
            "party_size": ctx.population.hh_size[party],
        }
        drop = ("tour_id", "person_id", "household_id", "income_band")
        return own | {name: value for name, value in columns.items() if name not in drop}

    def _all_trips(self) -> tuple[Trips, np.ndarray, np.ndarray, np.ndarray]:
        """The trips of the tours, then the gateway trips, with the party's index as `tour_index`; their tour ids, -1
        for the gateway trips; and the party size and vehicles of each"""
        ctx, tour = self._context, self._context.trips
        tour_id = np.concatenate([ctx.tours.tour_id[tour.tour_index], np.full(len(self._gateway), -1, np.int64)])
        tour = dataclasses.replace(tour, tour_index=ctx.tours.person_index[tour.tour_index])
        parts = (tour, self._gateway)
        trips = Trips(*(np.concatenate([getattr(t, f.name) for t in parts]) for f in dataclasses.fields(Trips)))
        size = ctx.population.hh_size[trips.tour_index]
        vehicles = self._visitors.vehicles(trips.mode, size, trips.assignment_class).astype(np.int16)
        return trips, tour_id, size, vehicles

    def _trip_columns(self) -> dict[str, Any]:
        ctx = self._context
        trips, tour_id, size, vehicles = self._all_trips()
        settings, party = ctx.settings, trips.tour_index
        purposes, n = settings.purposes, len(settings.purposes)
        names = list(self._visitors.gateways)
        gateway = np.full(len(trips), -1)
        for leg, direction in enumerate(_files.LEGS):
            at = trips.purpose == n + leg
            gateway[at] = pd.Index(names).get_indexer(self._table[f"{direction}_gateway"].to_numpy()[party[at]])
        return {
            "trip_id": trips.trip_id,
            "tour_id": tour_id,
            "party_id": ctx.population.person_id[party],
            "segment": _named(ctx.population.person_type[party], settings.person_types),
            "purpose": _named(trips.purpose, [*purposes, *_files.LEGS]),
            "mode": _named(trips.mode, settings._mode_table.names),
            "leg": trips.leg,
            "origin_id": self.centroid_ids[trips.origin],
            "destination_id": self.centroid_ids[trips.destination],
            "dest_purpose": _named(
                np.where(trips.dest_purpose >= 0, trips.dest_purpose, n), [*purposes, "lodging", "gateway"]
            ),
            "period": _named(trips.period, [period.name for period in settings.periods]),
            "hour": _clock_hours(settings, trips.hour),
            "assignment_class": _named(trips.assignment_class.astype(np.int16) - 1, settings._mode_table.classes),
            "party_size": size,
            "vehicles": vehicles,
            "gateway": _named(gateway, names),
        }

    def trip_matrices(
        self, period: str, classes: Sequence[str] | None = None, *, by_vot_band: bool = False
    ) -> AequilibraeMatrix:
        """Trip matrices of one period by assignment class, float64 over `centroid_ids`, gateway trips included

        A trip of a car_driver or car_passenger mode counts its party's vehicles, the party size over the seats of a
        vehicle (`seats` in visitors.yml), rounded up; other trips count the persons of the party. The modes of
        `empty_running` in visitors.yml add their share of those vehicles from the destination back to the origin.

        Parameters
        ----------
        period : str
            A period of the settings.
        classes : list of str, optional
            The classes to build, by name, such as those of the residents' model, to add to its matrices; a class that
            no visitor mode names is empty. All of the visitors' by default.
        by_vot_band : bool
            As `DemandModel.trip_matrices` takes it; visitors have one VoT band, so it changes nothing, and a class of a
            band, such as `car_vot1`, is an error.
        """
        from aequilibrae.matrix import AequilibraeMatrix

        table = self.settings._mode_table
        p = _index(self.skims.periods, period, "period")
        names = table.classes if classes is None else classes
        if banded := [name for name in names if name not in table.classes and name[:-1].endswith("_vot")]:
            message = f"trip_matrices: visitors have no VoT bands, so no {banded[0]!r}"
            raise ValueError(f"{message}: add their {banded[0][:-5]!r} to one of the bands")
        trips, _, size, vehicles = self._all_trips()
        weight = np.where(self._visitors.seats[trips.mode] > 0, vehicles, size)
        empty = vehicles * self._visitors.empty_running[trips.mode]
        cores = {}
        for name in names:
            matrix = cores[name] = np.zeros((len(self.centroid_ids),) * 2)
            if name in table.classes:
                rows = (trips.period == p) & (trips.assignment_class == table.classes.index(name) + 1)
                np.add.at(matrix, (trips.origin[rows], trips.destination[rows]), weight[rows])
                np.add.at(matrix, (trips.destination[rows], trips.origin[rows]), empty[rows])
        out = AequilibraeMatrix(index=self.centroid_ids)
        out.update(cores)
        return out

    def person_logsums(self) -> pd.DataFrame:
        """`DemandModel.person_logsums` with a row per party, whose `<purpose>_tours` are those of its persons

        So `consumer_surplus` weighs parties by their size; its `excluded` counts parties.
        """
        frame = super().person_logsums()
        for purpose in self.settings.purposes:
            frame[f"{purpose}_tours"] *= self._context.population.hh_size
        return frame

    def summary(self) -> pd.DataFrame:
        """The columns of `DemandModel.summary`, of visitors: `tours` and `trips` of persons, `person_km`, `vehicle_km`
        and `parking_paid` of vehicles, and `empty_vehicle_km`, that of the vehicles that run back empty
        (`empty_running` in visitors.yml) and that `vehicle_km` leaves out; by purpose (with `arrival` and `departure`,
        of the gateway trips), mode and period"""
        ctx = self._context
        settings, tours = ctx.settings, ctx.tours
        names = (
            [*settings.purposes, *_files.LEGS],
            settings._mode_table.names,
            [period.name for period in settings.periods],
        )
        shape = tuple(map(len, names))

        def total(purpose, mode, period, weights) -> np.ndarray:
            return np.bincount(np.ravel_multi_index((purpose, mode, period), shape), weights, np.prod(shape))

        trips, _, size, vehicles = self._all_trips()
        every = copy.copy(ctx)
        every.trips = trips
        km = _scenarios._trip_km(every)
        every.trips = dataclasses.replace(trips, origin=trips.destination, destination=trips.origin)
        km_back = _scenarios._trip_km(every)
        empty = vehicles * self._visitors.empty_running[trips.mode]
        by_trip = trips.purpose, trips.mode, trips.period
        by_tour = tours.purpose, tours.mode, tours.out_period
        party = ctx.population.hh_size[tours.person_index]
        seats = np.maximum(self._visitors.seats[tours.mode], 1)
        frame = pd.MultiIndex.from_product(names, names=_scenarios.KEYS).to_frame(index=False)
        frame["tours"] = total(*by_tour, party)
        frame["trips"] = total(*by_trip, size)
        frame["person_km"] = total(*by_trip, size * km)
        frame["vehicle_km"] = total(*by_trip, vehicles * km)
        frame["empty_vehicle_km"] = total(*by_trip, empty * km_back)
        frame["parking_paid"] = total(*by_tour, parking.paid(ctx, tours) * -(-party // seats))
        return frame

    def write_outputs(
        self, folder: str | Path, *, iteration: int | None = None, logsums: bool = False, summary: bool = False
    ) -> None:
        """Write visitor_parties.parquet, visitor_tours.parquet and visitor_trips.parquet, the tables of `parties`,
        `tours` and `trips`, with the seed of the settings in their metadata

        Parameters
        ----------
        folder : str or Path
            Created if missing.
        iteration : int, optional
            That of a feedback loop, added to every file name as `_iter_<nn>`, such as visitor_trips_iter_01.parquet.
        logsums : bool
            Not used: visitors have no logsum tables.
        summary : bool
            Also write visitor_summary.parquet, the table of `summary`.
        """
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        suffix = "" if iteration is None else f"_iter_{iteration:02d}"
        tables = {"parties": self.parties, "tours": self.tours, "trips": self.trips}
        if summary:
            tables["summary"] = self.summary()
        for name, frame in tables.items():
            table = pa.Table.from_pandas(frame, preserve_index=False)
            table = table.replace_schema_metadata(table.schema.metadata | {b"seed": str(self.settings.seed).encode()})
            pq.write_table(table, folder / f"visitor_{name}{suffix}.parquet")

    def elasticities(
        self, tests: Sequence[str] | None = None, *, change: float = 0.1, long_term: bool = False
    ) -> pd.DataFrame:
        gateway = self._gateway
        try:
            return super().elasticities(tests, change=change, long_term=long_term)
        finally:
            self._gateway = gateway

    def calibrate(self, targets_path: str | Path, *, max_iterations: int = 10, tolerance: float = 0.01) -> pd.DataFrame:
        """Adjust the parties and coefficients until the model reproduces the targets on the current skims, and run it

        Besides the measures of `DemandModel.calibrate`, which count persons here, the targets file may hold
        `visitor_totals` by segment or day visitors, `visitor_counts` by zone or district and `gateway_trips` by
        gateway and direction, as the page Visitors of the documentation describes
        (https://pedrocamargo.github.io/simpletour/files/visitors.html). A `gateway_trips` target on car_driver moves
        who has a car in the `gateway_car` segments, through the `gateway_car` column of car_ownership.yml. The choices
        and the gateway trips are calibrated in turn until neither moves, up to `max_iterations` times.

        Returns
        -------
        pandas.DataFrame
            One row per target: `measure`, `purpose` (the segment of `visitor_totals`, the gateway of `gateway_trips`),
            `category`, `target`, `goal` (as in `DemandModel.calibrate`), and the `initial` and `final` model values.
            With `gateway_trips`, rows of measure `car_share`, without a target, give the share of the parties of each
            segment and entry of day visitors that have a car. Its `attrs["history"]` holds the values of every
            iteration of the choices, in their rows.
        """
        return _calibration.calibrate(self, targets_path, max_iterations, tolerance)

    def _visitors_file(self) -> dict:
        """visitors.yml with the calibrated values"""
        current = _calibrated(self._visitors)
        if current == self._loaded:
            return self._visitors.raw
        raw = copy.deepcopy(self._visitors.raw)
        raw["nights"], raw["zone_factors"] = current["nights"], current["zone_factors"]
        for key in ("day_visitors", "gateways"):
            for name, values in current[key].items():
                raw[key][name] |= values
        return raw

    @property
    def coefficients(self) -> dict[str, dict]:
        """The coefficient files by name, visitors.yml among them, as YAML data with the model's current values"""
        return super().coefficients | {"visitors": self._visitors_file()}

    def write_coefficients(self, folder: str | Path) -> None:
        """Write the coefficient files and visitors.yml with the model's current values

        As `DemandModel.write_coefficients`; a `value_of_time` in visitors.yml still sets the cost coefficient.
        """
        raw = self._visitors_file()
        super().write_coefficients(folder)
        if raw != self._visitors.raw:
            text = yaml.safe_dump(raw, sort_keys=False, default_flow_style=None, width=120)
            (Path(folder) / _files.FILE).write_text(text, encoding="utf-8")

    def load_coefficients(self, folder: str | Path) -> None:
        """Take the coefficient files and visitors.yml of a folder in place of those of the settings

        The parties are synthesised again and the choices dropped. visitors.yml must have the model's segments.
        """
        ctx = self._context
        settings = dataclasses.replace(ctx.settings, coefficients_folder=Path(folder))
        self._visitors, ctx.coefficients, table, population = self._read(settings, ctx.landuse)
        self._loaded = copy.deepcopy(_calibrated(self._visitors))
        ctx.settings = settings
        self._new_parties((table, population))


def _calibrated(visitors: _files.Visitors) -> dict:
    """The values of visitors.yml that calibration moves, as the file holds them"""

    def numbers(values: dict) -> dict:
        return {key: float(value) for key, value in values.items()}

    return {
        "nights": numbers(visitors.nights),
        "zone_factors": numbers(visitors.zone_factors),
        "day_visitors": {name: {"persons": float(entry["persons"])} for name, entry in visitors.day_visitors.items()},
        "gateways": {
            name: {
                "arrivals": float(gateway["arrivals"]),
                "departures": float(gateway["departures"]),
                "modes": numbers(gateway["modes"]),
            }
            for name, gateway in visitors.gateways.items()
        },
    }
