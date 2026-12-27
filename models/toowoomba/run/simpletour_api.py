"""The only module of the model's code that imports SimpleTour: what the rest needs of it, under its own names.

A new version of SimpleTour changes this module, the settings and coefficient files, and nothing else.

Matrices are over `centroid_ids`, the zones and then the centroids of the centroids table (stations, external stations),
in one order everywhere. The model's skim store holds the zones and its stations (`skim_ids`) alone. The run code holds
them as arrays; this module makes the AequilibraE matrices that SimpleTour takes and gives.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import yaml
from aequilibrae.matrix import AequilibraeMatrix

from simpletour import DemandModel, compare, consumer_surplus
from simpletour import check_model as _check_model
from simpletour import read_person_types as _read_person_types

ROAD_FIELDS = ("time", "distance", "toll")  # minutes, km and currency by car
TRANSIT_FIELDS = ("ivt", "wait", "walk", "boardings")  # minutes, and a count
ACTIVE_FIELDS = ("walk_distance", "bike_distance")  # km
STATION_KINDS = ("park_and_ride", "kiss_and_ride", "bike_and_ride")
TRANSIT_KINDS = ("transit", *STATION_KINDS)
LOG_NAME = "simpletour"  # the logger that the model and the run code write to


@dataclass(frozen=True)
class Period:
    """A period of the settings"""

    name: str
    start: int  # clock hour
    transit_period: str


@dataclass(frozen=True)
class Mode:
    """A mode of the settings"""

    name: str  # the `mode` of the tours and trips
    code: int  # its code in the settings
    kind: str
    assignment: str | None  # assignment class of its trips; of its transit trips for a station-access mode
    access_assignment: str | None  # of the trips between home and the station


class Model:
    """A SimpleTour demand model

    Parameters
    ----------
    settings_path
        The model's settings file.
    coefficients, threads
        In place of those of the settings.
    """

    def __init__(self, settings_path: str | Path, coefficients: str | Path | None = None, threads: int | None = None):
        settings_path = Path(settings_path).resolve()
        content = yaml.safe_load(settings_path.read_text(encoding="utf-8"))
        self.raw = DemandModel(settings_path, threads=int(threads) if threads else None)
        if coefficients:
            self.raw.load_coefficients(coefficients)
        self.settings_path = settings_path
        self.content = content
        settings = self.raw.settings
        self.transit_periods = list(settings.transit_periods)
        self.periods = [Period(p.name, p.start, p.transit_period) for p in settings.periods]
        self.day_start = int(settings.day_start)
        self.hour_period = np.zeros(24, np.int8)  # period position of each hour from day_start
        for i, period in enumerate(settings.periods):
            first, after = ((hour - self.day_start) % 24 for hour in (period.start, period.end))
            self.hour_period[first : after or 24] = i
        self.purposes = list(settings.purposes)
        self.reference_period = [p.name for p in settings.periods].index(settings.reference_period)
        self.intrazonal_ratio = float(settings.intrazonal_ratio)
        self.seed = int(settings.seed)

        def named(value) -> str | None:  # a class that a mode doesn't have is missing in the table
            return value if isinstance(value, str) else None

        self.modes = [
            Mode(name, int(m.code), m.kind, named(m.assignment), named(m.access_assignment))
            for name, m in self.raw.modes.iterrows()
        ]
        self.zone_ids = np.asarray(self.raw.zone_ids, np.int64)
        self.centroid_ids = np.asarray(self.raw.centroid_ids, np.int64)
        self.station_ids = np.asarray(self.raw.station_ids, np.int64)
        self.skim_ids = np.concatenate([self.zone_ids, self.station_ids])
        files = settings_path.parent
        inputs = content["inputs"]
        self.households_path = (files / inputs["households"]).resolve()
        self.persons_path = (files / inputs["persons"]).resolve()
        # where the tables of the inputs are, for those that only the run code reads (the external stations)
        landuse = inputs["landuse"] if isinstance(inputs["landuse"], list) else [inputs["landuse"]]
        named = [entry for entry in [*landuse, inputs.get("centroids")] if isinstance(entry, str)]
        folders = [(files / entry).resolve().parent for entry in named] + [(files.parent / "inputs").resolve()]
        self.input_folders = list(dict.fromkeys(folders))
        self.coefficients_folder = (files / content["coefficients"]).resolve()

    # -- What the settings declare --------------------------------------------------------------------------------

    @property
    def landuse(self) -> pd.DataFrame:
        """The numeric columns of the land use, by zone id"""
        return self.raw.landuse

    @property
    def classes(self) -> list[str]:
        """The assignment classes of the modes, in the order in which the modes first name them"""
        named = [c for mode in self.modes for c in (mode.assignment, mode.access_assignment) if c]
        return list(dict.fromkeys(named))

    @property
    def road_classes(self) -> list[str]:
        """The classes of vehicle trips: those of car_driver modes, and of the drive to park-and-ride and
        kiss-and-ride stations"""
        used = {mode.assignment for mode in self.modes if mode.kind == "car_driver"}
        used |= {m.access_assignment for m in self.modes if m.kind in ("park_and_ride", "kiss_and_ride")}
        return [name for name in self.classes if name in used]

    @property
    def transit_classes(self) -> list[str]:
        """The classes of transit person trips"""
        used = {mode.assignment for mode in self.modes if mode.kind in TRANSIT_KINDS}
        return [name for name in self.classes if name in used]

    @property
    def resident_road_classes(self) -> list[str]:
        """The names of the matrices of the residents' vehicle trips: `road_classes`, each by value-of-time band where
        `cost` differs between the income bands"""
        bands = self.raw.vot_bands
        if bands == 1:
            return self.road_classes
        return [f"{name}_vot{band + 1}" for name in self.road_classes for band in range(bands)]

    def vehicle_trips(self, period: str) -> dict[str, np.ndarray]:
        """The residents' vehicle trips of a period between `centroid_ids`, by `resident_road_classes`"""
        return self.trip_matrices(period, classes=self.road_classes)

    def transit_trips(self, period: str) -> np.ndarray:
        """Person trips by public transport of a period between `centroid_ids`, whatever the access"""
        return sum(self.trip_matrices(period, classes=self.transit_classes).values())

    @property
    def has_transit(self) -> bool:
        return any(mode.kind in TRANSIT_KINDS for mode in self.modes)

    @property
    def transit_groups(self) -> list[str]:
        return list(self.raw.skims.transit_groups)

    def mode_names(self, kind: str) -> list[str]:
        """The names of the modes of a kind"""
        return [mode.name for mode in self.modes if mode.kind == kind]

    def clock(self, period: int) -> str:
        """The hours of a period, such as 7:00 to 8:00"""
        hours = np.flatnonzero(self.hour_period == period) + self.day_start
        return f"{hours[0] % 24}:00 to {(hours[-1] + 1) % 24}:00"

    # -- Skims ----------------------------------------------------------------------------------------------------

    def _matrix(self, cores: dict[str, np.ndarray]) -> AequilibraeMatrix:
        """Arrays over `centroid_ids` as an AequilibraE matrix, which SimpleTour takes"""
        matrix = AequilibraeMatrix(index=self.centroid_ids)
        matrix.update(cores)
        return matrix

    def _skim_position(self) -> np.ndarray:
        """Where the `skim_ids` are among the `centroid_ids`"""
        return pd.Index(self.centroid_ids).get_indexer(self.skim_ids)

    def set_road(
        self, period: str, skims: dict[str, np.ndarray], weight: float = 1.0, demand: np.ndarray | None = None
    ) -> float:
        """Set or average in the road skims of a period, over `centroid_ids`; return the change of car times"""
        trips = None if demand is None else self._matrix({"car": demand})
        return self.raw.skims.set_road(period, self._matrix(skims), weight=weight, demand=trips)

    def set_transit(self, transit_period: str, skims: dict[str, np.ndarray], group: str | None = None) -> None:
        self.raw.skims.set_transit(transit_period, self._matrix(skims), group=group)

    def set_active(self, walk_distance: np.ndarray, bike_distance: np.ndarray) -> None:
        self.raw.skims.set_active(self._matrix({"walk_distance": walk_distance, "bike_distance": bike_distance}))

    def road_time(self, period: int) -> np.ndarray:
        """The car minutes of a period between zones, as the demand has them"""
        zones = len(self.zone_ids)
        return np.asarray(self.raw.skims.get_road(self.periods[period].name)["time"])[:zones, :zones]

    def _over_skim_ids(self, matrix: AequilibraeMatrix, fields: tuple[str, ...]) -> np.ndarray:
        at = np.ix_(self._skim_position(), self._skim_position())
        return np.stack([np.asarray(matrix[name])[at] for name in fields])

    def road_skims(self, period: int) -> np.ndarray:
        """(time, distance, toll) of a period over `skim_ids`; not finite between stations, which the model lacks"""
        return self._over_skim_ids(self.raw.skims.get_road(self.periods[period].name), ROAD_FIELDS)

    def transit_skims(self, transit_period: str, group: str | None = None) -> np.ndarray:
        """(ivt, wait, walk, boardings) of a transit period and group over `skim_ids`; 0 between stations"""
        return self._over_skim_ids(self.raw.skims.get_transit(transit_period, group), TRANSIT_FIELDS)

    def active_skims(self) -> np.ndarray:
        """(walk, bike) distances between zones, km"""
        zones, matrix = len(self.zone_ids), self.raw.skims.get_active()
        return np.stack([np.asarray(matrix[name])[:zones, :zones] for name in ACTIVE_FIELDS])

    # -- Choices --------------------------------------------------------------------------------------------------

    def run(self) -> None:
        self.raw.run()

    def trip_matrices(self, period: str, classes: list[str] | None = None) -> dict[str, np.ndarray]:
        """Trips of a period by assignment class over `centroid_ids`; a car class comes by value-of-time band where
        `cost` differs between income bands"""
        matrix = self.raw.trip_matrices(period, classes=classes, by_vot_band=True)
        return {name: np.array(matrix[name]) for name in matrix}

    @property
    def trips(self) -> pd.DataFrame:
        return self.raw.trips

    @property
    def tours(self) -> pd.DataFrame:
        return self.raw.tours

    @property
    def persons(self) -> pd.DataFrame:
        return self.raw.persons

    @property
    def households(self) -> pd.DataFrame:
        return self.raw.households

    def write_outputs(self, folder: str | Path, suffix: str = "") -> None:
        """tours, trips, household_choices, person_choices and summary, Parquet, with `suffix` in their names"""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=folder) as temporary:  # SimpleTour names iterations `_iter_<nn>`
            self.raw.write_outputs(temporary, summary=True)
            for file in Path(temporary).glob("*.parquet"):
                file.replace(folder / f"{file.stem}{suffix}.parquet")

    # -- State, calibration and analysis --------------------------------------------------------------------------

    def save_state(self, path: str | Path) -> None:
        """Save the shadow prices and station candidates, but no skims, to `path`, a .npz file"""
        self.raw.save_state(path)

    def load_state(
        self,
        path: str | Path,
        road: list[np.ndarray],
        transit: list[np.ndarray] | None = None,
        active: np.ndarray | None = None,
        warm_start: bool = False,
    ) -> None:
        """Give the model the skims of a run and the shadow prices of `path`

        `road` has (time, distance, toll) over `skim_ids` for each period; `transit` (ivt, wait, walk, boardings) for
        each transit period of each group in turn; `active` (walk, bike) between zones. With `warm_start`, only the
        road skims and the shadow prices, and the run may have had other stations, which are matched by id. A warm
        start needs the model's own free-flow road skims and distances set first: its candidate stations come from them.
        """
        self.raw.load_state(path, warm_start=warm_start)
        # The skims go in as they were stored (`skims.load`), not through the setters, which would make the values
        # within a zone again from those between zones and so change them after averaging
        skims, at, zones = self.raw.skims, self._skim_position(), slice(len(self.zone_ids))
        with TemporaryDirectory() as temporary:
            temporary = Path(temporary)
            skims.save(temporary)

            def replace(name: str, matrix: AequilibraeMatrix, fields: tuple[str, ...], values, rows) -> None:
                for field, block in zip(fields, values, strict=True):
                    full = np.array(matrix[field])
                    full[rows] = block
                    matrix[field] = full
                matrix.save_as_omx(temporary / f"{name}.omx", mode="w")

            stations = np.ix_(at, at)
            for period, values in zip(self.periods, road, strict=True):
                replace(f"road_{period.name}", skims.get_road(period.name), ROAD_FIELDS, values, stations)
            if not warm_start and transit is not None:
                names = [(group, tp) for group in self.transit_groups for tp in self.transit_periods]
                for (group, tp), values in zip(names, transit, strict=True):
                    replace(f"{group}_{tp}", skims.get_transit(tp, group), TRANSIT_FIELDS, values, stations)
            if not warm_start and active is not None:
                replace("active", skims.get_active(), ACTIVE_FIELDS, active, (zones, zones))
            skims.load(temporary)

    def load_long_term_decisions(self, households: str | Path, persons: str | Path) -> None:
        self.raw.load_long_term_decisions(households, persons)

    def calibrate(self, targets_path: str | Path, max_iterations: int, tolerance: float = 0.01) -> pd.DataFrame:
        return self.raw.calibrate(targets_path, max_iterations=max_iterations, tolerance=tolerance)

    def load_coefficients(self, folder: str | Path) -> None:
        self.raw.load_coefficients(folder)

    def write_coefficients(self, folder: str | Path) -> None:
        """Write the model's coefficients to a folder, which may be the one it read them from"""
        self.raw.write_coefficients(folder)

    def summary(self) -> pd.DataFrame:
        return self.raw.summary()

    def elasticities(self, long_term: bool = False) -> pd.DataFrame:
        return self.raw.elasticities(long_term=long_term)

    def person_logsums(self) -> pd.DataFrame:
        return self.raw.person_logsums()


def check_model(settings_path: str | Path, population: bool = True) -> pd.DataFrame:
    """SimpleTour's warnings on parameters that load but are implausible: file, key, value and message"""
    return _check_model(settings_path, population=population)


def person_types(settings_path: str | Path) -> pd.Series:
    """The person type that the model gives every person of the population that its settings name"""
    return _read_person_types(settings_path)


def compare_runs(base, scenario, by: tuple[str, ...] = ("mode",)) -> pd.DataFrame:
    """Differences of two summaries (or models, or summary.parquet files)"""
    return compare(base, scenario, by=by)


def welfare(base: Model, scenario: Model, by: tuple[str, ...] = ("income_band", "purpose")) -> pd.DataFrame:
    """Consumer surplus of a scenario against its base, by logsums and the rule of half"""
    return consumer_surplus(base.raw, scenario.raw, by=by)


def estimation():
    """SimpleTour's estimation module, for the estimation scripts, which need Biogeme"""
    import simpletour.estimation

    return simpletour.estimation
