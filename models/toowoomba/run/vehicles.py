"""The vehicles that residents don't drive: external trips, commercial vehicles within the study area, and others given.

The `vehicles` section of `assignment.yml` lists their classes and where they come from:

- `external`: the parameters of the external trips (`external.yml`), made once in a run, on free-flow times;
- `commercial`: those of the commercial vehicles (`commercial.yml`), distributed in every iteration on the times of the
  feedback loop;
- `matrices`: an OMX file per period, with `{period}` in its name, of other vehicles that are taken as they are.

`external.yml` comes in two forms, told apart by its `through` key: the name of a table of the trips that pass from one
station to another, or the parameters that make them (see `ExternalTrips`).
"""

from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from aequilibrae.distribution import GravityApplication, SyntheticGravityModel
from aequilibrae.matrix import AequilibraeMatrix


class OtherVehicles:
    """The vehicles of each period besides the residents' cars, by class, between the model's centroids

    Parameters
    ----------
    model
        The demand model.
    settings
        The `vehicles` section of `assignment.yml`, empty for none.
    folder
        Folder of the paths of that section.
    minutes
        Free-flow car times between the centroids.
    """

    def __init__(self, model, settings: dict, folder: Path, minutes: np.ndarray) -> None:
        self.model = model
        self.classes = list(settings.get("classes", {}))
        path = settings.get("commercial")
        self.commercial = CommercialVehicles(model, folder / path) if path else None
        made = list(self.commercial.ends) if self.commercial else []
        self.fixed: list[dict[str, np.ndarray]] = [{} for _ in model.periods]
        if settings.get("external"):
            self.fixed = ExternalTrips(model, folder / settings["external"]).trips(minutes)
        if settings.get("matrices"):
            for period, trips in zip(model.periods, self.fixed, strict=True):
                file = folder / settings["matrices"].replace("{period}", period.name)
                others = [name for name in self.classes if name not in trips and name not in made]
                trips |= read_matrices(file, model.centroid_ids, others)

    def trips(self, period: int) -> dict[str, np.ndarray]:
        """The vehicles of a period, with the commercial ones distributed on the model's current road times"""
        out = dict(self.fixed[period])
        if self.commercial:
            zones = len(self.model.zone_ids)
            name = self.model.periods[period].name
            for vehicle, matrix in self.commercial.trips(name, self.model.road_time(period)).items():
                out[vehicle] = np.zeros((len(self.model.centroid_ids),) * 2)
                out[vehicle][:zones, :zones] = matrix
        if out.keys() != set(self.classes):
            raise ValueError(f"assignment.yml: vehicles.classes: {self.classes}, but the vehicles are {list(out)}")
        return {name: out[name] for name in self.classes}


class ExternalTrips:
    """Vehicles that enter, leave or cross the study area at its external stations, from `external.yml`

    With `through` the name of a table: `stations` is a table of the vehicles of a weekday that enter and leave at each
    station (`centroid_id`), by `class` and `period`, and `through` one of those that pass from a station (`entry`) to
    another (`exit`), which the first table includes.

    With `through` a mapping of `linked`, `log_share_of_volume` and `linked_stations`: `stations` is a table by
    `centroid_id` with the vehicles of a weekday that each station counts in both directions (a column per class), the
    share of them that pass through (`through_<class>`) and the `side` of the study area that the station is on; `hourly`
    has, by class, the share of the day in each hour of the vehicles `entering` and `leaving`. Half enter and half leave,
    and those that pass through go between stations of different sides (Model II of Farnsworth et al., 2010).

    The other vehicles have one end in a zone, chosen by its size times exp(-t / mean time between zones), where
    `zone_size` weighs the columns of the land use for each class. The tables are beside the parameters or in a folder
    that their paths give, or else in the folder of the inputs.
    """

    def __init__(self, model, parameters_path: Path) -> None:
        parameters = yaml.safe_load(parameters_path.read_text(encoding="utf-8"))
        folders = (parameters_path.parent, *model.input_folders)

        def table(name: str) -> pd.DataFrame:
            found = next((folder / name for folder in folders if (folder / name).is_file()), None)
            if found is None:
                raise FileNotFoundError(f"{name}: in none of {', '.join(map(str, folders))}")
            return pd.read_csv(found)

        self.classes = list(parameters["zone_size"])
        counted = table(parameters["stations"])
        self.stations = np.unique(counted.centroid_id)
        self.position = pd.Index(model.centroid_ids).get_indexer(self.stations)
        if (self.position < len(model.zone_ids)).any():
            raise ValueError(f"{parameters['stations']}: every centroid_id must be a centroid of the model and no zone")

        if isinstance(parameters["through"], str):
            self._read_tables(model, counted, table(parameters["through"]), parameters)
        else:
            self._make_through(model, counted.set_index("centroid_id").loc[self.stations], parameters)

        landuse = model.landuse.loc[model.zone_ids]
        self.size = np.array(
            [
                sum(weight * landuse[column].to_numpy(float) for column, weight in parameters["zone_size"][name].items())
                for name in self.classes
            ]
        )  # class by zone

    def _read_tables(self, model, counted: pd.DataFrame, passing: pd.DataFrame, parameters: dict) -> None:
        periods = [period.name for period in model.periods]
        for path, frame in ((parameters["stations"], counted), (parameters["through"], passing)):
            if set(frame["class"]) - set(self.classes) or set(frame["period"]) - set(periods):
                raise ValueError(f"{path}: classes or periods that are not those of the model")
        n = len(self.stations)
        self.volume = np.zeros((n, 2, len(self.classes), len(periods)))  # station, in and out, class, period
        self.through = np.zeros((len(self.classes), len(periods), n, n))  # class, period, entry, exit
        station, vehicle, period = (pd.Index(names) for names in (self.stations, self.classes, periods))
        c, p = vehicle.get_indexer(counted["class"]), period.get_indexer(counted.period)
        self.volume[station.get_indexer(counted.centroid_id), :, c, p] = counted[["entering", "leaving"]]
        ends = [station.get_indexer(passing[end]) for end in ("entry", "exit")]
        if min((e.min() for e in ends if len(e)), default=0) < 0:
            raise ValueError(f"{parameters['through']}: stations that {parameters['stations']} doesn't have")
        c, p = vehicle.get_indexer(passing["class"]), period.get_indexer(passing.period)
        self.through[c, p, ends[0], ends[1]] = passing.vehicles

    def _make_through(self, model, stations: pd.DataFrame, parameters: dict) -> None:
        hourly = parameters["hourly"]
        shares = np.array(
            [
                [share_of_periods(model, hourly[name][way]) for name in self.classes]
                for way in ("entering", "leaving")
            ]
        )
        self.volume = stations[self.classes].to_numpy(float)[:, None, :, None] / 2 * shares[None]
        share = stations[[f"through_{name}" for name in self.classes]].to_numpy(float).T
        through = parameters["through"]
        side = stations["side"].to_numpy()
        allowed = side[:, None] != side[None, :]
        linked = np.zeros(allowed.shape)
        for a, b in through["linked_stations"]:
            linked[stations.index.get_loc(a), stations.index.get_loc(b)] = 1
            linked[stations.index.get_loc(b), stations.index.get_loc(a)] = 1
        adt = self.volume.sum(axis=(1, 3))  # station by class
        total = adt.sum(axis=1)
        relative = np.where(allowed, total[:, None] / (total.sum() - total[None, :]), 1.0)
        utility = through["linked"] * linked + through["log_share_of_volume"] * np.log(relative)
        choice = np.where(allowed, np.exp(utility), 0.0)
        choice /= choice.sum(axis=0)
        periods = self.volume.shape[3]
        self.through = np.zeros((len(self.classes), periods, len(stations), len(stations)))
        for c in range(len(self.classes)):
            from_exit = share[c][None, :] * choice * adt[:, c][None, :]
            seed = (from_exit + from_exit.T) / 4
            for p in range(periods):
                rows, columns = (share[c] * self.volume[:, way, c, p] for way in (0, 1))
                mean = (rows.sum() + columns.sum()) / 2
                if mean > 0:
                    self.through[c, p] = fratar(seed, rows * mean / rows.sum(), columns * mean / columns.sum())

    def trips(self, minutes: np.ndarray) -> list[dict[str, np.ndarray]]:
        """Vehicles of each class in each period, between the model's centroids. `minutes` is between them too."""
        zones = self.size.shape[1]
        mean_time = minutes[:zones, :zones][~np.eye(zones, dtype=bool)].mean()
        from_station, to_station = minutes[self.position, :zones], minutes[:zones, self.position].T
        shares_in, shares_out = (self._zone_shares(time / mean_time) for time in (from_station, to_station))
        entering = self.volume[:, 0] - self.through.sum(axis=3).transpose(2, 0, 1)
        leaving = self.volume[:, 1] - self.through.sum(axis=2).transpose(2, 0, 1)
        if min(entering.min(), leaving.min()) < -1e-6:
            raise ValueError("more vehicles pass through an external station than it counts")
        out = []
        for p in range(self.volume.shape[3]):
            cores = {}
            for c, name in enumerate(self.classes):
                trips = np.zeros_like(minutes, dtype=np.float64)
                trips[np.ix_(self.position, self.position)] = self.through[c, p]
                trips[self.position, :zones] = entering[:, c, p][:, None] * shares_in[c]
                trips[:zones, self.position] = (leaving[:, c, p][:, None] * shares_out[c]).T
                cores[name] = trips
            out.append(cores)
        return out

    def _zone_shares(self, relative_time: np.ndarray) -> np.ndarray:
        weight = self.size[:, None, :] * np.exp(-relative_time)[None]
        return weight / weight.sum(axis=2, keepdims=True)


class CommercialVehicles:
    """Commercial vehicle trips between zones, from the parameters of `commercial.yml` and the land use

    Daily trips of each zone from its jobs and households, times its `zone_factors`, the share of each period, and
    AequilibraE's doubly constrained synthetic gravity model on the times between zones.

    Attributes: `rates`, trips per unit of land use and class; `ends`, daily trips by zone and class; `shares` of the
    day by period and class.
    """

    def __init__(self, model, parameters_path: Path) -> None:
        self.parameters = parameters = yaml.safe_load(parameters_path.read_text(encoding="utf-8"))
        landuse = model.landuse.loc[model.zone_ids].astype(np.float64)
        rates = pd.DataFrame(parameters["trip_rates"]).T
        jobs = pd.Series({column: landuse[column].to_numpy().sum() for column in rates.index.drop("households")})
        rates.loc["emp_other"] = rates.loc[jobs.index].mul(jobs, axis=0).sum() / jobs.sum()
        scale = parameters["scale"]  # one for all the classes, or one each
        self.rates = rates * (pd.Series(scale) if isinstance(scale, dict) else scale)
        ends = np.column_stack([landuse[column] for column in self.rates.index]) @ self.rates.to_numpy()
        self.ends = pd.DataFrame(ends, model.zone_ids, self.rates.columns)
        for name, column in parameters.get("zone_factors", {}).items():
            self.ends[name] *= landuse[column]
        periods = [period.name for period in model.periods]
        self.shares = pd.DataFrame(
            {name: share_of_periods(model, parameters["hourly"][name]) for name in self.ends}, periods
        )

    def trips(self, period: str, minutes: np.ndarray) -> dict[str, np.ndarray]:
        """Vehicles of each class in a period: as many to a zone as from it, friction exp(-beta t), no longest trip"""
        impedance = AequilibraeMatrix(index=self.ends.index.to_numpy())
        impedance["time"] = np.array(minutes, np.float64)
        matrices = {}
        for name in self.ends.columns:
            gravity_model = SyntheticGravityModel()
            gravity_model.function = "EXPO"
            gravity_model.beta = self.parameters["beta"][name]
            vectors = pd.DataFrame({"trips": self.ends[name] * self.shares.loc[period, name]})
            gravity = GravityApplication(
                model=gravity_model, impedance=impedance, vectors=vectors, row_field="trips", column_field="trips"
            )
            gravity.apply()
            matrices[name] = np.array(gravity.output["gravity"])
        return matrices


def share_of_periods(model, hourly: list[float]) -> np.ndarray:
    """Share of the day in each period, from the values of the hours 0 to 23"""
    period = model.hour_period[(np.arange(24) - model.day_start) % 24]
    by_period = np.bincount(period, np.asarray(hourly, float), len(model.periods))
    return by_period / by_period.sum()


def fratar(table: np.ndarray, rows: np.ndarray, columns: np.ndarray) -> np.ndarray:
    """Iterative proportional fitting of a table to row and column totals"""
    table = table.copy()
    for _ in range(1000):
        total = table.sum(axis=1)
        table *= np.divide(rows, total, out=np.zeros_like(rows), where=total > 0)[:, None]
        total = table.sum(axis=0)
        table *= np.divide(columns, total, out=np.zeros_like(columns), where=total > 0)
        if np.abs(table.sum(axis=1) - rows).max() < 1e-6:
            break
    return table


def read_matrices(path: Path, centroid_ids: np.ndarray, names: list[str]) -> dict[str, np.ndarray]:
    """Matrices of an OMX file with a `main_index` of centroid ids, over all of the model's centroids"""
    matrices = AequilibraeMatrix.from_omx(path, subset=names)
    position = pd.Index(centroid_ids).get_indexer(matrices.index.astype(np.int64))
    if (position < 0).any():
        raise ValueError(f"{path}: ids that are not centroids of the model: {matrices.index[position < 0].tolist()}")
    out = {}
    for name in names:
        out[name] = np.zeros((len(centroid_ids),) * 2)
        out[name][np.ix_(position, position)] = matrices[name]
    return out
