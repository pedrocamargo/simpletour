"""The centroids table, and the stations of the station-access modes among its centroids."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Self

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype

from simpletour import _terms as terms
from simpletour._data.landuse import read_table

if TYPE_CHECKING:
    from simpletour._data.modes import ModeTable


@dataclass
class Stations:
    """The stations of the station-access modes, one array element each; their order, that of the centroids table,
    defines the station indices 0..S-1.

    `centroid_id` is the station's centroid and `index` its position among the centroids of the model. `serves` gives
    the stations of each station-access mode, bool[S] by its name. The lots of the modes of `terms.PARKED_KINDS` are
    `capacity`, `daily_cost` and `shadow_price`, the capacity penalty (utility, <= 0): float64 (parked modes, S) in
    table order, or (S,) with one parked mode or none. A capacity is 0 where the mode doesn't park, which closes the
    lot, and inf without a limit. `candidates`, by station-access mode, are int32[Z, k] station indices with -1
    padding, which `set_mode_candidates` fills. `fare_zone` is the table's column, NaN where it gives no number.
    """

    centroid_id: np.ndarray
    index: np.ndarray
    capacity: np.ndarray
    daily_cost: np.ndarray
    shadow_price: np.ndarray
    fare_zone: np.ndarray | None = None
    serves: dict[str, np.ndarray] = field(default_factory=dict)
    candidates: dict[str, np.ndarray] = field(default_factory=dict)

    def set_mode_candidates(
        self, table: ModeTable, car_time_zs: np.ndarray, bike_km_zs: np.ndarray | None = None
    ) -> None:
        """Set the candidates of each station-access mode: the nearest of its stations that it reaches from each zone,
        ties by station index. By free-flow car time, or for bike-and-ride by bike distance within the mode's range.

        Parameters
        ----------
        table : ModeTable
            The modes, with the number of candidates of each.
        car_time_zs : np.ndarray
            float32[Z, S] free-flow car time from zone to station, not finite where unreachable.
        bike_km_zs : np.ndarray, optional
            float32[Z, S] bike distance from zone to station, not finite where unreachable; needed with bike-and-ride.
        """
        candidates = {}
        for m, name in enumerate(table.names):
            if not table.stations[m]:
                continue
            measure = car_time_zs
            if terms.KINDS[table.kind[m]] == "bike_and_ride":
                if bike_km_zs is None or not np.isfinite(bike_km_zs).any():
                    raise ValueError(f"{name}: bike-and-ride needs the bike distances from the zones to the stations")
                measure = np.where(bike_km_zs <= table.max_km[m], bike_km_zs, np.inf)
            candidates[name] = _nearest(measure, self.serves[name], int(table.candidates[m]))
        self.candidates = candidates

    @classmethod
    def empty(cls) -> Self:
        """A region without stations: S = 0."""
        return cls(
            centroid_id=np.empty(0, np.int64),
            index=np.empty(0, np.int32),
            capacity=np.empty(0),
            daily_cost=np.empty(0),
            shadow_price=np.empty(0),
            fare_zone=np.empty(0),
        )


def read_centroids(
    path: Path | None, zone_ids: np.ndarray, table: ModeTable, settings_file: str
) -> tuple[np.ndarray, Stations]:
    """The centroid ids, the zones first, and the stations among the other centroids

    Parameters
    ----------
    path : Path or None
        The centroids table, Parquet or CSV: `centroid_id`; each station-access mode's `stations` column, 1 at its
        stations and 0 or missing elsewhere; where a parked mode has a station, a number in each column of its lots:
        by default `capacity` and `daily_cost` for park-and-ride; and `fare_zone` for zone fares. None: no centroids
        beyond the zones.
    zone_ids : np.ndarray
        int64[Z]
    table : ModeTable
        The modes, each station-access mode of which needs a station.
    settings_file : str
        The name of the settings file, which an error about its modes gives.
    """
    access = tuple(
        (name, table.stations[m], terms.KINDS[table.kind[m]], table.capacity[m], table.daily_cost[m])
        for m, name in enumerate(table.names)
        if table.stations[m]
    )
    if path is None:
        if access:
            where = f"{settings_file}: modes.{access[0][0]}"
            raise ValueError(f"{where}: needs inputs.centroids, a table with its stations")
        return zone_ids, Stations.empty()
    centroids = read_table(path, ("centroid_id",), "inputs.centroids")
    ids = centroids["centroid_id"]
    repeated = ids[ids.duplicated() | ids.isin(zone_ids)]
    if len(repeated):
        raise ValueError(f"{path.name}: centroid_id must be unique and unlike any zone id: {repeated.iloc[0]}")
    flags = centroids.reindex(columns=list(dict.fromkeys(column for _, column, *_ in access))).fillna(0)
    for column, values in flags.items():
        if not values.isin([0, 1]).all():
            raise ValueError(f"{path.name}: column {column!r} must be 0 or 1")

    serves = {name: flags[column].to_numpy(bool) for name, column, *_ in access}
    station = np.zeros(len(centroids), bool)
    lots: dict[str, list[np.ndarray]] = {"capacity": [], "daily_cost": []}
    for name, column, kind, capacity, daily_cost in access:
        if not serves[name].any():
            raise ValueError(f"{path.name}: no centroid with {column} = 1, a station of {name}")
        station |= serves[name]
        if kind not in terms.PARKED_KINDS:
            continue
        for key, source, default in (("capacity", capacity, np.inf), ("daily_cost", daily_cost, 0.0)):
            if not source:  # no limit, or no cost
                values = pd.Series(default, centroids.index)
            else:
                values = centroids[source] if source in centroids else pd.Series(np.nan, centroids.index)
                if not is_numeric_dtype(values) or values[serves[name]].isna().any():
                    raise ValueError(f"{path.name}: column {source!r} needs a number wherever {column} is 1")
            lots[key].append(np.where(serves[name], values, 0.0))
    fare_zone = centroids["fare_zone"] if "fare_zone" in centroids else pd.Series(np.nan, centroids.index)
    fare_zone = pd.to_numeric(fare_zone, errors="coerce").to_numpy(np.float64, na_value=np.nan)

    centroid_id = ids.to_numpy(np.int64)
    rows = np.flatnonzero(station)

    def by_parked_mode(values: list[np.ndarray]) -> np.ndarray:
        if len(values) == 1:
            return values[0][rows]
        return np.stack(values)[:, rows] if values else np.zeros(len(rows))

    capacity = by_parked_mode(lots["capacity"])
    stations = Stations(
        centroid_id=centroid_id[rows],
        index=(len(zone_ids) + rows).astype(np.int32),
        capacity=capacity,
        daily_cost=by_parked_mode(lots["daily_cost"]),
        shadow_price=np.zeros_like(capacity),
        fare_zone=fare_zone[rows],
        serves={name: values[rows] for name, values in serves.items()},
    )
    return np.concatenate([zone_ids, centroid_id]), stations


def _nearest(times: np.ndarray, serves: np.ndarray, k: int) -> np.ndarray:
    times = np.where(serves & np.isfinite(times), times, np.inf)
    order = np.argsort(times, axis=1, kind="stable")[:, :k]
    order = np.where(np.isfinite(np.take_along_axis(times, order, axis=1)), order, -1)
    return np.pad(order, ((0, 0), (0, k - order.shape[1])), constant_values=-1).astype(np.int32)
