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

# The stations of the list of modes (until M9), as those of a mode table: name, stations column, kind, and the columns
# of the capacity and daily cost of its lots
_LIST_STATIONS = (("pnr", "pnr", "park_and_ride", "capacity", "daily_cost"), ("knr", "knr", "kiss_and_ride", "", ""))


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

    Until M9, the stations of the list of modes are those of the modes `pnr` and `knr`, whose candidates
    `set_candidates` fills; `pnr` and `knr` hold the stations of the park-and-ride and kiss-and-ride kinds.
    """

    centroid_id: np.ndarray
    index: np.ndarray
    capacity: np.ndarray
    daily_cost: np.ndarray
    pnr: np.ndarray
    knr: np.ndarray
    shadow_price: np.ndarray
    fare_zone: np.ndarray | None = None
    serves: dict[str, np.ndarray] = field(default_factory=dict)
    candidates: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def pnr_candidates(self) -> np.ndarray | None:
        return self.candidates.get("pnr")

    @pnr_candidates.setter
    def pnr_candidates(self, value: np.ndarray) -> None:
        self.candidates = self.candidates | {"pnr": value}

    @property
    def knr_candidates(self) -> np.ndarray | None:
        return self.candidates.get("knr")

    @knr_candidates.setter
    def knr_candidates(self, value: np.ndarray) -> None:
        self.candidates = self.candidates | {"knr": value}

    def set_candidates(self, car_time_zs: np.ndarray, k_pnr: int, k_knr: int) -> None:
        """Set the candidates of `pnr` and `knr` of the list of modes (until M9): the nearest reachable stations serving
        each by free-flow car time, ties by station index.

        Parameters
        ----------
        car_time_zs
            float32[Z, S] free-flow car time from zone to station, not finite where unreachable.
        k_pnr, k_knr
            Candidates per zone.
        """
        self.candidates = {"pnr": _nearest(car_time_zs, self.pnr, k_pnr), "knr": _nearest(car_time_zs, self.knr, k_knr)}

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
                if bike_km_zs is None:
                    raise ValueError(f"{name}: bike-and-ride needs the bike distances from the zones to the stations")
                measure = np.where(bike_km_zs <= table.max_km[m], bike_km_zs, np.inf)
            candidates[name] = _nearest(measure, self.serves[name], int(table.candidates[m]))
        self.candidates = candidates

    @classmethod
    def empty(cls, n_zones: int) -> Self:
        """A region without stations: S = 0, and the candidates of `pnr` and `knr` with zero columns."""
        none = np.empty((n_zones, 0), np.int32)
        return cls(
            centroid_id=np.empty(0, np.int64),
            index=np.empty(0, np.int32),
            capacity=np.empty(0),
            daily_cost=np.empty(0),
            pnr=np.empty(0, bool),
            knr=np.empty(0, bool),
            shadow_price=np.empty(0),
            fare_zone=np.empty(0),
            candidates={"pnr": none, "knr": none.copy()},
        )


def read_centroids(
    path: Path | None, zone_ids: np.ndarray, table: ModeTable | None = None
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
    table : ModeTable, optional
        The modes, each station-access mode of which needs a station. Without it, those of the list of modes (until
        M9): `pnr` and `knr`, which need none.
    """
    access = _LIST_STATIONS
    if table is not None:
        access = tuple(
            (name, table.stations[m], terms.KINDS[table.kind[m]], table.capacity[m], table.daily_cost[m])
            for m, name in enumerate(table.names)
            if table.stations[m]
        )
    if path is None:
        if table is not None and access:
            raise ValueError(f"settings: modes.{access[0][0]}: needs inputs.centroids, a table with its stations")
        return zone_ids, Stations.empty(len(zone_ids))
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
        if table is not None and not serves[name].any():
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

    def of_kind(kind: str) -> np.ndarray:
        found = np.zeros(len(rows), bool)
        for name, _, other, *_ in access:
            if other == kind:
                found |= serves[name][rows]
        return found

    capacity = by_parked_mode(lots["capacity"])
    stations = Stations(
        centroid_id=centroid_id[rows],
        index=(len(zone_ids) + rows).astype(np.int32),
        capacity=capacity,
        daily_cost=by_parked_mode(lots["daily_cost"]),
        pnr=of_kind("park_and_ride"),
        knr=of_kind("kiss_and_ride"),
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
