"""The centroids table, and the park-and-ride lots and kiss-and-ride stations among its centroids."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Self

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype

from simpletour._data.landuse import read_table


@dataclass
class Stations:
    """Park-and-ride lots and kiss-and-ride stations, one array element each; their order defines the station indices
    0..S-1.

    `centroid_id` is the station's centroid and `index` its position among the centroids of the model. `shadow_price` is
    the lot capacity penalty (utility, <= 0). `pnr_candidates` and `knr_candidates` (int32[Z, k], station indices, -1
    padding) are filled by `set_candidates`. `fare_zone` is the table's column, NaN where it gives no number.
    """

    centroid_id: np.ndarray
    index: np.ndarray
    capacity: np.ndarray
    daily_cost: np.ndarray
    pnr: np.ndarray
    knr: np.ndarray
    shadow_price: np.ndarray
    pnr_candidates: np.ndarray | None = None
    knr_candidates: np.ndarray | None = None
    fare_zone: np.ndarray | None = None

    def set_candidates(self, car_time_zs: np.ndarray, k_pnr: int, k_knr: int) -> None:
        """Set each zone's candidates to the nearest reachable stations serving the mode, ties by station index.

        Parameters
        ----------
        car_time_zs
            float32[Z, S] free-flow car time from zone to station, not finite where unreachable.
        k_pnr, k_knr
            Candidates per zone.
        """
        self.pnr_candidates = _nearest(car_time_zs, self.pnr, k_pnr)
        self.knr_candidates = _nearest(car_time_zs, self.knr, k_knr)

    @classmethod
    def empty(cls, n_zones: int) -> Self:
        """A region without stations: S = 0 and candidate arrays with zero columns."""
        none = np.empty((n_zones, 0), np.int32)
        return cls(
            centroid_id=np.empty(0, np.int64),
            index=np.empty(0, np.int32),
            capacity=np.empty(0),
            daily_cost=np.empty(0),
            pnr=np.empty(0, bool),
            knr=np.empty(0, bool),
            shadow_price=np.empty(0),
            pnr_candidates=none,
            knr_candidates=none.copy(),
            fare_zone=np.empty(0),
        )


def read_centroids(path: Path | None, zone_ids: np.ndarray) -> tuple[np.ndarray, Stations]:
    """The centroid ids, the zones first, and the stations among the other centroids

    Parameters
    ----------
    path : Path or None
        The centroids table, Parquet or CSV: `centroid_id`, optionally `pnr` and `knr` (0 or 1, by default 0) and, where
        `pnr` is 1, `capacity` and `daily_cost`; `fare_zone` for zone fares. None: no centroids beyond the zones.
    zone_ids : np.ndarray
        int64[Z]
    """
    if path is None:
        return zone_ids, Stations.empty(len(zone_ids))
    table = read_table(path, ("centroid_id",), "inputs.centroids")
    ids = table["centroid_id"]
    repeated = ids[ids.duplicated() | ids.isin(zone_ids)]
    if len(repeated):
        raise ValueError(f"{path.name}: centroid_id must be unique and unlike any zone id: {repeated.iloc[0]}")
    flags = table.reindex(columns=["pnr", "knr"]).fillna(0)
    if not flags.isin([0, 1]).all(axis=None):
        raise ValueError(f"{path.name}: pnr and knr must be 0 or 1")
    pnr, knr = (flags[name].to_numpy(bool) for name in ("pnr", "knr"))
    lots = {}
    for name in ("capacity", "daily_cost"):
        values = table[name] if name in table else pd.Series(np.nan, table.index)
        if not is_numeric_dtype(values) or values[pnr].isna().any():
            raise ValueError(f"{path.name}: column {name!r} needs a number wherever pnr is 1")
        lots[name] = np.where(pnr, values, 0.0)
    fare_zone = table["fare_zone"] if "fare_zone" in table else pd.Series(np.nan, table.index)
    fare_zone = pd.to_numeric(fare_zone, errors="coerce").to_numpy(np.float64, na_value=np.nan)

    centroid_id = ids.to_numpy(np.int64)
    rows = np.flatnonzero(pnr | knr)
    stations = Stations(
        centroid_id=centroid_id[rows],
        index=(len(zone_ids) + rows).astype(np.int32),
        capacity=lots["capacity"][rows],
        daily_cost=lots["daily_cost"][rows],
        pnr=pnr[rows],
        knr=knr[rows],
        shadow_price=np.zeros(len(rows)),
        fare_zone=fare_zone[rows],
    )
    return np.concatenate([zone_ids, centroid_id]), stations


def _nearest(times: np.ndarray, serves: np.ndarray, k: int) -> np.ndarray:
    times = np.where(serves & np.isfinite(times), times, np.inf)
    order = np.argsort(times, axis=1, kind="stable")[:, :k]
    order = np.where(np.isfinite(np.take_along_axis(times, order, axis=1)), order, -1)
    return np.pad(order, ((0, 0), (0, k - order.shape[1])), constant_values=-1).astype(np.int32)
