"""Park-and-ride lots and kiss-and-ride stations."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Self

import numpy as np
import pandas as pd

_COLUMNS = {
    "station_id": np.int64,
    "node_id": np.int64,
    "capacity": np.float64,
    "daily_cost": np.float64,
    "pnr": np.bool_,
    "knr": np.bool_,
}


def _no_candidates() -> np.ndarray:
    return np.empty((0, 0), np.int32)


@dataclass
class Stations:
    """Stations, one array element each; their order defines the station indices 0..S-1.

    `shadow_price` is the lot capacity penalty (utility, <= 0). `pnr_candidates` and `knr_candidates` (int32[Z, k],
    station indices, -1 padding) are filled by `set_candidates`.
    """

    station_id: np.ndarray
    node_id: np.ndarray
    capacity: np.ndarray
    daily_cost: np.ndarray
    pnr: np.ndarray
    knr: np.ndarray
    shadow_price: np.ndarray
    pnr_candidates: np.ndarray = field(default_factory=_no_candidates)
    knr_candidates: np.ndarray = field(default_factory=_no_candidates)

    @classmethod
    def read(cls, path: Path) -> Self:
        """Read a station table, CSV or Parquet by extension; `node_id` is optional and defaults to `station_id`."""
        path = Path(path)
        table = pd.read_csv(path) if path.suffix.lower() == ".csv" else pd.read_parquet(path)
        if "node_id" not in table and "station_id" in table:
            table["node_id"] = table["station_id"]
        missing = [name for name in _COLUMNS if name not in table]
        if missing:
            raise ValueError(f"{path}: missing columns {', '.join(missing)}")
        table = table[list(_COLUMNS)]
        if table.isna().any(axis=None):
            raise ValueError(f"{path}: empty values in {', '.join(table.columns[table.isna().any()])}")
        if not table[["pnr", "knr"]].isin([0, 1]).all(axis=None):
            raise ValueError(f"{path}: pnr and knr must be 0 or 1")
        if table["station_id"].duplicated().any():
            raise ValueError(f"{path}: duplicate station_id")
        columns = {name: table[name].to_numpy(dtype, copy=True) for name, dtype in _COLUMNS.items()}
        return cls(**columns, shadow_price=np.zeros(len(table)))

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
        columns = {name: np.empty(0, dtype) for name, dtype in _COLUMNS.items()}
        none = np.empty((n_zones, 0), np.int32)
        return cls(**columns, shadow_price=np.zeros(0), pnr_candidates=none, knr_candidates=none.copy())


def _nearest(times: np.ndarray, serves: np.ndarray, k: int) -> np.ndarray:
    times = np.where(serves & np.isfinite(times), times, np.inf)
    order = np.argsort(times, axis=1, kind="stable")[:, :k]
    order = np.where(np.isfinite(np.take_along_axis(times, order, axis=1)), order, -1)
    return np.pad(order, ((0, 0), (0, k - order.shape[1])), constant_values=-1).astype(np.int32)
