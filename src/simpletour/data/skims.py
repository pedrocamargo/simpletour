"""Skims of the zones and stations, averaged in place over the feedback iterations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Self

import numpy as np

from simpletour._engine import _skims
from simpletour.terms import ACTIVE_FIELDS, ROAD_FIELDS, TRANSIT_FIELDS

_ARRAYS = ("road", "transit", "active", "road_zs", "road_sz", "transit_zs", "transit_sz")


class SkimStore:
    """Float32 skims as zone x zone, zone -> station and station -> zone blocks.

    Road and active values are inf where unavailable; an unavailable transit pair has boardings and all fields 0.

    Parameters
    ----------
    n_zones, n_stations, n_periods
        Sizes Z, S and P.
    transit_period_of
        int32[P], the transit service period of each period.
    intrazonal_ratio
        Intrazonal road values and walk and bike distances are this times the smallest off-diagonal value of the row
        among zones.
    """

    def __init__(
        self,
        n_zones: int,
        n_stations: int,
        n_periods: int,
        transit_period_of: np.ndarray,
        intrazonal_ratio: float = 0.5,
    ) -> None:
        self.intrazonal_ratio = intrazonal_ratio
        self.transit_period_of = np.array(transit_period_of, np.int32)
        n_transit = int(np.max(self.transit_period_of)) + 1

        def road(rows: int, cols: int) -> np.ndarray:
            return np.full((n_periods, len(ROAD_FIELDS), rows, cols), np.inf, np.float32)

        def transit(rows: int, cols: int) -> np.ndarray:
            return np.zeros((n_transit, len(TRANSIT_FIELDS), rows, cols), np.float32)

        self.road = road(n_zones, n_zones)
        self.road_zs = road(n_zones, n_stations)
        self.road_sz = road(n_stations, n_zones)
        self.transit = transit(n_zones, n_zones)
        self.transit_zs = transit(n_zones, n_stations)
        self.transit_sz = transit(n_stations, n_zones)
        self.active = np.full((len(ACTIVE_FIELDS), n_zones, n_zones), np.inf, np.float32)

    def update_road(self, period: int, new: np.ndarray, k: int, demand: np.ndarray | None = None) -> float:
        """Blend one period's road skims into the store with MSA weight 1/k.

        Parameters
        ----------
        period
            Period index.
        new
            float64 (3, N, N) over zones then stations, N = Z + S; not finite where unavailable. Intrazonal values are
            replaced by the `intrazonal_ratio` rule.
        k
            Feedback iteration; 1 replaces the stored skims.
        demand
            float64 (N, N) car trips that weigh the change.

        Returns
        -------
        float
            sum(demand * |new - old|) / sum(demand * old) of the zone and station car times, over the pairs finite
            before and after; 0 without demand.
        """
        n = self._n_centroids()
        new = _float64(new, (len(ROAD_FIELDS), n, n))
        if demand is not None:
            demand = _float64(demand, (n, n))
        change = base = 0.0
        for store, rows, cols, intrazonal in self._blocks(self.road, self.road_zs, self.road_sz):
            weights = None if demand is None else demand[rows, cols]
            block_change, block_base = _skims.blend_road(
                store[period], new[:, rows, cols], k, intrazonal, self.intrazonal_ratio, weights
            )
            change += block_change
            base += block_base
        return change / base if base else 0.0

    def update_transit(self, tperiod: int, new: np.ndarray, k: int) -> None:
        """Blend one transit period's skims into the store with MSA weight 1/k.

        Parameters
        ----------
        tperiod
            Transit period index.
        new
            float64 (4, N, N) over zones then stations. A pair is available when boardings > 0 and every field is
            finite, and never intrazonally.
        k
            Feedback iteration; 1 replaces the stored skims.
        """
        n = self._n_centroids()
        new = _float64(new, (len(TRANSIT_FIELDS), n, n))
        for store, rows, cols, intrazonal in self._blocks(self.transit, self.transit_zs, self.transit_sz):
            _skims.blend_transit(store[tperiod], new[:, rows, cols], k, intrazonal)

    def set_active(self, new: np.ndarray) -> None:
        """Set the walk and bike distances from float64 (2, Z, Z), with the road intrazonal rule."""
        _skims.blend_road(self.active, _float64(new, self.active.shape), 1, True, self.intrazonal_ratio)

    def save(self, folder: Path) -> None:
        """Write one .npy file per array and skims.json to `folder`."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        for name in _ARRAYS:
            np.save(folder / f"{name}.npy", getattr(self, name))
        meta = {"transit_period_of": self.transit_period_of.tolist(), "intrazonal_ratio": self.intrazonal_ratio}
        (folder / "skims.json").write_text(json.dumps(meta))

    @classmethod
    def load(cls, folder: Path) -> Self:
        """Read a store written by `save`."""
        folder = Path(folder)
        store = cls.__new__(cls)
        meta = json.loads((folder / "skims.json").read_text())
        store.transit_period_of = np.array(meta["transit_period_of"], np.int32)
        store.intrazonal_ratio = meta["intrazonal_ratio"]
        for name in _ARRAYS:
            setattr(store, name, np.load(folder / f"{name}.npy"))
        return store

    def _n_centroids(self) -> int:
        return sum(self.road_zs.shape[-2:])

    @staticmethod
    def _blocks(zz: np.ndarray, zs: np.ndarray, sz: np.ndarray) -> tuple:
        zones, stations = slice(None, zz.shape[-1]), slice(zz.shape[-1], None)
        return (zz, zones, zones, True), (zs, zones, stations, False), (sz, stations, zones, False)


def _float64(array: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    # The kernels don't check bounds
    array = np.asarray(array, np.float64)
    if array.shape != shape:
        raise ValueError(f"expected an array of shape {shape}, got {array.shape}")
    return array
