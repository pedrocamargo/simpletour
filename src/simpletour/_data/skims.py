"""The level of service between centroids, blended in place as new skims arrive."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from simpletour._engine import _skims
from simpletour._terms import ACTIVE_FIELDS, ROAD_FIELDS, TRANSIT_FIELDS

_ARRAYS = ("road", "transit", "active", "road_zs", "road_sz", "transit_zs", "transit_sz")


class SkimStore:
    """The skims of a demand model, its `skims` attribute.

    The setters take arrays (N, N) over the model's `centroid_ids`, not finite where unavailable. With `weight` 1 they
    replace the stored skims; with 1/k they blend the new ones in, as the method of successive averages does in its
    iteration k. The store keeps float32 blocks: zone to zone, and zone to station and station to zone, where the
    stations are the park-and-ride and kiss-and-ride centroids. Road, walk and bike values within a zone are replaced by
    `intrazonal_ratio` times the smallest value from the zone to another zone. Transit is never available within a zone,
    nor where boardings are 0 or a value isn't finite.

    Attributes
    ----------
    periods, transit_periods, transit_groups : tuple of str
        The names that the setters take.
    road : np.ndarray
        float32 (periods, 3, Z, Z): car time in minutes, distance in km and toll; inf where unavailable.
    transit : np.ndarray
        float32 (transit groups times transit periods, 4, Z, Z), the transit periods of each group in turn: in-vehicle,
        waiting and walking minutes, and boardings; all 0 where unavailable.
    active : np.ndarray
        float32 (2, Z, Z): walk and bike distance in km; inf where unavailable.
    road_zs, road_sz, transit_zs, transit_sz : np.ndarray
        The same from zones to stations and from stations to zones.
    bike_zs, bike_sz : np.ndarray or None
        float32 (Z, S) and (S, Z): bike distance in km from zones to stations and from stations to zones, inf where
        unavailable; None in a model without bike-and-ride.
    version : int
        The number of changes: every call of a setter, and `DemandModel.load_state`, raises it by one.
    """

    def __init__(
        self,
        n_zones: int,
        n_centroids: int,
        station_index: np.ndarray,
        periods: Sequence[str],
        transit_periods: Sequence[str],
        transit_period_of: Sequence[int] | np.ndarray,
        intrazonal_ratio: float = 0.5,
        *,
        transit_groups: Sequence[str] = ("transit",),
        bike_to_stations: bool = False,
    ) -> None:
        self.periods, self.transit_periods = tuple(periods), tuple(transit_periods)
        self.transit_groups = tuple(transit_groups)
        self.transit_period_of = np.array(transit_period_of, np.int32)
        self.intrazonal_ratio = intrazonal_ratio
        self.version = 0
        self._shape = (n_centroids, n_centroids)
        # Where the zone, zone-station and station-zone blocks lie in an (N, N) array, and whether they are intrazonal
        zones = np.arange(n_zones)
        self._blocks = (
            ((slice(n_zones), slice(n_zones)), True),
            (np.ix_(zones, station_index), False),
            (np.ix_(station_index, zones), False),
        )

        def road(rows: int, cols: int) -> np.ndarray:
            return np.full((len(self.periods), len(ROAD_FIELDS), rows, cols), np.inf, np.float32)

        def transit(rows: int, cols: int) -> np.ndarray:
            matrices = len(self.transit_groups) * len(self.transit_periods)
            return np.zeros((matrices, len(TRANSIT_FIELDS), rows, cols), np.float32)

        n_stations = len(station_index)
        self.road = road(n_zones, n_zones)
        self.road_zs = road(n_zones, n_stations)
        self.road_sz = road(n_stations, n_zones)
        self.transit = transit(n_zones, n_zones)
        self.transit_zs = transit(n_zones, n_stations)
        self.transit_sz = transit(n_stations, n_zones)
        self.active = np.full((len(ACTIVE_FIELDS), n_zones, n_zones), np.inf, np.float32)
        self.bike_zs = np.full((n_zones, n_stations), np.inf, np.float32) if bike_to_stations else None
        self.bike_sz = np.full((n_stations, n_zones), np.inf, np.float32) if bike_to_stations else None

    def set_road(
        self,
        period: str,
        *,
        time: np.ndarray,
        distance: np.ndarray,
        toll: np.ndarray | None = None,
        weight: float = 1.0,
        demand: np.ndarray | None = None,
    ) -> float:
        """Set or blend in the road skims of a period

        Parameters
        ----------
        period : str
            A period of the settings.
        time, distance : np.ndarray
            (N, N) car minutes and km between centroids, not finite where there is no path.
        toll : np.ndarray, optional
            (N, N) tolls in currency; none by default.
        weight : float
            Of the new skims: 1 replaces the stored ones, 1/k averages them in iteration k of a feedback loop.
        demand : np.ndarray, optional
            (N, N) car trips that weigh the change.

        Returns
        -------
        float
            The demand-weighted relative change of the car times, sum(demand * |new - old|) / sum(demand * old) over
            the pairs with a time before and after; 0 without demand.
        """
        p = _index(self.periods, period, "period")
        if toll is None:
            toll = np.broadcast_to(0.0, self._shape)
        fields = [_float64(values, self._shape) for values in (time, distance, toll)]
        if demand is not None:
            demand = _float64(demand, self._shape)
        change = base = 0.0
        for store, (block, intrazonal) in zip((self.road, self.road_zs, self.road_sz), self._blocks, strict=True):
            weights = None if demand is None else demand[block]
            for field, values in enumerate(fields):
                totals = _skims.blend_road(
                    store[p, field : field + 1],
                    values[block][None],
                    1 / weight,
                    intrazonal,
                    self.intrazonal_ratio,
                    weights if field == 0 else None,  # the change is that of the times
                )
                change += totals[0]
                base += totals[1]
        self.version += 1
        return change / base if base else 0.0

    def set_transit(
        self,
        transit_period: str,
        *,
        ivt: np.ndarray,
        wait: np.ndarray,
        walk: np.ndarray,
        boardings: np.ndarray,
        weight: float = 1.0,
        group: str | None = None,
    ) -> None:
        """Set or blend in the transit skims of a transit period

        Parameters
        ----------
        transit_period : str
            A transit period of the settings.
        ivt, wait, walk : np.ndarray
            (N, N) minutes in vehicle, waiting, and walking (access, egress and transfers) between centroids.
        boardings : np.ndarray
            (N, N) number of boardings, 0 where there is no transit.
        weight : float
            As in `set_road`.
        group : str, optional
            The transit group of the skims, one of `transit_groups`; required only where there are several.
        """
        if group is None and len(self.transit_groups) > 1:
            raise ValueError(f"give the transit group: one of {', '.join(self.transit_groups)}")
        g = 0 if group is None else _index(self.transit_groups, group, "transit group")
        t = g * len(self.transit_periods) + _index(self.transit_periods, transit_period, "transit period")
        new = np.stack([_float64(values, self._shape) for values in (ivt, wait, walk, boardings)])
        stores = (self.transit, self.transit_zs, self.transit_sz)
        for store, (block, intrazonal) in zip(stores, self._blocks, strict=True):
            _skims.blend_transit(store[t], new[(slice(None), *block)], 1 / weight, intrazonal)
        self.version += 1

    def set_active(self, *, walk_distance: np.ndarray, bike_distance: np.ndarray) -> None:
        """Set the walk and bike distances

        Parameters
        ----------
        walk_distance, bike_distance : np.ndarray
            (N, N) km between centroids, not finite where there is no path. The store keeps the pairs of zones, and in
            a model with bike-and-ride the bike distances from zones to stations and back.
        """
        walk, bike = _float64(walk_distance, self._shape), _float64(bike_distance, self._shape)
        block, intrazonal = self._blocks[0]
        for field, values in enumerate((walk, bike)):
            _skims.blend_road(self.active[field : field + 1], values[block][None], 1, intrazonal, self.intrazonal_ratio)
        if self.bike_zs is not None and self.bike_sz is not None:
            for store, (block, intrazonal) in zip((self.bike_zs, self.bike_sz), self._blocks[1:], strict=True):
                _skims.blend_road(store[None], bike[block][None], 1, intrazonal, self.intrazonal_ratio)
        self.version += 1

    def _save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        for name in self._saved():
            np.save(folder / f"{name}.npy", getattr(self, name))

    def _read(self, folder: Path) -> dict[str, np.ndarray]:
        return {name: np.load(folder / f"{name}.npy") for name in self._saved()}

    def _saved(self) -> tuple[str, ...]:
        # The arrays of a saved state: the bike blocks only where the store keeps them
        return _ARRAYS if self.bike_zs is None else (*_ARRAYS, "bike_zs", "bike_sz")


def _index(names: tuple[str, ...], name: str, what: str) -> int:
    if name not in names:
        raise ValueError(f"unknown {what} {name!r}; expected one of {', '.join(names)}")
    return names.index(name)


def _float64(array: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    # The kernels don't check bounds
    array = np.asarray(array, np.float64)
    if array.shape != shape:
        raise ValueError(f"expected an array of shape {shape}, got {array.shape}")
    return array
