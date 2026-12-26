"""The level of service between centroids, blended in place as new skims arrive."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from simpletour._engine import _skims
from simpletour._terms import ACTIVE_FIELDS, ROAD_FIELDS, TRANSIT_FIELDS

if TYPE_CHECKING:
    from aequilibrae.matrix import AequilibraeMatrix


class SkimStore:
    """The skims of a demand model, its `skims` attribute

    The setters take an AequilibraE `AequilibraeMatrix` whose cores are the fields of the skims, by name, and whose
    index holds every one of the model's `centroid_ids`: its rows and columns are matched to the centroids by id, and
    other centroids and cores are ignored. Values are not finite where unavailable. With `weight` 1 a setter replaces
    the stored skims; with 1/k it blends the new ones in, as the method of successive averages does in its iteration k.
    The getters return the stored skims in the same form, over `centroid_ids`, so that
    `skims.set_road(period, skims.get_road(period))` changes nothing.

    The store keeps float32 blocks: zone to zone, and zone to station and station to zone, where the stations are those
    of every station-access mode. The getters fill the other pairs as unavailable. Road, walk and bike values within a
    zone are replaced by `intrazonal_ratio` of the settings times the smallest value from the zone to another zone.
    Transit is never available within a zone, nor where boardings are 0 or a value isn't finite.

    Attributes
    ----------
    centroid_ids : np.ndarray
        int64[N], the model's centroids.
    periods, transit_periods, transit_groups : tuple of str
        The names that the setters and getters take.
    version : int
        The number of changes: every call of a setter, and of `load`, raises it by one.
    """

    def __init__(
        self,
        centroid_ids: np.ndarray,
        n_zones: int,
        station_index: np.ndarray,
        periods: Sequence[str],
        transit_periods: Sequence[str],
        transit_period_of: Sequence[int] | np.ndarray,
        intrazonal_ratio: float = 0.5,
        *,
        transit_groups: Sequence[str] = ("transit",),
        bike_to_stations: bool = False,
    ) -> None:
        self.centroid_ids = np.asarray(centroid_ids, np.int64)
        self.periods, self.transit_periods = tuple(periods), tuple(transit_periods)
        self.transit_groups = tuple(transit_groups)
        self.version = 0
        self._transit_period_of = np.array(transit_period_of, np.int32)
        self._ratio = intrazonal_ratio
        n_centroids = len(self.centroid_ids)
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

        # float32 (periods, 3, ...): car time in minutes, distance in km and toll; inf where unavailable
        n_stations = len(station_index)
        self._road = road(n_zones, n_zones)
        self._road_zs = road(n_zones, n_stations)
        self._road_sz = road(n_stations, n_zones)
        # float32 (groups times transit periods, 4, ...), the transit periods of each group in turn: in-vehicle,
        # waiting and walking minutes, and boardings; all 0 where unavailable
        self._transit = transit(n_zones, n_zones)
        self._transit_zs = transit(n_zones, n_stations)
        self._transit_sz = transit(n_stations, n_zones)
        # float32 (2, Z, Z): walk and bike distance in km; and in a model with bike-and-ride the bike distances from
        # zones to stations and back, else None
        self._active = np.full((len(ACTIVE_FIELDS), n_zones, n_zones), np.inf, np.float32)
        self._bike_zs = np.full((n_zones, n_stations), np.inf, np.float32) if bike_to_stations else None
        self._bike_sz = np.full((n_stations, n_zones), np.inf, np.float32) if bike_to_stations else None

    def set_road(
        self,
        period: str,
        matrix: AequilibraeMatrix,
        *,
        weight: float = 1.0,
        demand: AequilibraeMatrix | None = None,
    ) -> float:
        """Set or blend in the road skims of a period

        Parameters
        ----------
        period : str
            A period of the settings.
        matrix : aequilibrae.matrix.AequilibraeMatrix
            The cores `time` and `distance`, car minutes and km between centroids, not finite where there is no path,
            and optionally `toll`, in currency.
        weight : float
            Of the new skims: 1 replaces the stored ones, 1/k averages them in iteration k of a feedback loop.
        demand : aequilibrae.matrix.AequilibraeMatrix, optional
            Car trips that weigh the change: the sum of its cores, such as those of `DemandModel.trip_matrices`.

        Returns
        -------
        float
            The demand-weighted relative change of the car times, sum(demand * |new - old|) / sum(demand * old) over
            the pairs with a time before and after; 0 without demand.
        """
        p = _index(self.periods, period, "period")
        toll = "toll" in matrix
        fields = self._aligned(matrix, ROAD_FIELDS if toll else ROAD_FIELDS[:2], f"set_road({period!r})")
        if not toll:
            fields.append(np.broadcast_to(0.0, self._shape))
        weights = None
        if demand is not None:
            weights = sum(self._aligned(demand, tuple(demand), f"set_road({period!r}): demand"), np.zeros(self._shape))
        change = base = 0.0
        stores = (self._road, self._road_zs, self._road_sz)
        for store, (block, intrazonal) in zip(stores, self._blocks, strict=True):
            for field, values in enumerate(fields):
                totals = _skims.blend_road(
                    store[p, field : field + 1],
                    values[block][None],
                    1 / weight,
                    intrazonal,
                    self._ratio,
                    weights[block] if field == 0 and weights is not None else None,  # the change is that of the times
                )
                change += totals[0]
                base += totals[1]
        self.version += 1
        return change / base if base else 0.0

    def set_transit(
        self, transit_period: str, matrix: AequilibraeMatrix, *, weight: float = 1.0, group: str | None = None
    ) -> None:
        """Set or blend in the transit skims of a transit period

        Parameters
        ----------
        transit_period : str
            A transit period of the settings.
        matrix : aequilibrae.matrix.AequilibraeMatrix
            The cores `ivt`, `wait` and `walk`, minutes in vehicle, waiting, and walking (access, egress and
            transfers), and `boardings`, the number of boardings, 0 where there is no transit.
        weight : float
            As in `set_road`.
        group : str, optional
            The transit group of the skims, one of `transit_groups`; required only where there are several.
        """
        t = self._transit_at(transit_period, group)
        new = np.stack(self._aligned(matrix, TRANSIT_FIELDS, f"set_transit({transit_period!r})"))
        stores = (self._transit, self._transit_zs, self._transit_sz)
        for store, (block, intrazonal) in zip(stores, self._blocks, strict=True):
            _skims.blend_transit(store[t], new[(slice(None), *block)], 1 / weight, intrazonal)
        self.version += 1

    def set_active(self, matrix: AequilibraeMatrix) -> None:
        """Set the walk and bike distances

        Parameters
        ----------
        matrix : aequilibrae.matrix.AequilibraeMatrix
            The cores `walk_distance` and `bike_distance`, km between centroids, not finite where there is no path. The
            store keeps the pairs of zones, and in a model with bike-and-ride the bike distances from zones to stations
            and back.
        """
        walk, bike = self._aligned(matrix, ACTIVE_FIELDS, "set_active")
        block, intrazonal = self._blocks[0]
        for field, values in enumerate((walk, bike)):
            _skims.blend_road(self._active[field : field + 1], values[block][None], 1, intrazonal, self._ratio)
        if self._bike_zs is not None and self._bike_sz is not None:
            for store, (block, intrazonal) in zip((self._bike_zs, self._bike_sz), self._blocks[1:], strict=True):
                _skims.blend_road(store[None], bike[block][None], 1, intrazonal, self._ratio)
        self.version += 1

    def get_road(self, period: str) -> AequilibraeMatrix:
        """The road skims of a period, as `set_road` takes them: a copy, which the model doesn't read

        Parameters
        ----------
        period : str
            A period of the settings.

        Returns
        -------
        aequilibrae.matrix.AequilibraeMatrix
            float32 cores `time`, `distance` and `toll` over `centroid_ids`, inf where unavailable.
        """
        p = _index(self.periods, period, "period")
        return self._matrix(ROAD_FIELDS, (self._road[p], self._road_zs[p], self._road_sz[p]), np.inf)

    def get_transit(self, transit_period: str, group: str | None = None) -> AequilibraeMatrix:
        """The transit skims of a transit period and group, as `set_transit` takes them

        A copy, which the model doesn't read.

        Parameters
        ----------
        transit_period : str
            A transit period of the settings.
        group : str, optional
            One of `transit_groups`; required only where there are several.

        Returns
        -------
        aequilibrae.matrix.AequilibraeMatrix
            float32 cores `ivt`, `wait`, `walk` and `boardings` over `centroid_ids`, all 0 where unavailable.
        """
        t = self._transit_at(transit_period, group)
        return self._matrix(TRANSIT_FIELDS, (self._transit[t], self._transit_zs[t], self._transit_sz[t]), 0.0)

    def get_active(self) -> AequilibraeMatrix:
        """The walk and bike distances, as `set_active` takes them: a copy, which the model doesn't read

        Returns
        -------
        aequilibrae.matrix.AequilibraeMatrix
            float32 cores `walk_distance` and `bike_distance` over `centroid_ids`, inf where unavailable.
        """
        matrix = self._matrix(ACTIVE_FIELDS, (self._active,), np.inf)
        if self._bike_zs is not None and self._bike_sz is not None:
            bike = matrix["bike_distance"]  # a view
            for store, (block, _) in zip((self._bike_zs, self._bike_sz), self._blocks[1:], strict=True):
                bike[block] = store
        return matrix

    def save(self, folder: str | Path) -> None:
        """Write the skims as OMX files, which `load` reads

        Parameters
        ----------
        folder : str or Path
            Created if missing. It gets the matrices of the getters over `centroid_ids`, with the index `main_index`:
            `road_<period>.omx` of each period, `<group>_<transit period>.omx` of each transit group and period, and
            `active.omx`. Existing files are replaced.
        """
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        for name, fields, stores in self._files():
            self._matrix(fields, stores, np.inf if fields == ROAD_FIELDS else 0.0).save_as_omx(
                folder / f"{name}.omx", mode="w"
            )
        self.get_active().save_as_omx(folder / "active.omx", mode="w")

    def load(self, folder: str | Path) -> None:
        """Take the skims that `save` wrote, as they were stored

        Parameters
        ----------
        folder : str or Path
            The folder of `save`, of a model whose centroids, periods, transit periods and groups these files cover.
        """
        folder = Path(folder)
        for name, fields, stores in self._files():
            values = _read_omx(folder, name, fields, self)
            for store, (block, _) in zip(stores, self._blocks, strict=True):
                store[:] = np.stack([full[block] for full in values])
        walk, bike = _read_omx(folder, "active", ACTIVE_FIELDS, self)
        block = self._blocks[0][0]
        self._active[:] = walk[block], bike[block]
        if self._bike_zs is not None and self._bike_sz is not None:
            self._bike_zs[:], self._bike_sz[:] = bike[self._blocks[1][0]], bike[self._blocks[2][0]]
        self.version += 1

    def _files(self) -> list[tuple[str, tuple[str, ...], tuple[np.ndarray, ...]]]:
        # The saved road and transit files: the name, the fields and the views of the blocks of each
        files = []
        for p, period in enumerate(self.periods):
            files.append((f"road_{period}", ROAD_FIELDS, (self._road[p], self._road_zs[p], self._road_sz[p])))
        for group in self.transit_groups:
            for transit_period in self.transit_periods:
                t = self._transit_at(transit_period, group)
                stores = (self._transit[t], self._transit_zs[t], self._transit_sz[t])
                files.append((f"{group}_{transit_period}", TRANSIT_FIELDS, stores))
        return files

    def _transit_at(self, transit_period: str, group: str | None) -> int:
        # The position of a transit period of a group in the transit blocks
        if group is None and len(self.transit_groups) > 1:
            raise ValueError(f"give the transit group: one of {', '.join(self.transit_groups)}")
        g = 0 if group is None else _index(self.transit_groups, group, "transit group")
        return g * len(self.transit_periods) + _index(self.transit_periods, transit_period, "transit period")

    def _aligned(self, matrix: AequilibraeMatrix, cores: Sequence[str], what: str) -> list[np.ndarray]:
        # The cores of a matrix as float64 (N, N) over the centroids, matched by the matrix's index; the kernels don't
        # check bounds
        index = pd.Index(np.asarray(matrix.index).astype(np.int64))
        at = index.get_indexer(self.centroid_ids)
        if (at < 0).any():
            missing = self.centroid_ids[at < 0][0]
            raise ValueError(f"{what}: the matrix's index has no centroid {missing}, which centroid_ids has")
        for core in cores:
            if core not in matrix:
                raise ValueError(f"{what}: the matrix has no core {core!r}; expected {', '.join(cores)}")
        if len(index) == len(at) and (at == np.arange(len(at))).all():
            return [np.asarray(matrix[core], np.float64) for core in cores]
        rows = np.ix_(at, at)
        return [np.asarray(matrix[core])[rows].astype(np.float64) for core in cores]

    def _matrix(self, fields: Sequence[str], stores: Sequence[np.ndarray], fill: float) -> AequilibraeMatrix:
        # An AequilibraeMatrix over the centroids of the fields of blocks (fields, rows, columns), in block order
        from aequilibrae.matrix import AequilibraeMatrix

        matrix = AequilibraeMatrix(index=self.centroid_ids)
        for field, name in enumerate(fields):
            full = np.full(self._shape, fill, np.float32)
            for store, (block, _) in zip(stores, self._blocks, strict=False):
                full[block] = store[field]
            matrix[name] = full
        return matrix


def _read_omx(folder: Path, name: str, fields: tuple[str, ...], store: SkimStore) -> list[np.ndarray]:
    from aequilibrae.matrix import AequilibraeMatrix

    path = folder / f"{name}.omx"
    if not path.is_file():
        raise ValueError(f"{folder}: no file {path.name} of the saved skims")
    return store._aligned(AequilibraeMatrix.from_omx(path), fields, path.name)


def _index(names: tuple[str, ...], name: str, what: str) -> int:
    if name not in names:
        raise ValueError(f"unknown {what} {name!r}; expected one of {', '.join(names)}")
    return names.index(name)
