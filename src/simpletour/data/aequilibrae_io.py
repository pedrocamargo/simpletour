"""Road and active skims of an AequilibraE project, and transit skims from OMX files.

They are over the centroids: the zones, then the stations.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from aequilibrae.matrix.aequilibrae_matrix import AequilibraeMatrix, MatrixStore
from aequilibrae.traffic import TrafficAssignment, TrafficClass
from aequilibrae.traffic.vdf import builtin_vdfs

from simpletour import terms
from simpletour.data.settings import check_mapping, check_number

if TYPE_CHECKING:
    from aequilibrae.project.project import Project
    from aequilibrae.routing.graph import Graph

    from simpletour.data.settings import Settings
    from simpletour.data.stations import Stations

METRES_PER_KM = 1000.0  # AequilibraE keeps link distances in metres
ROAD_KEYS = (
    "mode",
    "time_field",
    "distance_field",
    "capacity_field",
    "algorithm",
    "max_iter",
    "rgap",
    "vdf",
    "vdf_parameters",
)
ROAD_OPTIONS = ("toll_field", "value_of_time", "block_centroid_flows", "background", "link_types")


class AequilibraeSupply:
    """Skims of an AequilibraE project: the Supply protocol of the feedback loop.

    Parameters
    ----------
    project
        Open AequilibraE project.
    settings
        Its ``aequilibrae``, ``periods``, ``transit_periods`` and ``folder`` (for relative OMX paths) are read. The
        link times of ``time_field`` are minutes and those of ``distance_field`` metres. With a ``toll_field``, route
        choice adds the tolls to the time at ``value_of_time``, in currency per hour. Road ``link_types`` scale the
        capacity and free-flow speed of the links of a ``link_type`` and replace their VDF parameters. A road
        ``background`` is fixed demand, one OMX file per period, that each assignment adds to the car trips; the skims
        leave out its external centroids.
    zone_ids
        int64[Z], node ids of the zone centroids.
    stations
        Their ``node_id`` are the centroids that follow the zones.
    """

    def __init__(self, project: Project, settings: Settings, zone_ids: np.ndarray, stations: Stations) -> None:
        self._project = project
        self._settings = settings
        self._stations = stations
        self._road = road = _road_settings(settings)
        self._block_centroids = road.get("block_centroid_flows", True)
        self._zone_ids = np.asarray(zone_ids, dtype=np.int64)
        self._centroids = np.concatenate([self._zone_ids, stations.node_id]).astype(np.int64)
        ids, count = np.unique(self._centroids, return_counts=True)
        if (count > 1).any():
            raise ValueError(
                "station node_id (station_id where the table has none) repeats a zone id or another station's node: "
                f"{ids[count > 1].tolist()}; give every station its own node of the project"
            )
        # The road graphs' centroids: those above, then the external ones of the background demand
        self._background: dict = road.get("background") or {}
        self._road_centroids = self._centroids
        if self._background:
            self._road_centroids = np.concatenate([self._centroids, self._external_centroids()])
        self._flows: dict[int, pd.DataFrame] = {}
        self._free_flow_km: np.ndarray | None = None

        self._toll = toll = road.get("toll_field") or None
        self._vot = road["value_of_time"] / 60 if toll else 1.0  # currency per minute
        # Each background core's passenger-car equivalent, toll field and value of time: the car's unless it has its own
        self._cores = {core: _core(value, toll, self._vot) for core, value in self._background.get("cores", {}).items()}
        tolls = list(
            dict.fromkeys([*([toll] if toll else []), *(field for _, field, _ in self._cores.values() if field)])
        )
        self._skim_fields = [road["distance_field"], *([toll] if toll else [])]
        vdf_fields = [value for value in road["vdf_parameters"].values() if isinstance(value, str)]
        fields = list(
            dict.fromkeys([road["time_field"], road["capacity_field"], *self._skim_fields, *vdf_fields, *tolls])
        )
        network = project.road.build_network(fields=fields, modes=[road["mode"]])
        missing = np.setdiff1d(self._road_centroids, network.lonlat.index)
        if missing.size:
            raise ValueError(
                f"zone ids, station or external node ids that are not nodes of the project: {missing.tolist()}"
            )
        links = network.links
        for field in tolls:  # untolled links are usually left empty
            columns = _link_columns(links, field)
            links[columns] = links[columns].fillna(0.0)
        self._vdf_parameters = road["vdf_parameters"]
        if link_types := road.get("link_types"):
            links, self._vdf_parameters = _apply_link_types(links, link_types, road)
        self._network = dataclasses.replace(network, links=links, centroids=self._road_centroids)

    def free_flow_road(self) -> np.ndarray:
        """Time, distance and toll of the free-flow paths of least time plus toll, float64 (3, N, N)."""
        time = self._road["time_field"]
        graph = self._network.build_graph(
            self._road["mode"],
            time,
            skimming=[time, *self._skim_fields],
            compact=True,
            remove_dead_ends=True,
            block_centroid_flows=self._block_centroids,
        )
        if self._toll:
            values = self._network.field_values
            graph.set_costs(values(time) + values(self._toll) / self._vot)
        skims = dict(_skim(graph))
        if self._toll:  # the time skim is the path cost, turn penalties included: take the tolls out of it
            cost, unreached = skims[time], np.full_like(skims[time], np.inf)
            skims[time] = np.subtract(cost, skims[self._toll] / self._vot, out=unreached, where=np.isfinite(cost))
        road = self._road_skims(skims, time)
        zones = len(self._zone_ids)
        self._free_flow_km = road[1, :zones, :zones].copy()
        return road

    def assign_road(self, period: int, demand: np.ndarray) -> np.ndarray:
        """Assign the car trips of a period, and any background demand, to equilibrium and skim the congested network.

        Parameters
        ----------
        period
            Index into ``Settings.periods``, whose ``capacity_factor`` multiplies the link capacities.
        demand
            float64 (N, N) car vehicle trips.

        Returns
        -------
        np.ndarray
            float64 (3, N, N): time, distance and toll.
        """
        road = self._road
        links = self._network.links
        factor = self._settings.periods[period].capacity_factor
        capacity = _link_columns(links, road["capacity_field"])
        links = links.assign(**{column: links[column].astype(np.float64) * factor for column in capacity})
        external = len(self._road_centroids) - len(self._centroids)
        car = np.pad(demand, (0, external)) if external else demand
        classes = [self._traffic_class("car", car, 1.0, self._toll, self._vot)]
        if self._background:
            classes += self._background_classes(period)
        assignment = TrafficAssignment(
            network=dataclasses.replace(self._network, links=links),
            classes=classes,
            time_field=road["time_field"],
            capacity_field=road["capacity_field"],
            vdf=builtin_vdfs()[road["vdf"].lower()],
            name_mapping=self._vdf_parameters,
            algorithm=road["algorithm"],
            project=self._project,
        )
        self._flows[period] = assignment.execute(max_iterations=road["max_iter"], rgap=road["rgap"])
        skims = assignment.skim_congested(self._skim_fields, return_matrices=True)
        return self._road_skims(skims["car"].matrices, "__congested_time__")

    def link_flows(self, period: int) -> pd.DataFrame:
        """Link results of the last assignment of a period, indexed by ``link_id``.

        Flows are by class, ``car`` and the background's cores, with their total in passenger-car equivalents (PCE).
        """
        return self._flows[period]

    def transit_skims(self, tperiod: int) -> np.ndarray | None:
        """In-vehicle, waiting and walking minutes, and boardings, of a transit period.

        The ``transit.skims`` section of the settings names one OMX file per transit period, with those cores in minutes
        and counts and a ``main_index`` mapping of centroid ids.

        Returns
        -------
        np.ndarray | None
            float64 (4, N, N), or None for a transit period without a file.
        """
        transit = self._settings.aequilibrae.get("transit") or {}
        file = (transit.get("skims") or {}).get(self._settings.transit_periods[tperiod])
        return None if file is None else self._omx_skims(self._settings.folder / file)

    def active_distances(self) -> np.ndarray:
        """Walk and bike distances between zones in km, float64 (2, Z, Z).

        Shortest distance on the graph of the mode's ``walk_mode`` or ``bike_mode``, or the road free-flow distance
        where the settings name none.
        """
        modes = [self._settings.aequilibrae.get(key) for key in ("walk_mode", "bike_mode")]
        if None in modes and self._free_flow_km is None:
            self.free_flow_road()
        distances = {mode: self._free_flow_km if mode is None else self._mode_distances(mode) for mode in set(modes)}
        self._free_flow_km = None  # kept from free_flow_road only until here
        return np.stack([distances[mode] for mode in modes])

    def _road_skims(self, skims: Mapping[str, np.ndarray], time: str) -> np.ndarray:
        n = len(self._centroids)  # without the external centroids of the background
        distance = skims[self._road["distance_field"]][:n, :n] / METRES_PER_KM
        toll = skims[self._toll][:n, :n] if self._toll else np.zeros_like(distance)
        return np.stack([skims[time][:n, :n], distance, toll])

    def _traffic_class(self, name: str, demand: np.ndarray, pce: float, toll: str | None, vot: float) -> TrafficClass:
        # Demand over the road centroids; its link flow columns are named after the matrix
        matrix = AequilibraeMatrix(index=self._road_centroids)
        matrix[name] = demand
        return TrafficClass(
            name=name,
            mode=self._road["mode"],
            cost=self._road["time_field"],
            demand=matrix,
            pce=pce,
            fixed_cost_field=toll,
            vot=vot,
            graph_options={"block_centroid_flows": self._block_centroids},
        )

    def _background_path(self, period: int) -> Path:
        name = self._settings.periods[period].name
        return self._settings.folder / self._background["path"].replace("{period}", name)

    def _external_centroids(self) -> np.ndarray:
        # The background's ids that aren't model centroids, after checking that each period has a file with the cores
        external = np.empty(0, np.int64)
        for period in range(len(self._settings.periods)):
            path = self._background_path(period)
            if not path.is_file():
                raise ValueError(f"settings: aequilibrae.road.background.path: no file {path}")
            with MatrixStore(path) as store:
                if missing := [core for core in self._background["cores"] if core not in store]:
                    raise ValueError(f"{path} lacks the cores {missing}")
                external = np.union1d(external, np.setdiff1d(store.index.astype(np.int64), self._centroids))
        return external

    def _background_classes(self, period: int) -> list[TrafficClass]:
        matrices = AequilibraeMatrix.from_omx(self._background_path(period), subset=list(self._cores))
        position = pd.Index(self._road_centroids).get_indexer(matrices.index.astype(np.int64))
        classes = []
        for core, (pce, toll, vot) in self._cores.items():
            demand = np.zeros((len(self._road_centroids),) * 2)
            demand[np.ix_(position, position)] = matrices[core]
            classes.append(self._traffic_class(core, demand, pce, toll, vot))
        return classes

    def _mode_distances(self, mode: str) -> np.ndarray:
        field = self._road["distance_field"]
        graph = self._project.road.build_graph(
            mode,
            field,
            fields=[],
            centroids=self._zone_ids,
            skimming=field,
            compact=True,
            remove_dead_ends=True,
            block_centroid_flows=self._block_centroids,
        )
        return _skim(graph)[field] / METRES_PER_KM

    def _omx_skims(self, path: Path) -> np.ndarray:
        skims = AequilibraeMatrix.from_omx(path, subset=list(terms.TRANSIT_FIELDS))
        position = pd.Index(skims.index).get_indexer(self._centroids)
        if (position < 0).any():
            raise ValueError(f"{path} lacks the centroids {self._centroids[position < 0].tolist()}")
        cells = np.ix_(position, position)
        return np.stack([skims[field][cells] for field in terms.TRANSIT_FIELDS], dtype=np.float64)


def _road_settings(settings: Settings) -> dict:
    """The `road` section of the `aequilibrae` settings, all of which is validated"""
    where = "settings: aequilibrae"
    section = check_mapping(settings.aequilibrae, where, ("road", "walk_mode", "bike_mode", "transit"), ("road",))
    road = check_mapping(section["road"], f"{where}.road", (*ROAD_KEYS, *ROAD_OPTIONS), ROAD_KEYS)
    functions = builtin_vdfs()
    if str(road["vdf"]).lower() not in functions:
        raise ValueError(f"{where}.road.vdf: unknown function {road['vdf']!r}; expected one of {', '.join(functions)}")
    if not isinstance(road["vdf_parameters"], dict):
        raise ValueError(f"{where}.road.vdf_parameters: expected a mapping, got {road['vdf_parameters']!r}")
    value = road.get("value_of_time")
    if road.get("toll_field") and not (isinstance(value, int | float) and value > 0):
        raise ValueError(f"{where}.road.value_of_time: toll_field needs a positive value in currency per hour")
    if (background := road.get("background")) is not None:
        _check_background(background, f"{where}.road.background", bool(road.get("toll_field")))
    if (link_types := road.get("link_types")) is not None:
        _check_link_types(link_types, f"{where}.road.link_types", road["vdf_parameters"])
    where = f"{where}.transit"
    transit = check_mapping(section.get("transit"), where, ("skims",))
    names = settings.transit_periods  # one without a file has no transit
    skims = check_mapping(transit.get("skims"), f"{where}.skims", names, what="transit period")
    enabled = [mode for mode in terms.TRANSIT_MODES if settings.modes_enabled[terms.MODES.index(mode)]]
    if enabled and not skims:
        modes = ", ".join(enabled)
        raise ValueError(f"{where}.skims: no transit skims for the modes {modes}; name OMX files or remove the modes")
    return road


def _check_link_types(value: object, where: str, parameters: dict) -> None:
    allowed = ("capacity", "speed", *parameters)
    for link_type, entry in check_mapping(value, where, what="link type").items():
        for key, number in check_mapping(entry, f"{where}.{link_type}", allowed).items():
            if check_number(number, f"{where}.{link_type}.{key}") <= 0 and key in ("capacity", "speed"):
                raise ValueError(f"{where}.{link_type}.{key}: the factor must be positive")


def _apply_link_types(links: pd.DataFrame, link_types: dict, road: dict) -> tuple[pd.DataFrame, dict]:
    # The links with the capacities and free-flow times of their types, and the fields or numbers that the VDF reads.
    # An overridden parameter gets columns of its own, so that a field also read for something else keeps its values
    entries = {link_type: entry or {} for link_type, entry in link_types.items()}
    if missing := sorted(entries.keys() - set(links["link_type"])):
        raise ValueError(
            f"settings: aequilibrae.road.link_types: no link of mode {road['mode']!r} has the link_type {missing}; "
            f"the network has {sorted(links['link_type'].dropna().unique())}"
        )

    def by_type(key: str, other: float | pd.Series) -> pd.Series:
        values = {link_type: float(entry[key]) for link_type, entry in entries.items() if key in entry}
        return links["link_type"].map(values).astype(np.float64).fillna(other)

    factors = {road["capacity_field"]: by_type("capacity", 1.0), road["time_field"]: 1 / by_type("speed", 1.0)}
    for field, factor in factors.items():
        for column in _link_columns(links, field):
            links[column] = links[column].astype(np.float64) * factor
    parameters = dict(road["vdf_parameters"])
    for name, source in road["vdf_parameters"].items():
        if not any(name in entry for entry in entries.values()):
            continue
        parameters[name] = field = f"link_type_{name}"
        if isinstance(source, str):
            for column in _link_columns(links, source):
                links[field + column.removeprefix(source)] = by_type(name, links[column].astype(np.float64))
        else:
            links[field] = by_type(name, float(source))
    return links, parameters


def _check_background(value: object, where: str, road_toll: bool) -> None:
    background = check_mapping(value, where, ("path", "cores"), ("path", "cores"))
    if "{period}" not in str(background["path"]):
        raise ValueError(f"{where}.path: expected a file name with {{period}}, got {background['path']!r}")
    cores = check_mapping(background["cores"], f"{where}.cores", what="core")
    if not cores or "car" in cores:  # the model's own class
        raise ValueError(f"{where}.cores: expected one or more cores, none of them named car")
    for core, value in cores.items():
        at = f"{where}.cores.{core}"
        spec = (
            check_mapping(value, at, ("pce", "toll_field", "value_of_time"), ("pce",))
            if isinstance(value, dict)
            else {"pce": value}
        )
        if check_number(spec["pce"], at) <= 0:
            raise ValueError(f"{at}: the passenger-car equivalent must be positive")
        if "value_of_time" in spec and check_number(spec["value_of_time"], f"{at}.value_of_time") <= 0:
            raise ValueError(f"{at}.value_of_time: expected a positive value in currency per hour")
        if spec.get("toll_field") and "value_of_time" not in spec and not road_toll:
            raise ValueError(f"{at}.toll_field: needs a value_of_time, as the road has no toll_field")


def _core(value: float | dict, toll: str | None, vot: float) -> tuple[float, str | None, float]:
    # A background core's passenger-car equivalent, toll field and value of time in currency per minute
    if not isinstance(value, dict):
        return float(value), toll, vot
    minute = value["value_of_time"] / 60 if "value_of_time" in value else vot
    return float(value["pce"]), value.get("toll_field", toll), minute


def _skim(graph: Graph) -> Mapping[str, np.ndarray]:
    return graph.compute_skims().results.skims


def _link_columns(links: pd.DataFrame, field: str) -> list[str]:
    # A link field is one column, or one per direction
    return [column for column in (field, f"{field}_ab", f"{field}_ba") if column in links.columns]
