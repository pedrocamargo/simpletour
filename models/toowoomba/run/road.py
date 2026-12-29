"""The road network of the project: free-flow skims, the assignment of each period and walk and bike paths.

The graph is that of the project, turn restrictions included: AequilibraE reads its `turn_restrictions` table, and they
apply to route choice and to the skims. `road.turn_restrictions: false` in `assignment.yml` leaves them out, and
`road.turn_penalties` adds minutes to turns at junctions (`turns.py`).
"""

import dataclasses

import numpy as np
import pandas as pd
from aequilibrae.matrix.aequilibrae_matrix import AequilibraeMatrix
from aequilibrae.project.project import Project
from aequilibrae.traffic import TrafficAssignment, TrafficClass
from aequilibrae.traffic.vdf import builtin_vdfs

from .turns import turn_table

METRES_PER_KM = 1000.0  # AequilibraE keeps link distances in metres


class RoadNetwork:
    """The road network of the project: free-flow skims, the assignment of each period and walk and bike paths

    Link times are minutes and link distances metres. With a `toll_field`, route choice adds the tolls to the time at
    `value_of_time`, in currency per hour. `link_types` scale the capacity and free-flow speed of the links of a
    `link_type`, and their VDF parameters where these are link fields, or else replace them.

    Parameters
    ----------
    project
        The open project.
    settings
        The `road` section of `assignment.yml`.
    centroid_ids
        Node ids of the centroids of the skims and demand: the zones, then the others.
    vehicles
        The vehicle classes besides the residents' cars, the `vehicles.classes` of `assignment.yml`: the passenger-car
        equivalent of each, or a mapping of `pce`, `toll_field` and `value_of_time`.
    residents
        The classes of the residents' vehicle trips, those of the demand model: `car`, or one per value-of-time band.
        Each takes the road's toll and value of time, or those of `value_of_time_by_band`.

    `link_flows` has the link results of each period's last assignment, and `classes` the passenger-car equivalent, toll
    field and value of time, in currency per minute, of each class, the residents' included.
    """

    def __init__(
        self,
        project: Project,
        settings: dict,
        centroid_ids: np.ndarray,
        vehicles: dict[str, float | dict] | None = None,
        residents: tuple[str, ...] = ("car",),
    ) -> None:
        self.project = project
        self.settings = settings
        self.centroid_ids = np.asarray(centroid_ids, np.int64)
        self.link_flows: dict[str, pd.DataFrame] = {}
        self._paths: dict = {}  # the networks of shortest_paths, by mode
        self.block_centroids = settings.get("block_centroid_flows", True)
        self.toll = settings.get("toll_field")
        self.value_of_time = settings["value_of_time"] / 60 if self.toll else 1.0  # currency per minute
        by_band = settings.get("value_of_time_by_band")
        if by_band and len(residents) > 1 and len(by_band) != len(residents):
            raise ValueError(f"assignment.yml: road.value_of_time_by_band: expected {len(residents)} values")
        self.residents = list(residents)
        self.classes = {}
        for i, name in enumerate(self.residents):
            value = by_band[i] / 60 if by_band and len(residents) > 1 else self.value_of_time
            self.classes[name] = (1.0, self.toll, value)
        for name, value in (vehicles or {}).items():
            self.classes[name] = class_values(value, self.toll, self.value_of_time)

        tolls = list(dict.fromkeys(toll for _, toll, _ in self.classes.values() if toll))
        self.skim_fields = [settings["distance_field"], *([self.toll] if self.toll else [])]
        vdf_fields = [value for value in settings["vdf_parameters"].values() if isinstance(value, str)]
        if any("of" in (entry or {}) for entry in (settings.get("link_types") or {}).values()):
            vdf_fields.append("speed")
        fields = [settings["time_field"], settings["capacity_field"], *self.skim_fields, *vdf_fields, *tolls]
        network = project.road.build_network(fields=list(dict.fromkeys(fields)), modes=[settings["mode"]])
        if (missing := np.setdiff1d(self.centroid_ids, network.lonlat.index)).size:
            raise ValueError(f"centroid ids that are not nodes of the project: {missing.tolist()}")
        links = network.links
        for field in tolls:  # untolled links are usually left empty
            columns = link_columns(links, field)
            links[columns] = links[columns].fillna(0.0)
        self.vdf_parameters = settings["vdf_parameters"]
        if settings.get("link_types"):
            links, self.vdf_parameters = apply_link_types(links, settings)
        turns = turn_table(project, links, network.turn_restrictions, network.lonlat, settings)
        self.network = dataclasses.replace(network, links=links, centroids=self.centroid_ids, turn_restrictions=turns)

    def free_flow_skims(self) -> dict[str, np.ndarray]:
        """Time (minutes), distance (km) and toll of the free-flow paths of least time plus toll"""
        time_field = self.settings["time_field"]
        graph = self.network.build_graph(
            self.settings["mode"],
            time_field,
            skimming=[time_field, *self.skim_fields],
            compact=True,
            remove_dead_ends=True,
            block_centroid_flows=self.block_centroids,
        )
        if self.toll:
            values = self.network.field_values
            graph.set_costs(values(time_field) + values(self.toll) / self.value_of_time)
        skims = dict(graph.compute_skims().results.skims)
        if self.toll:  # the time skim is the path cost, turn penalties included: take the tolls out of it
            cost = skims[time_field]
            minutes = np.full_like(cost, np.inf)
            np.subtract(cost, skims[self.toll] / self.value_of_time, out=minutes, where=np.isfinite(cost))
            skims[time_field] = minutes
        return self._model_skims(skims, time_field)

    def assign(self, period, demand: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Assign the vehicles of a period to equilibrium and skim the congested network

        Parameters
        ----------
        period
            One of the model's periods.
        demand
            Vehicle trips between the centroids by class: the residents' and those of `vehicles`.

        Returns
        -------
        dict
            Congested time, distance and toll, as `free_flow_skims`, of the residents' class (the middle one by band).
        """
        settings = self.settings
        links = self.network.links
        capacity = link_columns(links, settings["capacity_field"])
        factor = float(settings["capacity_factors"][period.name])
        links = links.assign(
            **{column: links[column].astype(np.float64) * factor for column in capacity}
        )
        assignment = TrafficAssignment(
            network=dataclasses.replace(self.network, links=links),
            classes=[self._traffic_class(name, trips) for name, trips in demand.items()],
            time_field=settings["time_field"],
            capacity_field=settings["capacity_field"],
            vdf=builtin_vdfs()[settings["vdf"].lower()],
            name_mapping=self.vdf_parameters,
            algorithm=settings["algorithm"],
            project=self.project,
        )
        flows = assignment.execute(max_iterations=settings["max_iter"], rgap=settings["rgap"])
        flows.attrs["report"] = {"convergence": assignment.assignment.convergence_report, "setup": assignment.info()}
        self.link_flows[period.name] = flows
        skims = assignment.skim_congested(self.skim_fields, return_matrices=True)
        skimmed = self.residents[len(self.residents) // 2]
        return self._model_skims(skims[skimmed].matrices, "__congested_time__")

    def distances(self, mode: str, zone_ids: np.ndarray) -> np.ndarray:
        """Shortest distances between zones on the graph of a mode, km"""
        field = self.settings["distance_field"]
        graph = self.project.road.build_graph(
            mode,
            field,
            fields=[],
            centroids=zone_ids,
            skimming=field,
            compact=True,
            remove_dead_ends=True,
            block_centroid_flows=self.block_centroids,
        )
        return graph.compute_skims().results.skims[field] / METRES_PER_KM

    def shortest_paths(self, name: str, mode: str, trips: np.ndarray, zone_ids: np.ndarray) -> pd.DataFrame:
        """Trips on each link by the shortest paths of a mode between zones, those of `distances`"""
        field = self.settings["distance_field"]
        matrix = AequilibraeMatrix(index=np.asarray(zone_ids))
        matrix[name] = np.asarray(trips, np.float64)
        if mode not in self._paths:
            network = self.project.road.build_network(fields=[field], modes=[mode])
            self._paths[mode] = dataclasses.replace(network, centroids=np.asarray(zone_ids, np.int64))
        options = {"block_centroid_flows": self.block_centroids}
        people = TrafficClass(name=name, mode=mode, cost=field, demand=matrix, graph_options=options)
        assignment = TrafficAssignment(network=self._paths[mode], classes=[people], project=self.project)
        return assignment.execute()[[f"{name}_ab", f"{name}_ba", f"{name}_tot"]]

    def _model_skims(self, skims, time_name: str) -> dict[str, np.ndarray]:
        distance = skims[self.settings["distance_field"]] / METRES_PER_KM
        toll = skims[self.toll] if self.toll else np.zeros_like(distance)
        return {"time": np.array(skims[time_name]), "distance": distance, "toll": toll}

    def _traffic_class(self, name: str, demand: np.ndarray) -> TrafficClass:
        matrix = AequilibraeMatrix(index=self.centroid_ids)
        matrix[name] = demand  # the link flow columns are named after it
        pce, toll, vot = self.classes[name]
        return TrafficClass(
            name=name,
            mode=self.settings["mode"],
            cost=self.settings["time_field"],
            demand=matrix,
            pce=pce,
            fixed_cost_field=toll,
            vot=vot,
            graph_options={"block_centroid_flows": self.block_centroids},
        )


def class_values(value: float | dict, toll: str | None, vot: float) -> tuple[float, str | None, float]:
    """A vehicle class's passenger-car equivalent, toll field and value of time in currency per minute

    `value` is the passenger-car equivalent, for a class with the toll and value of time of cars, or a mapping of `pce`,
    `toll_field` and `value_of_time` (per hour).
    """
    if not isinstance(value, dict):
        return float(value), toll, vot
    minute = value["value_of_time"] / 60 if "value_of_time" in value else vot
    return float(value["pce"]), value.get("toll_field", toll), minute


def apply_link_types(links: pd.DataFrame, road: dict) -> tuple[pd.DataFrame, dict]:
    """The links with the capacities and free-flow times of their `link_type`, and the VDF parameters to use

    The entry of a VDF parameter multiplies it if `vdf_parameters` gives a link field, and replaces it if a number. The
    result gets columns of its own, so that a field also read for something else keeps its values.

    An entry with `of` takes the links of those types whose posted `speed` is at least its `min_speed`.
    """
    entries = {link_type: entry or {} for link_type, entry in road["link_types"].items()}
    links = links.copy()
    for link_type, entry in entries.items():
        if "of" in entry:
            speed = links[link_columns(links, "speed")]
            fast = speed.where(speed > 0).min(axis=1) >= entry["min_speed"]
            links["link_type"] = links["link_type"].mask(fast & links["link_type"].isin(entry["of"]), link_type)
    if missing := sorted(entries.keys() - set(links["link_type"])):
        raise ValueError(f"assignment.yml: road.link_types: no link of mode {road['mode']!r} has the type {missing}")

    def by_type(key: str, other: float | pd.Series) -> pd.Series:
        values = {link_type: float(entry[key]) for link_type, entry in entries.items() if key in entry}
        return links["link_type"].map(values).astype(np.float64).fillna(other)

    factors = {road["capacity_field"]: by_type("capacity", 1.0), road["time_field"]: 1 / by_type("speed", 1.0)}
    for field, factor in factors.items():
        for column in link_columns(links, field):
            links[column] = links[column].astype(np.float64) * factor
    parameters = dict(road["vdf_parameters"])
    for name, source in road["vdf_parameters"].items():
        if not any(name in entry for entry in entries.values()):
            continue
        parameters[name] = field = f"link_type_{name}"
        if isinstance(source, str):
            for column in link_columns(links, source):
                links[field + column.removeprefix(source)] = links[column].astype(np.float64) * by_type(name, 1.0)
        else:
            links[field] = by_type(name, float(source))
    return links, parameters


def link_columns(links: pd.DataFrame, field: str) -> list[str]:
    """The columns of a link field: one, or one per direction"""
    return [column for column in (field, f"{field}_ab", f"{field}_ba") if column in links.columns]
