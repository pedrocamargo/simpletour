"""The routes of cyclists: the path-size logit of Broach, Dill and Gliebe.

Broach, J., Dill, J. and Gliebe, J. (2012), Where do cyclists ride? A route choice model developed with revealed
preference GPS data, Transportation Research Part A 46(10), 1730-1740, estimated on 1,449 trips in Portland, Oregon. The
coefficients are those of table 2 of its conference paper (2011). The utility of a route is

    b_d ln(miles) + b_t turns per mile + sum_k b_k (share of the length with attribute k) + b_ps ln(path size)

where the attributes are classes of upslope, classes of daily traffic, and bicycle paths. Commuters, on their way to or
from work, mind distance and traffic more.

AequilibraE's route choice adds the costs of links, so the utility is linearised about a route of L miles: a link costs
|b_d| / L times its miles, times 1 + sum_k (b_k / b_d) x_k, with x_k the share of the link with attribute k, and a turn
b_t / b_d miles. The trips are split in bands of shortest distance, each with its mean as L. The routes of a pair of
zones come from a breadth-first search with link elimination (BFSLE).

`cycling.yml` has the parameters: the model's, and those that adapt it, which say why. The links need the fields of
`UPSLOPES` in each direction. Left out for lack of data: bicycle lanes (so every road has its traffic's penalty),
bicycle boulevards, signals, stop signs and the crossings of busy roads.

`save_choice_sets` keeps the routes behind a table of the results database, as AequilibraE does.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import shapely
import yaml
from aequilibrae.matrix.aequilibrae_matrix import AequilibraeMatrix
from aequilibrae.project.project import Project
from aequilibrae.route_choice import RouteChoice

METRES_PER_MILE = 1609.344
KEYS = {
    "coefficients", "path_size", "routes", "bands_km", "turn_degrees", "traffic_classes", "fast_kmh",
    "fast_min_traffic", "bike_path_types", "projected_crs",
}  # fmt: skip
COEFFICIENTS = {"ln_miles", "turns_per_mile", "upslope", "traffic", "bike_path"}
TYPES = ("commute", "other")
UPSLOPES = ("slope_2_4", "slope_4_6", "slope_6up")  # link fields: shares of the length with an upslope of so many %
WAYS = ("ab", "ba")
PAIR = ["origin id", "destination id"]


class CyclingNetwork:
    """The network open to bicycles, with what cyclists see of it

    Parameters
    ----------
    project
        The open project.
    path
        `cycling.yml`.
    mode
        The mode of the links open to bicycles.
    zone_ids
        The zones.

    `routes` has the choice sets of the last assignment, with their probabilities, `trips` its trips by pair of zones,
    type and period, and `links` the links, with their daily `traffic` and its class, 0 to 3, as cyclists see it.
    """

    def __init__(self, project: Project, path: Path, mode: str, zone_ids: np.ndarray) -> None:
        self.settings = read_settings(path)
        self.mode = mode
        self.zone_ids = np.asarray(zone_ids, np.int64)
        table = gpd.GeoDataFrame(project.tables.links.data, crs=4326).set_index("link_id")
        fields = [f"{name}_{way}" for name in UPSLOPES for way in WAYS]
        if missing := [name for name in fields if name not in table]:
            raise ValueError(f"the links have no slopes: {missing[0]} is missing")
        self.links = table[table.modes.str.contains(mode)].to_crs(self.settings["projected_crs"])
        if (unknown := self.links[fields].isna().any(axis=1)).any():
            raise ValueError(f"links open to bicycles without a slope: {self.links.index[unknown][:10].tolist()}")
        self.links["miles"] = self.links["distance"] / METRES_PER_MILE
        self.connector = self.links.link_type == "centroid_connector"
        self.bike_path = self.links.link_type.isin(self.settings["bike_path_types"])
        self.turns = turning_movements(self.links[~self.connector], self.settings["turn_degrees"])
        self.network = project.road.build_network(fields=["distance"], modes=[mode])
        self.routes = self.trips = pd.DataFrame()

    def set_traffic(self, vehicles: pd.Series) -> None:
        """Class the roads by the vehicles that use them in a day, in both directions, by link id

        The two carriageways of a divided road are added. Speed is not in Broach's model: here a road posted above the
        first `fast_kmh` counts a class higher, and from the second two, if it has `fast_min_traffic` vehicles a day.
        """
        settings, links = self.settings, self.links
        links["traffic"] = with_other_carriageway(links, vehicles.reindex(links.index).fillna(0.0))
        speed = links[["speed_ab", "speed_ba"]].max(axis=1)
        fast, very_fast = settings["fast_kmh"]
        shift = ((speed > fast).astype(int) + (speed >= very_fast)) * (links.traffic >= settings["fast_min_traffic"])
        level = np.minimum(np.digitize(links.traffic, settings["traffic_classes"]) + shift, 3)
        links["traffic_class"] = level.where(~(self.bike_path | self.connector), 0).astype(int)

    def assign(self, trips: pd.DataFrame, shortest_km: np.ndarray, periods: list[str]) -> dict[str, pd.DataFrame]:
        """Spread bicycle trips over their routes

        Parameters
        ----------
        trips
            One row each: `origin` and `destination`, as positions among the zones, `period`, as a position in
            `periods`, and whether it is a `commute`. Those within a zone are not assigned.
        shortest_km
            The shortest distance between zones by bicycle.
        periods
            Names of the periods.

        Returns
        -------
        dict
            For each period, the bicycles on each link by direction, `bike_ab` and `bike_ba`, and in both, `bike_tot`.
        """
        trips = trips[trips.origin != trips.destination]
        miles = shortest_km[trips.origin, trips.destination] * 1000 / METRES_PER_MILE
        bands = np.digitize(miles * METRES_PER_MILE / 1000, self.settings["bands_km"])
        by_type = np.where(trips.commute, *TYPES)
        columns = [f"{period}_{way}" for period in periods for way in WAYS]
        volumes, routes = pd.DataFrame(0.0, index=self.links.index, columns=columns), []
        for kind in TYPES:
            for band in np.unique(bands[by_type == kind]):
                chosen = (by_type == kind) & (bands == band)
                table, load = self._choose(trips[chosen], kind, miles[chosen].mean(), periods)
                routes.append(table.assign(type=kind, band=band))
                volumes = volumes.add(load.reindex(self.links.index)[columns].fillna(0.0))
        self.routes = pd.concat(routes, ignore_index=True) if routes else pd.DataFrame()
        names = [self.zone_ids[trips.origin], self.zone_ids[trips.destination], by_type, np.take(periods, trips.period)]
        self.trips = pd.DataFrame(dict(zip([*PAIR, "type", "period"], names, strict=True))).value_counts().reset_index()
        out = {}
        for period in periods:
            flows = volumes[[f"{period}_ab", f"{period}_ba"]].set_axis(["bike_ab", "bike_ba"], axis=1)
            out[period] = flows.assign(bike_tot=flows.sum(axis=1))
        return out

    def choice_sets(self, period: str) -> pd.DataFrame:
        """The routes of the pairs of zones with trips in a period of the last assignment

        Commuters and others choose among the same pair's routes with other probabilities. Here those of each `type`
        are multiplied by its share of the pair's trips in the period, so that they add up to 1 over the pair, and the
        trips times the probabilities are the bicycles on the links.
        """
        trips = self.trips[self.trips.period == period].drop(columns="period")
        trips["share"] = trips["count"] / trips.groupby(PAIR)["count"].transform("sum")
        sets = self.routes.astype(dict.fromkeys(PAIR, np.int64)).merge(trips.drop(columns="count"), on=[*PAIR, "type"])
        sets["probability"] *= sets.pop("share")
        return sets.drop(columns="band").sort_values(PAIR, kind="stable", ignore_index=True)

    def length_factors(self, kind: str) -> pd.DataFrame:
        """How much longer a type of cyclist finds each link in each direction, for its slope, traffic or path"""
        beta = self.settings["coefficients"][kind]
        factor = {}
        for way in WAYS:
            factor[way] = 1.0 + self.bike_path * beta["bike_path"] / beta["ln_miles"]
            for name, value in zip(UPSLOPES, beta["upslope"], strict=True):
                factor[way] += self.links[f"{name}_{way}"] * value / beta["ln_miles"]
            for level, value in enumerate(beta["traffic"], start=1):
                factor[way] += (self.links.traffic_class == level) * value / beta["ln_miles"]
        return pd.DataFrame(factor)

    def _choose(self, trips, kind: str, miles: float, periods: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
        """The routes and link volumes of the trips of a type and band, whose mean shortest distance is `miles`"""
        beta, links = self.settings["coefficients"][kind], self.network.links
        theta = -beta["ln_miles"] / miles
        cost = self.length_factors(kind).mul(self.links.miles, axis=0) * theta
        for way in WAYS:
            links[f"route_cost_{way}"] = links.link_id.map(cost[way])
        graph = self.network.build_graph(
            self.mode,
            cost="route_cost",
            centroids=self.zone_ids,
            compact=True,
            block_centroid_flows=True,
            turn_restrictions=self.turns.assign(penalty=theta * beta["turns_per_mile"] / beta["ln_miles"]),
        )
        demand = AequilibraeMatrix(index=self.zone_ids)
        for i, period in enumerate(periods):
            now = trips[trips.period == i]
            demand[period] = np.zeros((len(self.zone_ids),) * 2)
            np.add.at(demand[period], (now.origin.to_numpy(), now.destination.to_numpy()), 1.0)
        choice = RouteChoice(graph)
        choice.set_choice_set_generation(
            "bfsle", max_routes=self.settings["routes"], beta=self.settings["path_size"], seed=1
        )
        choice.set_demand(demand)
        choice.execute(perform_assignment=True)
        return choice.get_results(), choice.get_load_results()


def save_choice_sets(folder: Path, routes: pd.DataFrame) -> None:
    """Save route sets, in the columns of `RouteChoice.get_results`, as the path files of a result

    `folder` is `path_files/<table>` in the project or scenario, with the name of the result's table, and is replaced.
    As AequilibraE's own, the file is `choice_sets_0.parquet`, by origin, and `RouteChoice.execute_from_path_files`
    reads the folder.
    """
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    routes = routes.sort_values("origin id", kind="stable").astype(dict.fromkeys(PAIR, np.uint64))
    table = pa.Table.from_pandas(routes, preserve_index=False)
    pq.write_table(table, folder / "choice_sets_0.parquet", compression="zstd", row_group_size=4096)


def read_settings(path: Path) -> dict:
    """`cycling.yml`, with its keys checked"""
    settings = yaml.safe_load(path.read_text(encoding="utf-8"))
    if settings.keys() != KEYS:
        raise ValueError(f"{path.name}: missing or unknown keys {sorted(settings.keys() ^ KEYS)}")
    for kind in TYPES:
        beta = settings["coefficients"].get(kind, {})
        if beta.keys() != COEFFICIENTS:
            raise ValueError(f"{path.name}: {kind}: missing or unknown keys {sorted(beta.keys() ^ COEFFICIENTS)}")
        if not beta["ln_miles"] < 0:
            raise ValueError(f"{path.name}: {kind}.ln_miles: expected a negative number, got {beta['ln_miles']!r}")
    return settings


def with_other_carriageway(links: gpd.GeoDataFrame, volume: pd.Series, reach: float = 40.0) -> pd.Series:
    """Volumes in both directions of a road: a one-way link gets that of the nearest one within `reach` metres that has
    its name and runs the other way."""
    one_way = links[(links.direction != 0) & links.name.notna() & (volume > 0)]
    if one_way.empty:
        return volume
    lines = one_way.geometry.to_numpy()
    ends = shapely.get_coordinates(shapely.get_point(lines, [[0], [-1]])).reshape(2, -1, 2)
    travel = (ends[1] - ends[0]) * one_way.direction.to_numpy()[:, None]
    bearing = np.degrees(np.arctan2(travel[:, 1], travel[:, 0]))
    middle = shapely.line_interpolate_point(lines, 0.5, normalized=True)
    first, second = shapely.STRtree(lines).query(middle, predicate="dwithin", distance=reach)
    opposite = np.abs((bearing[first] - bearing[second] + 180) % 360 - 180) > 150
    names = one_way.name.to_numpy()
    chosen = opposite & (names[first] == names[second])
    pairs = pd.DataFrame({"first": first[chosen], "second": second[chosen]})
    pairs["gap"] = shapely.distance(middle[pairs["first"]], lines[pairs["second"]])
    pairs = pairs.sort_values(["gap", "second"], kind="stable").drop_duplicates("first")
    out = volume.copy()
    out.loc[one_way.index[pairs["first"]]] += volume.loc[one_way.index[pairs["second"]]].to_numpy()
    return out


def turning_movements(streets: gpd.GeoDataFrame, degrees: float, reach: float = 15.0) -> pd.DataFrame:
    """The movements that count as a turn: those through a node where three or more streets meet, whose heading, over
    `reach` metres on each side, changes by more than so many degrees. Nodes `from_node`, `via_node` and `to_node`."""
    arcs = []
    for way, start, end in ((1, "a_node", "b_node"), (-1, "b_node", "a_node")):
        part = streets[streets.direction * way >= 0]
        lines = part.geometry.to_numpy() if way > 0 else shapely.reverse(part.geometry.to_numpy())
        length = shapely.length(lines)
        step = np.minimum(reach, length)
        points = [
            shapely.get_coordinates(shapely.line_interpolate_point(lines, at))
            for at in (np.zeros(len(lines)), step, length - step, length)
        ]
        out, into = points[1] - points[0], points[3] - points[2]
        arcs.append(
            pd.DataFrame(
                {
                    "from_node": part[start].to_numpy(),
                    "to_node": part[end].to_numpy(),
                    "heading_out": np.degrees(np.arctan2(out[:, 1], out[:, 0])),
                    "heading_in": np.degrees(np.arctan2(into[:, 1], into[:, 0])),
                }
            )
        )
    arcs = pd.concat(arcs, ignore_index=True)
    movements = arcs.rename(columns={"to_node": "via_node"}).merge(
        arcs.rename(columns={"from_node": "via_node"}), on="via_node", suffixes=("", "_next")
    )
    joined = arcs[["from_node", "to_node"]].to_numpy()
    neighbours = pd.DataFrame(np.vstack([joined, joined[:, ::-1]]), columns=["node", "other"]).drop_duplicates()
    junctions = neighbours.node.value_counts().loc[lambda n: n >= 3].index
    change = (movements.heading_out_next - movements.heading_in + 180) % 360 - 180
    is_turn = (change.abs() > degrees) & (movements.from_node != movements.to_node) & movements.via_node.isin(junctions)
    return movements.loc[is_turn, ["from_node", "via_node", "to_node"]].drop_duplicates().reset_index(drop=True)
