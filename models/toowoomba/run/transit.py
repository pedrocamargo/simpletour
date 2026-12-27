"""Public transport of the run: skims and passengers from the timetable in the project's transit database.

AequilibraE's transit graph and optimal strategies (Spiess and Florian, 1989), with walking links and frequencies of our
own. The `transit` section of `assignment.yml` holds the parameters:

- `service`: the hours of the timetable that each transit period of `settings.yml` takes;
- `walk_speed_kmh`, `walk_detour`: the speed, and the length of a walk over the straight line;
- `max_access_m`: zones reach every stop within this straight line, or the nearest one if none is;
- `max_served_m`: zones farther than this from every stop have no public transport;
- `max_transfer_m`: walks between stops to change lines;
- `boarding_penalty_min`: minutes that a boarding adds in the choice of path, not in the skims;
- `max_wait_min`: the longest expected wait for a line. Otherwise it is half of its mean headway;
- `projected_crs`: a coordinate system in metres.
"""

import geopandas as gpd
import numpy as np
import pandas as pd
from aequilibrae.matrix import AequilibraeMatrix
from aequilibrae.transit import TransitAssignment, TransitClass
from aequilibrae.transit.transit_graph_builder import TransitGraphBuilder
from scipy.spatial import KDTree

SKIMS = ("ivt", "wait", "walk", "boardings")  # minutes, and a count
KEYS = (
    "service", "walk_speed_kmh", "walk_detour", "max_access_m", "max_served_m", "max_transfer_m",
    "boarding_penalty_min", "max_wait_min", "projected_crs",
)  # fmt: skip


class TransitNetwork:
    """The transit graph of each transit period, over the zones and any park-and-ride and kiss-and-ride stations.

    `ids` are these centroids in ascending order, that of the skims and of the trips to assign.
    """

    def __init__(self, project, settings: dict, ids: np.ndarray) -> None:
        self.project, self.settings = project, settings
        self.ids = np.sort(np.asarray(ids, np.int64))
        self.crs = settings["projected_crs"]
        self.penalty = 60 * settings["boarding_penalty_min"]  # the graph is in seconds
        nodes = project.tables.nodes.data
        nodes = nodes[nodes.node_id.isin(self.ids)].rename(columns={"node_id": "zone_id"})
        self.centroids = nodes[["zone_id", "geometry"]]
        with project.transit_connection as conn:
            self.departures = pd.read_sql(
                "SELECT pattern_id, seq, departure FROM trips_schedule JOIN trips USING (trip_id)", conn
            )
            self.segments = pd.read_sql(
                "SELECT transit_link, pattern_id, seq, from_stop, to_stop, distance, shortname AS route "
                "FROM route_links JOIN routes USING (pattern_id)",
                conn,
            )
            self.stops = pd.read_sql("SELECT stop_id, name FROM stops", conn)
        self.networks = {period: self._build(*hours) for period, hours in settings["service"].items()}

    def skims(self, period: str) -> dict[str, np.ndarray]:
        """In-vehicle, waiting and walking minutes and boardings between the `ids`; all 0 where there is no path"""
        graph, _, served = self.networks[period]
        ones = np.ones((len(self.ids),) * 2)
        result = self._assign(graph, ones, ["trav_time", "ivt", "walk", "boardings"]).results.skims
        # the expected time is waiting, riding, walking and one penalty per boarding (boarding edges take no time)
        with np.errstate(invalid="ignore"):  # pairs without a path are infinite
            wait = result["trav_time"] - result["ivt"] - result["walk"] - self.penalty * result["boardings"]
        cores = {
            "ivt": result["ivt"] / 60,
            "wait": np.maximum(wait, 0) / 60,
            "walk": result["walk"] / 60,
            "boardings": np.array(result["boardings"]),
        }
        available = np.outer(served, served) & (cores["boardings"] > 0) & ~np.eye(len(ones), dtype=bool)
        for values in cores.values():
            available &= np.isfinite(values)
        return {name: np.where(available, values, 0.0) for name, values in cores.items()}

    def assign(self, period: str, trips: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Assign person trips between the `ids` to the service of a transit period

        Returns the passengers of each `transit_link` of the `route_links` table, with those who board at its first
        stop and leave at its last, and the boardings and alightings of each stop.
        """
        graph, edges, _ = self.networks[period]
        volume = self._assign(graph, trips, []).results.get_load_results().volume
        edges = edges.assign(volume=volume.reindex(edges.link_id).to_numpy())
        kinds = {"on-board": "passengers", "boarding": "boardings", "alighting": "alightings", "walking": "alightings"}
        edges = edges.assign(measure=edges.link_type.map(kinds)).dropna(subset=["measure"])
        columns = ["passengers", "boardings", "alightings"]

        by_segment = edges.pivot_table("volume", ["pattern_id", "line_seg_idx"], "measure", "sum", fill_value=0.0)
        by_segment = by_segment.reindex(columns=columns, fill_value=0.0).rename_axis(["pattern_id", "seq"])
        segments = self.segments.merge(by_segment.reset_index(), on=["pattern_id", "seq"])
        by_stop = edges[edges.measure != "passengers"].pivot_table(
            "volume", "stop_id", "measure", "sum", fill_value=0.0
        )
        stops = self.stops.merge(by_stop.reindex(columns=columns[1:], fill_value=0.0).reset_index(), on="stop_id")
        return segments.set_index("transit_link"), stops.set_index("stop_id")

    def _assign(self, graph, trips: np.ndarray, skims: list[str]) -> TransitClass:
        graph.set_skimming_fields(skims)
        demand = AequilibraeMatrix(index=self.ids)
        demand["transit"] = np.asarray(trips, np.float64)
        passengers = TransitClass(name="transit", graph=graph, matrix=demand)
        assignment = TransitAssignment()
        assignment.add_class(passengers)
        assignment.set_time_field("trav_time")
        assignment.set_frequency_field("freq")
        assignment.set_algorithm("optimal-strategies")
        assignment.execute(log_specification=False)
        return passengers

    def _walk_time(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        # seconds on foot between points in metres
        return np.hypot(*(a - b).T) * self.settings["walk_detour"] / (self.settings["walk_speed_kmh"] / 3.6)

    def _build(self, first: float, last: float):
        """The graph of the service between two hours, its edges, and whether each zone is served"""
        settings = self.settings
        start, end = round(first * 3600), round(last * 3600)
        builder = TransitGraphBuilder(self.project, projected_crs=self.crs, with_walking_edges=False)
        builder.start, builder.end = start, end  # the service hours, which join several periods of the model
        builder.uniform_dwell_time = 0
        builder.alighting_penalty = self.penalty
        builder.add_zones(self.centroids, from_crs="EPSG:4326")
        builder.create_graph()

        vertices = builder.vertices
        xy = gpd.GeoSeries.from_wkb(vertices.geometry, crs=4326).to_crs(self.crs)
        vertices = vertices.assign(x=xy.x, y=xy.y)
        stops = vertices[vertices.node_type == "stop"]
        origins = vertices[vertices.node_type == "origin"].sort_values("taz_id")
        destinations = vertices[vertices.node_type == "destination"].sort_values("taz_id")
        stop_xy, zone_xy = stops[["x", "y"]].to_numpy(), origins[["x", "y"]].to_numpy()
        tree = KDTree(stop_xy)
        nearest_distance, nearest = tree.query(zone_xy)
        near = tree.query_ball_point(zone_xy, settings["max_access_m"])
        zone, stop = np.array([(z, s) for z, found in enumerate(near) for s in found or [nearest[z]]]).T
        walk = self._walk_time(zone_xy[zone], stop_xy[stop])

        # in the builder's naming, b_node is the tail of an edge and a_node its head
        stop_node = stops.node_id.to_numpy()
        connector = {"trav_time": walk, "walk": walk, "freq": np.inf}
        access = pd.DataFrame({"b_node": origins.node_id.to_numpy()[zone], "a_node": stop_node[stop], **connector})
        egress = pd.DataFrame({"b_node": stop_node[stop], "a_node": destinations.node_id.to_numpy()[zone], **connector})
        edges = builder.edges

        pairs = tree.query_pairs(settings["max_transfer_m"], output_type="ndarray")
        i, j = np.r_[pairs[:, 0], pairs[:, 1]], np.r_[pairs[:, 1], pairs[:, 0]]
        hops = pd.DataFrame(
            {"a_node": stop_node[i], "to": stop_node[j], "walk": self._walk_time(stop_xy[i], stop_xy[j])}
        )
        transfers = edges[edges.link_type == "alighting"].merge(hops, on="a_node")
        transfers = transfers.assign(
            a_node=transfers.to, trav_time=transfers.trav_time + transfers.walk, link_type="walking"
        ).drop(columns="to")

        departures = self.departures
        in_period = departures[(departures.departure >= start) & (departures.departure < end)]
        count = in_period.groupby(["pattern_id", "seq"]).size()
        boarding = edges.link_type == "boarding"
        pattern = edges.line_id[boarding].str.rsplit("_", n=1).str[-1].astype(np.int64)
        n = count.reindex(pd.MultiIndex.from_arrays([pattern, edges.line_seg_idx[boarding]]), fill_value=0).to_numpy()
        edges.loc[boarding, "freq"] = np.maximum(2 * n / (end - start), 1 / (60 * settings["max_wait_min"]))
        edges = edges.drop(edges.index[boarding][n == 0])

        edges = pd.concat(
            [
                edges[~edges.link_type.isin(["access_connector", "egress_connector"])],
                access.assign(link_type="access_connector"),
                egress.assign(link_type="egress_connector"),
                transfers,
            ],
            ignore_index=True,
        )
        edges = edges.fillna(
            {"line_id": "", "stop_id": "", "o_line_id": "", "d_line_id": "", "line_seg_idx": -1, "walk": 0}
        )
        # an edge of no time ties two nodes, and the assignment then loses some of the passengers between them
        edges["trav_time"] = edges.trav_time.clip(lower=0.001)
        edges["link_id"], edges["direction"] = np.arange(1, len(edges) + 1), 1
        edges["ivt"] = edges.trav_time.where(edges.link_type.isin(["on-board", "dwell"]), 0.0)
        edges["boardings"] = (edges.link_type == "boarding").astype(float)
        builder.edges = edges
        graph = builder.to_transit_graph()

        kept = edges[["link_id", "link_type", "line_seg_idx", "stop_id"]].copy()
        kept["pattern_id"] = pd.to_numeric(edges.line_id.str.rsplit("_", n=1).str[-1], errors="coerce")
        return graph, kept, nearest_distance <= settings["max_served_m"]
