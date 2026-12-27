"""The turns of the road graph: the project's restrictions, and optional penalties at junctions.

Prohibitions live in the project's `turn_restrictions` table. Penalties, which are behaviour rather than network, come
from `road.turn_penalties` in `assignment.yml` and are added to the graph of the run only:

    turn_penalties:            # minutes, left out: no penalties
      left: 0.0
      right: 0.2               # across the oncoming traffic where one drives on the left
      uturn: 1.0
      degrees: 45              # a change of heading of more than this is a turn (default 45)
      reach_m: 30              # the heading of a link is that over its last and first metres (default 30)
      min_streets: 3           # links that meet at a node for it to be a junction (default 3)
      exclude_link_types: [centroid_connector]
"""

import logging

import numpy as np
import pandas as pd
import shapely
from aequilibrae.project.project import Project

logger = logging.getLogger("simpletour")
COLUMNS = ["from_node", "via_node", "to_node", "penalty", "modes"]
UTURN_DEGREES = 160


def turn_table(
    project: Project, links: pd.DataFrame, restrictions: pd.DataFrame | None, lonlat: pd.DataFrame, road: dict
) -> pd.DataFrame | None:
    """The turns of the road graph: the project's `restrictions`, unless `turn_restrictions` is false, and the
    penalties of `turn_penalties`; a restriction stands where both name a turn. None without any."""
    mode = road["mode"]
    kept = None
    if road.get("turn_restrictions", True) and restrictions is not None and len(restrictions):
        kept = restrictions[restrictions.modes.fillna("").str.contains(mode, regex=False)]
    penalties = road.get("turn_penalties")
    if penalties and any(penalties.get(name, 0) for name in ("left", "right", "uturn")):
        added = junction_penalties(project, links, lonlat, penalties).assign(modes=mode)
        if kept is None:
            kept = added
        else:
            own = pd.MultiIndex.from_frame(kept[["from_node", "via_node", "to_node"]])
            added = added[~pd.MultiIndex.from_frame(added[["from_node", "via_node", "to_node"]]).isin(own)]
            kept = pd.concat([kept, added], ignore_index=True)
    if kept is None or not len(kept):
        return None
    logger.info("turns: %d prohibited or penalised movements of mode %s", len(kept), mode)
    return kept.reset_index(drop=True)


def junction_penalties(project: Project, links: pd.DataFrame, lonlat: pd.DataFrame, settings: dict) -> pd.DataFrame:
    """Left, right and U-turn penalties of every movement through a junction, from the headings of its links"""
    excluded = settings.get("exclude_link_types", ["centroid_connector"])
    links = links[~links.link_type.isin(excluded)]
    geometry = project.tables.links.data.set_index("link_id").geometry.loc[links.link_id]
    arriving, leaving = headings(geometry.to_numpy(), float(settings.get("reach_m", 30)))

    # one row per directed link: its tail and head nodes, the heading it leaves with and the one it arrives with
    ab, ba = links.direction.to_numpy() >= 0, links.direction.to_numpy() <= 0
    directed = pd.concat(
        [
            pd.DataFrame(
                {"tail": links.a_node[ab], "head": links.b_node[ab], "out": leaving[0][ab], "in": arriving[0][ab]}
            ),
            pd.DataFrame(
                {"tail": links.b_node[ba], "head": links.a_node[ba], "out": leaving[1][ba], "in": arriving[1][ba]}
            ),
        ],
        ignore_index=True,
    )
    meeting = pd.concat([links.a_node, links.b_node]).value_counts()
    junctions = meeting.index[meeting >= settings.get("min_streets", 3)]
    into = directed[directed["head"].isin(junctions)][["tail", "head", "in"]]
    out_of = directed[["tail", "head", "out"]].rename(columns={"tail": "head", "head": "to_node"})
    moves = into.merge(out_of, on="head").rename(columns={"tail": "from_node", "head": "via_node"})
    moves = moves.drop_duplicates(["from_node", "via_node", "to_node"])

    change = (moves["out"] - moves["in"] + 180) % 360 - 180  # positive: to the right, as headings are clockwise
    degrees = float(settings.get("degrees", 45))
    penalty = np.select(
        [(change.abs() >= UTURN_DEGREES) | (moves.to_node == moves.from_node), change > degrees, change < -degrees],
        [settings.get("uturn", 0.0), settings.get("right", 0.0), settings.get("left", 0.0)],
        0.0,
    )
    moves = moves.assign(penalty=penalty.astype(float))
    return moves[moves.penalty > 0][["from_node", "via_node", "to_node", "penalty"]]


def headings(geometry: np.ndarray, reach_m: float) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Compass headings, degrees, with which each link arrives at its end and leaves its start, in both directions

    Returns (arriving, leaving), each a pair of arrays: from a to b, and from b to a.
    """
    degrees_per_m = 1 / 111_320
    reach = reach_m * degrees_per_m
    length = shapely.length(geometry)
    near = np.minimum(reach, length)

    def heading(start: np.ndarray, end: np.ndarray) -> np.ndarray:
        x0, y0, x1, y1 = shapely.get_x(start), shapely.get_y(start), shapely.get_x(end), shapely.get_y(end)
        east = (x1 - x0) * np.cos(np.radians((y0 + y1) / 2))
        return np.degrees(np.arctan2(east, y1 - y0))

    start, end = shapely.line_interpolate_point(geometry, 0), shapely.line_interpolate_point(geometry, length)
    after = shapely.line_interpolate_point(geometry, near)
    before = shapely.line_interpolate_point(geometry, length - near)
    arriving = [heading(before, end), heading(after, start)]
    leaving = [heading(start, after), heading(end, before)]
    return arriving, leaving
