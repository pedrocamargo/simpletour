"""Maps of the gallery: the zones as dots on the roads of the example's AequilibraE project."""

from pathlib import Path

import numpy as np
from aequilibrae.project.project import Project


def base_map(ax, root: Path, zone_ids: np.ndarray, title: str) -> np.ndarray:
    """Draw the roads around the zones on `ax` and return the longitude and latitude of each zone centroid, (Z, 2)"""
    with Project.open(root) as project:
        nodes = project.tables.nodes.data.set_index("node_id").loc[zone_ids]
        links = project.tables.links.data
    xy = np.column_stack([nodes.geometry.x, nodes.geometry.y])
    links[links.modes.str.contains("c") & (links.link_type != "centroid_connector")].plot(
        ax=ax, color="lightgrey", linewidth=0.4, zorder=0
    )
    low, high = np.quantile(xy, [0.05, 0.95], axis=0)  # where most zones are
    margin = 0.15 * (high - low).max()
    ax.set(title=title, xlim=(low[0] - margin, high[0] + margin), ylim=(low[1] - margin, high[1] + margin))
    ax.set_aspect(1 / np.cos(np.radians(xy[:, 1].mean())))
    ax.set_axis_off()
    ax.annotate(
        "Roads © OpenStreetMap contributors, TomTom, Overture Maps",
        (1, 0),
        xycoords="axes fraction",
        ha="right",
        va="top",
        fontsize=6,
        color="grey",
    )
    return xy


def zone_map(ax, root: Path, zone_ids: np.ndarray, values: np.ndarray, title: str, **style) -> None:
    """A dot per zone, coloured by `values`, with its colour bar"""
    xy = base_map(ax, root, zone_ids, title)
    points = ax.scatter(*xy.T, c=values, s=22, **style)
    ax.figure.colorbar(points, ax=ax, shrink=0.6)
