"""The example model's files, read while the pages render so that the pages follow them.

Every page reads model files through this module: from the `demand_model/` folder of the example model's AequilibraE
project, `example()`.
"""

import re
import sqlite3
import tempfile
from functools import cache
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from aequilibrae.matrix.aequilibrae_matrix import AequilibraeMatrix
from IPython.display import Markdown
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.ticker import PercentFormatter

from simpletour._data.settings import _merge_purpose as merged  # noqa: F401, the pages import it from here
from simpletour.examples import create_example

TEMPORARY = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)  # removed when the page's kernel exits

# The Model files page of each node of `model_diagram`; the trips have none
PAGES = {
    "settings": "settings",
    "landuse": "landuse",
    "households": "households",
    "persons": "persons",
    "centroids": "centroids",
    "skims": "skims",
    "logsums": "departure-mode",
    "work_location": "work-location",
    "school_location": "school-location",
    "car_ownership": "car-ownership",
    "tour_frequency": "tour-frequency",
    "tour_destination": "tour-destination",
    "departure_mode": "departure-mode",
    "detours": "detours",
    "assignment": "assignment",
}


@cache
def example() -> Path:
    """The example model's project folder"""
    return create_example(TEMPORARY.name)


def _model_file(file: str, root: Path | None = None) -> Path:
    return (root or example() / "demand_model") / file


def settings_file() -> Path:
    return _model_file("settings.yml")


def load(file: str = "settings.yml") -> dict:
    """A YAML file of the example model's folder"""
    return yaml.safe_load(_model_file(file).read_text(encoding="utf-8")) or {}


def get(node: Any, *path: str) -> Any:
    """A nested entry, or None"""
    for key in path:
        node = (node or {}).get(key)
    return node


def _block(body: str, label: str, language: str = "yaml") -> Markdown:
    return Markdown(f'```{{.{language} filename="{label}"}}\n{body.rstrip()}\n```')


def code(file: str, root: Path | None = None, language: str = "yaml") -> Markdown:
    """A file of the folder `root`, the example model's by default, as written"""
    return _block(_model_file(file, root).read_text(encoding="utf-8"), file, language)


def subsection(file: str, *path: str) -> Markdown:
    """One nested entry of a YAML file under its keys; comments are left out"""
    node = get(load(file), *path)
    for key in reversed(path):
        node = {key: node}
    return _block(yaml.safe_dump(node, sort_keys=False, default_flow_style=None, width=110), f"{file} (excerpt)")


def excerpt(file: str, key: str, root: Path | None = None) -> Markdown:
    """A top-level section of a YAML file, as written there, comments included"""
    text = _model_file(file, root).read_text(encoding="utf-8")
    lines = re.findall(rf"^{key}:.*?(?=^[A-Za-z_]|\Z)", text, re.M | re.S)[0].rstrip().split("\n")
    while not lines[-1].strip() or lines[-1].startswith("#"):  # a comment on the next section
        lines.pop()
    return _block("\n".join(lines), f"{file} (excerpt)")


def purposes() -> list[str]:
    return list(load()["purposes"])


# Tables


def text(value) -> str:
    if value is None:
        return "–"
    if isinstance(value, list):
        return ", ".join(text(v) for v in value)
    if isinstance(value, float | np.floating):
        if np.isnan(value):
            return "–"
        return f"{value:.0f}" if value.is_integer() or abs(value) >= 10_000 else f"{value:.4g}"
    return str(value)


def table(header: list, rows: list, labels: int = 1) -> Markdown:
    """A Markdown table whose first `labels` columns are names and the others numbers"""
    lines = [
        "| " + " | ".join(map(str, header)) + " |",
        "|" + "|".join("---" if i < labels else "---:" for i in range(len(header))) + "|",
    ]
    lines += ["| " + " | ".join(text(value) for value in row) + " |" for row in rows]
    return Markdown("\n".join(lines))


def flatten(node: dict, prefix: str = ""):
    for key, value in node.items():
        if isinstance(value, dict):
            yield from flatten(value, f"{prefix}{key}.")
        else:
            yield f"{prefix}{key}", value


def side_by_side(columns: dict[str, dict], label: str = "parameter", missing=None) -> Markdown:
    """One row per parameter and one column per nested mapping; `missing` for a parameter a column lacks"""
    flat = {name: dict(flatten(node)) for name, node in columns.items()}
    keys = list(dict.fromkeys(key for values in flat.values() for key in values))
    rows = [[f"`{key}`", *(values.get(key, missing) for values in flat.values())] for key in keys]
    return table([label, *flat], rows)


def frame_table(frame: pd.DataFrame) -> Markdown:
    labels = next((i for i, d in enumerate(frame.dtypes) if pd.api.types.is_numeric_dtype(d)), len(frame.columns))
    return table(list(frame.columns), list(frame.itertuples(index=False, name=None)), labels)


def transposed(frame: pd.DataFrame, label: str) -> Markdown:
    """Rows as columns, named after their first field, for tables with many fields"""
    header = ["column", *(f"{label} {key}" for key in frame.iloc[:, 0])]
    cells = [["" if pd.isna(v) else v for v in row] for row in frame.astype(object).to_numpy()]
    return table(header, [[f"`{name}`", *values] for name, *values in zip(frame.columns, *cells, strict=True)])


def summary(frame: pd.DataFrame) -> Markdown:
    """One row per column: its type and the values it holds"""
    rows = []
    for name, column in frame.items():
        count = column.nunique()
        if not pd.api.types.is_numeric_dtype(column):
            values = ", ".join(sorted(column.dropna().unique())) if count <= 8 else f"{count} distinct"
        elif count <= 6:
            values = ", ".join(
                f"{text(v)} ({n / len(column):.1%})" if n >= len(column) / 1000 else f"{text(v)} ({n} rows)"
                for v, n in column.value_counts().sort_index().items()
            )
        elif str(name).endswith(("_id", "_code", "_node", "_zone")):
            repeated = "unique" if column.is_unique else f"{count} distinct"
            values = f"{column.min()} to {column.max()}, {repeated}"
        else:
            values = f"{text(column.min())} to {text(column.max())}, mean {text(float(column.mean()))}"
        rows.append((f"`{name}`", str(column.dtype), values))
    return table(["column", "type", "values"], rows, labels=3)


# Figures, in the style of the benchmarks page

SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17")  # categorical colours, in order
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SEQUENTIAL = LinearSegmentedColormap.from_list("blues", ["#eaf2fc", "#84b9f3", "#257de0", "#0e3d7e"])
DIVERGING = LinearSegmentedColormap.from_list("orange_blue", ["#a94a14", "#f47230", "#efefef", "#257de0", "#0e3d7e"])


def subplots(*args, **kwargs):
    """`plt.subplots` in the style of the benchmarks page"""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Segoe UI", "DejaVu Sans"],
            "font.size": 8.5,
            "text.color": INK,
            "axes.labelcolor": MUTED,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.edgecolor": AXIS,
            "axes.titlesize": 9,
            "axes.titlelocation": "left",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "lines.linewidth": 2,
            "legend.frameon": False,
            "figure.constrained_layout.use": True,
        }
    )
    return plt.subplots(*args, **kwargs)


def _ink(colour: tuple) -> str:
    """The text colour that reads on a fill"""
    return INK if np.dot(colour[:3], (0.299, 0.587, 0.114)) > 0.47 else "white"


def heatmap(ax, values: pd.DataFrame, colours: pd.DataFrame | None = None, limit=None, cmap=DIVERGING, fmt="{:.2f}"):
    """A table as coloured cells with their values, and a dash for NaN

    The colours follow `colours`, the values by default, from -`limit` to `limit`, or from 0 with `SEQUENTIAL`.
    """
    colours = values if colours is None else colours
    limit = limit or np.nanmax(np.abs(colours.to_numpy(float)))
    norm = Normalize(-limit if cmap is DIVERGING else 0, limit)
    ax.pcolormesh(np.ma.masked_invalid(colours.to_numpy(float)), cmap=cmap, norm=norm, edgecolors="white", lw=2)
    for (i, j), value in np.ndenumerate(values.to_numpy(float)):
        label, colour = ("–", MUTED) if np.isnan(value) else (fmt.format(value), _ink(cmap(norm(colours.iat[i, j]))))
        ax.text(j + 0.5, i + 0.5, label, ha="center", va="center", color=colour, fontsize=8)
    ax.set_xticks(np.arange(values.shape[1]) + 0.5, values.columns)
    ax.set_yticks(np.arange(values.shape[0]) + 0.5, values.index)
    ax.set_ylim(values.shape[0], 0)
    ax.tick_params(length=0)
    ax.grid(False)
    ax.spines[:].set_visible(False)


def stacked_bars(ax, shares: pd.DataFrame):
    """A bar per row, split into the shares of its columns"""
    rows, left = np.arange(len(shares)), np.zeros(len(shares))
    for (name, values), colour in zip(shares.items(), SERIES, strict=False):
        bars = ax.barh(rows, values, left=left, height=0.7, color=colour, label=name, edgecolor="white", lw=1.5)
        labels = [f"{value:.0%}" if value >= 0.095 else "" for value in values]
        ax.bar_label(bars, labels, label_type="center", color=_ink(bars[0].get_facecolor()), fontsize=8)
        left += values
    ax.set_yticks(rows, shares.index)
    ax.set_ylim(len(shares) - 0.5, -0.5)
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.tick_params(axis="y", length=0)
    ax.grid(False)


def decay_plot(decay: pd.DataFrame):
    """A line for each column of `distance_decay`"""
    _, ax = subplots(figsize=(8, 3))
    for (name, values), colour, style in zip(decay.items(), SERIES, ("-", "--", "-", "-"), strict=False):
        ax.plot(decay.index, values, color=colour, linestyle=style, label=name)
    ax.set(xlabel="road distance (km)", ylabel="factor on a zone's odds", xlim=(0, decay.index[-1]), ylim=(0, 1.02))
    if decay.shape[1] > 1:
        ax.legend()


# Data tables


def input_table(name: str) -> pd.DataFrame:
    """An input table of the example model's settings"""
    path = _model_file(load()["inputs"][name])
    return pd.read_csv(path) if path.suffix == ".csv" else pd.read_parquet(path)


def sample_zones(zones: pd.DataFrame) -> pd.DataFrame:
    """The first zone, those with the most jobs of two sectors and enrolments of each level, and one with parking"""
    settings = load()
    largest = [f"emp_{sector}" for sector in settings["population"]["sectors"][:2]]
    largest += [f"enrol_{level}" for level in settings["population"]["school_levels"]]
    index = [zones.index[0], *(zones[column].idxmax() for column in largest if zones[column].max() > 0)]
    index += list(zones.index[zones[settings["skims"]["parking_cost_column"]] > 0][:1])
    return zones.loc[sorted(set(index))]


def sample_households() -> tuple[pd.DataFrame, pd.DataFrame]:
    """The first household of one, two, three and four persons, and their persons"""
    households, persons = input_table("households"), input_table("persons")
    size = persons.groupby("household_id").size().reindex(households.household_id)
    first = [size.index[size.to_numpy() == n][0] for n in (1, 2, 3, 4) if (size == n).any()]
    return households[households.household_id.isin(first)], persons[persons.household_id.isin(first)]


def _database(query: str) -> pd.DataFrame:
    path = example() / "project_database.sqlite"
    connection = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        return pd.read_sql(query, connection)
    finally:
        connection.close()


def links() -> pd.DataFrame:
    """The links of the example's project, with the fields that the run module reads"""
    road = load("assignment.yml")["road"]
    wanted = ["link_id", "a_node", "b_node", "direction", "modes", "link_type", "name"]
    wanted += [road["distance_field"], road["time_field"], road["capacity_field"]]
    wanted += [v for v in road["vdf_parameters"].values() if isinstance(v, str)]
    cores = (get(road, "background", "cores") or {}).values()
    wanted += [road.get("toll_field"), *(v.get("toll_field") for v in cores if isinstance(v, dict))]
    present = set(_database("select name from pragma_table_info('links')").name)
    fields = []
    for name in filter(None, wanted):
        fields += [f for f in (name, f"{name}_ab", f"{name}_ba") if f in present and f not in fields]
    return _database(f"select {', '.join(fields)} from links order by link_id")


def sample_links(table_of_links: pd.DataFrame) -> pd.DataFrame:
    """One link of each of a few kinds, where the network has it"""
    kind, one_way, named = table_of_links.link_type, table_of_links.direction != 0, table_of_links.name.notna()
    toll = load("assignment.yml")["road"].get("toll_field")
    masks = [
        ~one_way & named & (kind == "residential"),
        ~one_way & named & (kind == "primary"),
        one_way & named & (kind == "trunk"),
        table_of_links[toll] > 0 if toll else kind == "",
        kind == "centroid_connector",
        kind == "cycleway",
    ]
    return table_of_links.loc[[table_of_links.index[mask][0] for mask in masks if mask.any()]]


def centroids() -> Markdown:
    """The project's centroids: the zones' and the others"""
    ids = _database("select node_id from nodes where is_centroid = 1 order by node_id").node_id
    zones = ids.isin(input_table("landuse").zone_id)
    rows = [
        (name, len(of), f"{of.min()} to {of.max()}")
        for name, of in [("zones", ids[zones]), ("others", ids[~zones])]
        if len(of)
    ]
    return table(["centroids", "nodes", "node ids"], rows)


def read_omx(path: Path, cores: list[str]) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    matrices = AequilibraeMatrix.from_omx(path, subset=list(cores))
    return np.asarray(matrices.index, np.int64), {core: np.array(matrices[core]) for core in cores}


def od_rows(index: np.ndarray, matrices: dict, cells: list) -> Markdown:
    rows = [(index[o], index[d], *(float(m[o, d]) for m in matrices.values())) for o, d in cells]
    return table(["origin", "destination", *matrices], rows, labels=2)


def transit_files() -> dict[str, Path]:
    """The example's transit skim file of each transit period, where it has one"""
    skims = get(load("assignment.yml"), "transit", "skims") or {}
    return {period: _model_file(file) for period, file in skims.items() if _model_file(file).is_file()}


def transit_samples(period: str) -> tuple[Markdown, Markdown]:
    """Rows of a transit period's skims to a central zone, and a summary of every period"""
    files = transit_files()
    period = period if period in files else next(iter(files))
    cores = ["ivt", "wait", "walk", "boardings"]
    zones = input_table("landuse")
    parked = zones[load()["skims"]["parking_cost_column"]] > 0
    jobs = zones.filter(like="emp_").sum(axis=1)
    centre = int(zones.zone_id[parked.idxmax() if parked.any() else jobs.idxmax()])
    periods = []
    for name, path in files.items():
        index, matrices = read_omx(path, cores)
        served = matrices["boardings"] > 0
        share = served[~np.eye(len(index), dtype=bool)].mean()
        periods.append((name, f"{share:.1%}", *(float(matrices[c][served].mean()) if share else None for c in cores)))
        if name == period:
            d = int(np.flatnonzero(index == centre)[0])
            boardings = matrices["boardings"][:, d]
            origins = [*np.flatnonzero(np.isclose(boardings, 1.0))[:3], *np.flatnonzero(boardings >= 1.5)[:2]]
            origins += [*np.flatnonzero((boardings == 0) & (index != centre))[:1], d]
            rows = od_rows(index, matrices, [(o, d) for o in origins])
    header = ["period", "pairs with transit", *(f"mean {core}" for core in cores)]
    return rows, table(header, periods)


def background_samples() -> tuple[str, Markdown, Markdown]:
    """The busiest period's name, rows of its background trips, and the totals of every period"""
    settings = load()
    background = load("assignment.yml")["road"]["background"]
    cores = list(background["cores"])
    zones = input_table("landuse").zone_id
    totals, files = [], {}
    for period in settings["periods"]:
        name = period["name"]
        index, matrices = read_omx(_model_file(background["path"].replace("{period}", name)), cores)
        outside = ~np.isin(index, zones)
        through = np.outer(outside, outside)
        totals.append((name, *(float(m[where].sum()) for m in matrices.values() for where in (..., through))))
        files[name] = index, matrices, outside, through
    busiest = max(totals, key=lambda row: sum(row[1::2]))[0]
    index, matrices, outside, through = files[busiest]
    total = sum(matrices.values())
    cells = []
    for mask in (through, np.outer(outside, ~outside), np.outer(~outside, outside)):
        largest = np.argsort(np.where(mask, total, -1.0), axis=None)[::-1][:2]
        cells += [np.unravel_index(cell, total.shape) for cell in largest if total.flat[cell] > 0 and mask.flat[cell]]
    header = ["period", *(name for core in cores for name in (f"{core} trips", f"{core} through"))]
    return busiest, od_rows(index, matrices, cells), table(header, totals)
