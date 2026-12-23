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

import numpy as np
import pandas as pd
import yaml
from aequilibrae.matrix.aequilibrae_matrix import AequilibraeMatrix
from IPython.display import Markdown

from simpletour._data.settings import _merge_purpose as merged  # noqa: F401, the pages import it from here
from simpletour.examples import create_example

TEMPORARY = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)  # removed when the page's kernel exits


@cache
def example() -> Path:
    """The example model's project folder"""
    return create_example(TEMPORARY.name)


def _model_file(file: str, root: Path | None = None) -> Path:
    return (root or example() / "demand_model") / file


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
