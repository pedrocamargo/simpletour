"""The example model's files, read while the pages render so that the pages follow them.

Every page reads model files through this module: from the `demand_model/` folder of the example model's AequilibraE
project, `example()`, the copy of `models/mount_isa` with its population that `scripts/build.py` makes.
"""

import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from _charts import PAGES, by_column, text  # noqa: F401, the pages import PAGES from here
from aequilibrae.matrix.aequilibrae_matrix import AequilibraeMatrix
from IPython.display import Markdown

from simpletour._data.landuse import read_table
from simpletour._data.settings import _merge_purpose as merged  # noqa: F401, the pages import it from here


def example() -> Path:
    """The example model's project folder"""
    return Path(__file__).resolve().parents[1] / "examples" / "mount_isa"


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


def head(file: str, rows: int) -> Markdown:
    """The first `rows` lines of a table of the example model's folder"""
    lines = _model_file(file).read_text(encoding="utf-8").splitlines()[:rows]
    return _block("\n".join(lines), f"{file} (first lines)", "text")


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


def table(header: list, rows: list, labels: int = 1) -> Markdown:
    """A Markdown table whose first `labels` columns are names and the others numbers"""
    lines = [
        "| " + " | ".join(map(str, header)) + " |",
        "|" + "|".join("---" if i < labels else "---:" for i in range(len(header))) + "|",
    ]
    lines += ["| " + " | ".join(text(value) for value in row) + " |" for row in rows]
    return Markdown("\n".join(lines))


def side_by_side(columns: dict[str, dict], label: str = "parameter", missing=None) -> Markdown:
    """One row per parameter and one column per nested mapping; `missing` for a parameter a column lacks"""
    rows = [[f"`{key}`", *values] for key, *values in by_column(columns, missing)]
    return table([label, *columns], rows)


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
    source = load()["inputs"][name]
    if not isinstance(source, list):
        return pd.read_parquet(_model_file(source))
    # the land use: a table of the project database, with AequilibraE's own columns, and a file joined to it
    layer, extra = source
    zones = read_table(_model_file(layer["database"]), ("zone_id",), "inputs.landuse", table=layer["table"])
    zones = zones.drop(columns="ogc_fid").merge(read_table(_model_file(extra), ("zone_id",), "inputs.landuse"))
    return zones.select_dtypes("number")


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


def read_omx(path: Path, cores: list[str]) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    matrices = AequilibraeMatrix.from_omx(path, subset=list(cores))
    return np.asarray(matrices.index, np.int64), {core: np.array(matrices[core]) for core in cores}


def od_rows(index: np.ndarray, matrices: dict, cells: list) -> Markdown:
    rows = [(index[o], index[d], *(float(m[o, d]) for m in matrices.values())) for o, d in cells]
    return table(["origin", "destination", *matrices], rows, labels=2)
