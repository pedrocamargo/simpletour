"""The zone system and its land-use columns."""

from __future__ import annotations

import sqlite3
from collections.abc import Sequence
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype


@dataclass(frozen=True)
class Source:
    """A table of the land use: a Parquet or CSV file, or the `table` of a SQLite database"""

    path: Path
    table: str | None = None

    @property
    def name(self) -> str:
        return f"{self.path.name}:{self.table}" if self.table else self.path.name


def read_table(
    path: Path | pd.DataFrame,
    required: tuple[str, ...],
    key: str,
    names: dict[str, str] | None = None,
    table: str | None = None,
) -> pd.DataFrame:
    """Read a Parquet or CSV table, by extension, or the `table` of a SQLite database, whose `required` columns are
    numeric and complete; a DataFrame is taken as read

    `key` is the entry of the settings that names the file, and the name of a DataFrame in messages. `names` gives the
    file's name of a column by simpletour's name of it: such a column of the file takes simpletour's name, and no other
    is read under it, even where the file lacks it.
    """
    if isinstance(path, pd.DataFrame):
        frame, where = path.copy(), key
    else:
        where = Source(path, table).name
        readers = {".parquet": pd.read_parquet, ".csv": pd.read_csv}
        if table is None and path.suffix.lower() not in readers:
            raise ValueError(f"{path.name}: expected a .parquet or .csv file")
        if not path.is_file():
            raise ValueError(f"{where}: no file {path} ({key})")
        frame = readers[path.suffix.lower()](path) if table is None else _read_database(path, table, where)
    names = names or {}
    renamed = {file: own for own, file in names.items() if file in frame}
    frame = frame.drop(columns=[own for own in names if own in frame and own not in renamed])
    frame = frame.rename(columns=renamed)
    check_numeric(frame, required, where, names)
    return frame


def _read_database(path: Path, table: str, where: str) -> pd.DataFrame:
    """A table of a SQLite database, read only: plain SQLite reads the zones layer of an AequilibraE project"""
    with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as connection:
        found = "SELECT 1 FROM sqlite_master WHERE type IN ('table', 'view') AND name = ?"
        if connection.execute(found, (table,)).fetchone() is None:
            raise ValueError(f"{where}: no table {table!r} in {path}")
        return pd.read_sql_query(f'SELECT * FROM "{table.replace(chr(34), chr(34) * 2)}"', connection)


def check_numeric(table: pd.DataFrame, columns: tuple[str, ...], where: str, names: dict[str, str]) -> None:
    """Check that the `columns` of a table are numeric and complete; errors give a column the file's name, `names`"""
    for column in columns:
        if column not in table:
            raise ValueError(f"{where}: missing column {names.get(column, column)!r}")
        if not is_numeric_dtype(table[column]) or table[column].isna().any():
            raise ValueError(f"{where}: column {names.get(column, column)!r} must be numeric, without missing values")


@dataclass
class LandUse:
    """Zones and their attributes; a zone's index is its position in `zone_ids`"""

    zone_ids: np.ndarray
    columns: dict[str, np.ndarray]
    origin: dict[str, str] = field(default_factory=dict)  # the name of the source of each column, which errors give

    @classmethod
    def read(cls, sources: Sequence[Source]) -> LandUse:
        """Read `zone_id` and the numeric columns of each source, which must have the same zones and no column in
        common besides `zone_id`"""
        frames, origin = [], {}
        for source in sources:
            table = read_table(source.path, ("zone_id",), "inputs.landuse", table=source.table)
            table.index = pd.Index(table.pop("zone_id").to_numpy(np.int64), name="zone_id")
            if table.index.has_duplicates:
                raise ValueError(f"{source.name}: duplicated zone_id")
            if frames and not table.index.sort_values().equals(frames[0].index.sort_values()):
                raise ValueError(f"{source.name}: its zone_id differ from those of {sources[0].name}")
            table = table.select_dtypes(["number", "bool"])
            for name in table:
                if name in origin:
                    raise ValueError(f"{source.name}: column {name!r} is also in {origin[name]}")
                origin[str(name)] = source.name
            frames.append(table)
        table = pd.concat(frames, axis=1).sort_index()
        zone_ids = table.index.to_numpy(np.int64)
        columns = {}
        for name, values in table.items():
            columns[str(name)] = values.to_numpy(np.float64, na_value=np.nan)
            bad = zone_ids[~np.isfinite(columns[str(name)])]
            if bad.size:
                where = f"{origin[name]}: column {name!r}"
                raise ValueError(f"{where} has missing or infinite values at zone_id {bad[0]}")
        return cls(zone_ids, columns, origin)

    def column(self, name: str) -> np.ndarray:
        """Values of one column, float64 per zone"""
        return self.columns[name]

    def index(self, zone_ids: np.ndarray) -> np.ndarray:
        """Zone index (int32) of each zone id"""
        index = pd.Index(self.zone_ids).get_indexer(zone_ids)
        if (index < 0).any():
            raise ValueError(f"unknown zone ids: {np.unique(np.asarray(zone_ids)[index < 0])[:5].tolist()}")
        return index.astype(np.int32)

    def size(self, weights: dict[str, float]) -> np.ndarray:
        """Sum of coefficient * column, float64 per zone"""
        total = np.zeros(len(self.zone_ids))
        for name, weight in weights.items():
            total += weight * self.columns[name]
        return total
