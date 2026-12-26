"""The zone system and its land-use columns."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype


def read_table(path: Path, required: tuple[str, ...], key: str, names: dict[str, str] | None = None) -> pd.DataFrame:
    """Read a Parquet or CSV table, by extension, whose `required` columns are numeric and complete

    `key` is the entry of the settings that names the file. `names` gives the file's name of a column by simpletour's
    name of it: such a column of the file takes simpletour's name, and no other is read under it, even where the file
    lacks it.
    """
    readers = {".parquet": pd.read_parquet, ".csv": pd.read_csv}
    if path.suffix.lower() not in readers:
        raise ValueError(f"{path.name}: expected a .parquet or .csv file")
    if not path.is_file():
        raise ValueError(f"{path.name}: no file {path} ({key})")
    table = readers[path.suffix.lower()](path)
    names = names or {}
    renamed = {file: own for own, file in names.items() if file in table}
    table = table.drop(columns=[own for own in names if own in table and own not in renamed])
    table = table.rename(columns=renamed)
    check_numeric(table, required, path.name, names)
    return table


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

    @classmethod
    def read(cls, path: Path) -> LandUse:
        """Read `zone_id` and the numeric columns of a Parquet or CSV table"""
        table = read_table(path, ("zone_id",), "inputs.landuse").sort_values("zone_id")
        zone_ids = table.pop("zone_id").to_numpy(np.int64)
        if len(np.unique(zone_ids)) != len(zone_ids):
            raise ValueError(f"{path.name}: duplicated zone_id")
        columns = {}
        for name, values in table.select_dtypes(["number", "bool"]).items():
            columns[str(name)] = values.to_numpy(np.float64, na_value=np.nan)
            bad = zone_ids[~np.isfinite(columns[str(name)])]
            if bad.size:
                raise ValueError(f"{path.name}: column {name!r} has missing or infinite values at zone_id {bad[0]}")
        return cls(zone_ids, columns)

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
