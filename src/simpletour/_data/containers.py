"""Columnar tours and trips: one numpy array per field."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import ClassVar, Self

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

# Field metadata carrying each column's dtype
_INT64, _INT32, _INT8 = ({"dtype": dtype} for dtype in (np.int64, np.int32, np.int8))


@dataclass
class _Columns:
    _FILL: ClassVar[int] = 0

    @classmethod
    def empty(cls, n: int) -> Self:
        """A table of n rows: tours with every field -1 (not set), trips with zeros."""
        return cls(**{f.name: np.full(n, cls._FILL, f.metadata["dtype"]) for f in fields(cls)})

    def __len__(self) -> int:
        return len(getattr(self, fields(self)[0].name))

    def take(self, index: np.ndarray | slice) -> Self:
        """The rows selected by integer indices or a boolean mask, in that order; views for a slice."""
        return type(self)(**{f.name: getattr(self, f.name)[index] for f in fields(self)})

    def to_parquet(self, path: Path, metadata: dict[bytes, bytes] | None = None, **columns: np.ndarray) -> None:
        """Write the fields, then any further `columns`, as the columns of a Parquet file, with the schema `metadata`.
        A field of `columns` replaces its values."""
        table = pa.table({f.name: getattr(self, f.name) for f in fields(self)} | columns, metadata=metadata)
        pq.write_table(table, path)


@dataclass
class Tours(_Columns):
    """Home-based tours; -1 = not set. Zones, stations, purposes, modes, periods and hours are indices."""

    _FILL: ClassVar[int] = -1

    tour_id: np.ndarray = field(metadata=_INT64)  # person_id * 100 + purpose code * 10 + instance
    person_index: np.ndarray = field(metadata=_INT32)
    household_index: np.ndarray = field(metadata=_INT32)
    purpose: np.ndarray = field(metadata=_INT8)
    instance: np.ndarray = field(metadata=_INT8)  # from 1
    origin: np.ndarray = field(metadata=_INT32)  # home zone
    destination: np.ndarray = field(metadata=_INT32)
    mode: np.ndarray = field(metadata=_INT8)
    out_period: np.ndarray = field(metadata=_INT8)
    ret_period: np.ndarray = field(metadata=_INT8)
    out_hour: np.ndarray = field(metadata=_INT8)
    ret_hour: np.ndarray = field(metadata=_INT8)
    out_station: np.ndarray = field(metadata=_INT32)  # of station access: the lot, or where the traveller is dropped
    ret_station: np.ndarray = field(metadata=_INT32)  # the lot again, or where the traveller is met
    stop_out_purpose: np.ndarray = field(metadata=_INT8)  # -1 no stop
    stop_out_zone: np.ndarray = field(metadata=_INT32)
    stop_ret_purpose: np.ndarray = field(metadata=_INT8)
    stop_ret_zone: np.ndarray = field(metadata=_INT32)

    @classmethod
    def from_parquet(cls, path: Path) -> Self:
        """Read the tours written by `to_parquet`."""
        table = pq.read_table(path)
        return cls(**{f.name: table[f.name].to_numpy().astype(f.metadata["dtype"]) for f in fields(cls)})


@dataclass
class Trips(_Columns):
    """Trips of the tours; origins and destinations are centroid indices (positions in the model's centroid ids)."""

    trip_id: np.ndarray = field(metadata=_INT64)  # tour_id * 10 + sequence within the tour
    tour_index: np.ndarray = field(metadata=_INT32)
    leg: np.ndarray = field(metadata=_INT8)  # 0 outbound, 1 return
    origin: np.ndarray = field(metadata=_INT32)
    destination: np.ndarray = field(metadata=_INT32)
    period: np.ndarray = field(metadata=_INT8)
    hour: np.ndarray = field(metadata=_INT8)
    mode: np.ndarray = field(metadata=_INT8)  # tour mode
    purpose: np.ndarray = field(metadata=_INT8)  # tour purpose
    dest_purpose: np.ndarray = field(metadata=_INT8)  # purpose at the trip's destination, -1 home
    assign_class: np.ndarray = field(metadata=_INT8)  # position in the mode table's classes from 1, 0 not assigned
