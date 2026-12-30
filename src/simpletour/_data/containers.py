"""Columnar tours and trips: one numpy array per field."""

from __future__ import annotations

from dataclasses import MISSING, dataclass, field, fields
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
        columns = (f for f in fields(cls) if f.default is MISSING)  # not those made only where needed
        return cls(**{f.name: np.full(n, cls._FILL, f.metadata["dtype"]) for f in columns})

    def __len__(self) -> int:
        return len(getattr(self, fields(self)[0].name))

    def take(self, index: np.ndarray | slice) -> Self:
        """The rows selected by integer indices or a boolean mask, in that order; views for a slice."""
        return type(self)(**{name: column[index] for name, column in self._present()})

    def to_parquet(self, path: Path, metadata: dict[bytes, bytes] | None = None, **columns: np.ndarray) -> None:
        """Write the fields, then any further `columns`, as the columns of a Parquet file, with the schema `metadata`.
        A field of `columns` replaces its values."""
        table = pa.table(dict(self._present()) | columns, metadata=metadata)
        pq.write_table(table, path)

    def _present(self) -> list[tuple[str, np.ndarray]]:
        return [(f.name, column) for f in fields(self) if (column := getattr(self, f.name)) is not None]


# The stops of each leg, out and back, as the fields of Tours name them
STOP_NAMES = (("out", "out2", "out3"), ("ret", "ret2", "ret3"))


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
    # The further stops of a leg, in travel order: None unless stops were chosen with a `max_per_leg` above 1
    stop_out2_purpose: np.ndarray | None = field(default=None, metadata=_INT8)
    stop_out2_zone: np.ndarray | None = field(default=None, metadata=_INT32)
    stop_out3_purpose: np.ndarray | None = field(default=None, metadata=_INT8)
    stop_out3_zone: np.ndarray | None = field(default=None, metadata=_INT32)
    stop_ret2_purpose: np.ndarray | None = field(default=None, metadata=_INT8)
    stop_ret2_zone: np.ndarray | None = field(default=None, metadata=_INT32)
    stop_ret3_purpose: np.ndarray | None = field(default=None, metadata=_INT8)
    stop_ret3_zone: np.ndarray | None = field(default=None, metadata=_INT32)

    def stops(self, leg: int) -> list[tuple[np.ndarray, np.ndarray]]:
        """The (purpose, zone) of each stop of a leg, 0 outbound and 1 return, in travel order"""
        stops = [(getattr(self, f"stop_{n}_purpose"), getattr(self, f"stop_{n}_zone")) for n in STOP_NAMES[leg]]
        return [(purpose, zone) for purpose, zone in stops if zone is not None]

    def allow_stops(self, most: int) -> None:
        """Have the arrays of the further stops of each leg up to `most` stops, and none beyond"""
        for names in STOP_NAMES:
            for k, n in enumerate(names[1:], 1):
                for name, dtype in ((f"stop_{n}_purpose", np.int8), (f"stop_{n}_zone", np.int32)):
                    setattr(self, name, np.full(len(self), -1, dtype) if k < most else None)

    def stop_count(self, leg: int) -> np.ndarray:
        """int8 stops of every tour on a leg"""
        count = np.zeros(len(self), np.int8)
        for _, zone in self.stops(leg):
            count += zone >= 0
        return count


@dataclass
class OutOfHomeTours(_Columns):
    """Tours from the primary destination of a home-based tour and back to it, in the order of those anchor tours.
    Zones, purposes, modes, periods and hours are indices."""

    _FILL: ClassVar[int] = -1

    tour_id: np.ndarray = field(metadata=_INT64)  # person_id * 100 + 1..9, a purpose code of 0
    anchor_index: np.ndarray = field(metadata=_INT32)  # the row of the anchor tour in Tours
    purpose: np.ndarray = field(metadata=_INT8)
    destination: np.ndarray = field(metadata=_INT32)
    mode: np.ndarray = field(metadata=_INT8)
    out_period: np.ndarray = field(metadata=_INT8)
    ret_period: np.ndarray = field(metadata=_INT8)
    out_hour: np.ndarray = field(metadata=_INT8)
    ret_hour: np.ndarray = field(metadata=_INT8)


@dataclass
class Trips(_Columns):
    """Trips of the tours; origins and destinations are centroid indices (positions in the model's centroid ids)."""

    trip_id: np.ndarray = field(metadata=_INT64)  # tour_id * 10 + sequence within the tour
    tour_index: np.ndarray = field(metadata=_INT32)  # of an out-of-home tour's trips, its anchor tour
    leg: np.ndarray = field(metadata=_INT8)  # 0 outbound, 1 return
    origin: np.ndarray = field(metadata=_INT32)
    destination: np.ndarray = field(metadata=_INT32)
    period: np.ndarray = field(metadata=_INT8)
    hour: np.ndarray = field(metadata=_INT8)
    mode: np.ndarray = field(metadata=_INT8)  # tour mode
    purpose: np.ndarray = field(metadata=_INT8)  # tour purpose
    dest_purpose: np.ndarray = field(metadata=_INT8)  # purpose at the trip's destination, -1 home
    assignment_class: np.ndarray = field(metadata=_INT8)  # position in the mode table's classes from 1, 0 not assigned
