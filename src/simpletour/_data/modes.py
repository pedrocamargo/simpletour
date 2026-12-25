"""The modes of the departure-time and mode choice, and the nests above them, as the kernels take them."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from simpletour import _keys as keys
from simpletour import _terms as terms

# The kind of each mode of terms.MODES
_KIND_OF_MODE = ("car_driver", "car_passenger", "transit", "park_and_ride", "kiss_and_ride", "walk", "bike")


@dataclass(frozen=True)
class ModeTable:
    """One row per mode, an instance of a kind of `terms.KINDS` with its skims and nest, and one per nest, parents first

    The children of a nest, or of the root, are its modes in table order, then its nests in table order: the order of
    the kernels' sums.
    """

    column: np.ndarray  # int32[M]: the mode's position in a tour's mode, the constants and the person terms
    kind: np.ndarray  # int8[M], index in terms.KINDS
    transit: np.ndarray  # int32[M], transit skim group of a mode with transit legs, else -1
    nest: np.ndarray  # int32[M], position in the nests, -1 under the root
    code: np.ndarray  # int64[M], of the keyed draws of the mode's node and leaves
    speed_kmh: np.ndarray  # float64[M], of a walk or bike mode, else nan
    max_km: np.ndarray  # float64[M], the range of a walk or bike mode, else nan
    nest_column: np.ndarray  # int32[N]: the nest's position in the nest scales
    nest_parent: np.ndarray  # int32[N], -1 under the root
    nest_code: np.ndarray  # int64[N], of the keyed draws of the nest's node

    @classmethod
    def legacy(cls, modes_enabled: np.ndarray, los_params: np.ndarray) -> ModeTable:
        """Today's model: the enabled modes of terms.MODES in that order, with their positions there, on one transit
        skim group, with the walk and bike speeds and ranges of the settings, under the nests of terms.NESTS that hold
        any of them, under the root"""
        column = np.flatnonzero(modes_enabled).astype(np.int32)
        kind = np.array([terms.KINDS.index(_KIND_OF_MODE[m]) for m in column], np.int8)
        in_nest = np.array(terms.MODE_NEST, np.int32)[column]
        nests = np.unique(in_nest)
        los = dict(zip(terms.LOS_PARAMS, los_params.tolist(), strict=True))
        speed = {"walk": los["walk_speed_kmh"], "bike": los["bike_speed_kmh"]}
        limit = {"walk": los["max_walk_km"], "bike": los["max_bike_km"]}
        with_transit = np.isin(column, [terms.MODES.index(name) for name in terms.TRANSIT_MODES])
        return cls(
            column=column,
            kind=kind,
            transit=np.where(with_transit, 0, -1).astype(np.int32),
            nest=np.searchsorted(nests, in_nest).astype(np.int32),
            code=np.array([keys.MODES[terms.MODES[m]] for m in column], np.int64),
            speed_kmh=np.array([speed.get(_KIND_OF_MODE[m], np.nan) for m in column], np.float64),
            max_km=np.array([limit.get(_KIND_OF_MODE[m], np.nan) for m in column], np.float64),
            nest_column=nests,
            nest_parent=np.full(len(nests), -1, np.int32),
            nest_code=np.array([keys.NESTS[terms.NESTS[n]] for n in nests], np.int64),
        )
