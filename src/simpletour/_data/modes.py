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

    mode: np.ndarray  # int32[M], index in terms.MODES: the mode's column in the coefficients, person terms and outputs
    kind: np.ndarray  # int8[M], index in terms.KINDS
    transit: np.ndarray  # int32[M], transit skim group of a mode with transit legs, else -1
    parent: np.ndarray  # int32[M], nest, -1 for the root
    code: np.ndarray  # int64[M], of the keyed draws of the mode's node and leaves
    speed_kmh: np.ndarray  # float64[M], of a walk or bike mode, else nan
    max_km: np.ndarray  # float64[M], the range of a walk or bike mode, else nan
    nest: np.ndarray  # int32[N], index in terms.NESTS: the nest's column in the coefficients
    nest_parent: np.ndarray  # int32[N], nest, -1 for the root
    nest_code: np.ndarray  # int64[N], of the keyed draws of the nest's node

    @classmethod
    def legacy(cls, modes_enabled: np.ndarray, los_params: np.ndarray) -> ModeTable:
        """Today's model: the enabled modes of terms.MODES in that order, on one transit skim group, the walk and bike
        speeds and ranges of the settings, under the nests of terms.NESTS that hold any of them, under the root"""
        mode = np.flatnonzero(modes_enabled).astype(np.int32)
        kind = np.array([terms.KINDS.index(_KIND_OF_MODE[m]) for m in mode], np.int8)
        in_nest = np.array(terms.MODE_NEST, np.int32)[mode]
        nest = np.unique(in_nest)
        los = dict(zip(terms.LOS_PARAMS, los_params.tolist(), strict=True))
        speed = {"walk": los["walk_speed_kmh"], "bike": los["bike_speed_kmh"]}
        limit = {"walk": los["max_walk_km"], "bike": los["max_bike_km"]}
        with_transit = np.isin(mode, [terms.MODES.index(name) for name in terms.TRANSIT_MODES])
        return cls(
            mode=mode,
            kind=kind,
            transit=np.where(with_transit, 0, -1).astype(np.int32),
            parent=np.searchsorted(nest, in_nest).astype(np.int32),
            code=np.array([keys.MODES[terms.MODES[m]] for m in mode], np.int64),
            speed_kmh=np.array([speed.get(_KIND_OF_MODE[m], np.nan) for m in mode], np.float64),
            max_km=np.array([limit.get(_KIND_OF_MODE[m], np.nan) for m in mode], np.float64),
            nest=nest,
            nest_parent=np.full(len(nest), -1, np.int32),
            nest_code=np.array([keys.NESTS[terms.NESTS[n]] for n in nest], np.int64),
        )
