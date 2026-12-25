"""The modes of the departure-time and mode choice and their nests, as the kernels, trips and views take them."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from simpletour import _keys as keys
from simpletour import _terms as terms

# The kind of each mode of terms.MODES
_KIND_OF_MODE = ("car_driver", "car_passenger", "transit", "park_and_ride", "kiss_and_ride", "walk", "bike")
# The keys of a mode of each kind besides kind, nest, code and assignment: the skims of a transit leg, the speed and
# range of a walk or bike leg, the stations of station access and the class of the trips to them, and the columns of a
# parked mode's lots
_STATION_ACCESS = ("skims", "candidates", "stations", "access_assignment")
_KEYS = {
    "car_driver": (),
    "car_passenger": (),
    "transit": ("skims",),
    "park_and_ride": (*_STATION_ACCESS, "capacity", "daily_cost"),
    "kiss_and_ride": _STATION_ACCESS,
    "walk": ("speed_kmh", "max_km"),
    "bike": ("speed_kmh", "max_km"),
    "bike_and_ride": (*_STATION_ACCESS, "speed_kmh", "max_km", "capacity", "daily_cost"),
}


@dataclass(frozen=True)
class ModeTable:
    """One row per mode, an instance of a kind of `terms.KINDS` with its skims and nest, and one per nest, parents first

    The children of a nest, or of the root, are its modes in table order, then its nests in table order: the order of
    the kernels' sums. A trip's assignment class is a position in `classes` from 1, 0 where it is not assigned.
    """

    names: tuple[str, ...]  # of the modes
    column: np.ndarray  # int32[M]: the mode's position in a tour's mode, the constants and the person terms
    kind: np.ndarray  # int8[M], index in terms.KINDS
    transit: np.ndarray  # int32[M], transit skim group of a mode with transit legs, else -1
    nest: np.ndarray  # int32[M], position in the nests, -1 under the root
    code: np.ndarray  # int64[M], of the keyed draws of the mode's node and leaves
    speed_kmh: np.ndarray  # float64[M], of a walk or bike mode or leg, else nan
    max_km: np.ndarray  # float64[M], the range of a walk or bike mode or leg, else nan
    candidates: np.ndarray  # int32[M], the stations that a station-access mode considers from each zone, else 0
    assignment: np.ndarray  # int8[M], the class of the mode's trips; with station access, of its transit trips
    access_assignment: np.ndarray  # int8[M], the class of a station-access mode's trips between home and station
    stations: tuple[str, ...]  # by mode: the centroids column that marks its stations, "" without station access
    capacity: tuple[str, ...]  # by mode: the centroids column of its lots' capacities, "" for no limit
    daily_cost: tuple[str, ...]  # by mode: the centroids column of its lots' daily costs, "" for none
    nests: tuple[str, ...]  # of the nests
    nest_column: np.ndarray  # int32[N]: the nest's position in the nest scales
    nest_parent: np.ndarray  # int32[N], -1 under the root
    nest_code: np.ndarray  # int64[N], of the keyed draws of the nest's node
    transit_groups: tuple[str, ...]  # the transit skim groups, which `transit` indexes
    classes: tuple[str, ...]  # the assignment classes

    @property
    def parked(self) -> np.ndarray:
        """bool[M], the modes of `terms.PARKED_KINDS`, whose lots have a capacity and a daily cost"""
        return np.isin(self.kind, [terms.KINDS.index(kind) for kind in terms.PARKED_KINDS])

    @classmethod
    def legacy(
        cls, modes_enabled: np.ndarray, los_params: np.ndarray, pnr_candidates: int, knr_candidates: int
    ) -> ModeTable:
        """Today's model: the enabled modes of terms.MODES in that order, with their positions there, on one transit
        skim group, with the walk and bike speeds and ranges of the settings and the candidates of transit_access,
        under the nests of terms.NESTS that hold any of them, under the root; trips in the classes car and transit"""
        column = np.flatnonzero(modes_enabled).astype(np.int32)
        names = tuple(terms.MODES[m] for m in column)
        kinds = [_KIND_OF_MODE[m] for m in column]
        in_nest = np.array(terms.MODE_NEST, np.int32)[column]
        nests = np.unique(in_nest)
        los = dict(zip(terms.LOS_PARAMS, los_params.tolist(), strict=True))
        speed = {"walk": los["walk_speed_kmh"], "bike": los["bike_speed_kmh"]}
        limit = {"walk": los["max_walk_km"], "bike": los["max_bike_km"]}
        candidates = {"park_and_ride": pnr_candidates, "kiss_and_ride": knr_candidates}
        car, transit = terms.CAR_CLASS, terms.TRANSIT_CLASS
        assignment = [car if kind == "car_driver" else transit if "skims" in _KEYS[kind] else 0 for kind in kinds]
        return cls(
            names=names,
            column=column,
            kind=np.array([terms.KINDS.index(kind) for kind in kinds], np.int8),
            transit=np.array([0 if "skims" in _KEYS[kind] else -1 for kind in kinds], np.int32),
            nest=np.searchsorted(nests, in_nest).astype(np.int32),
            code=np.array([keys.MODES[name] for name in names], np.int64),
            speed_kmh=np.array([speed.get(kind, np.nan) for kind in kinds], np.float64),
            max_km=np.array([limit.get(kind, np.nan) for kind in kinds], np.float64),
            candidates=np.array([candidates.get(kind, 0) for kind in kinds], np.int32),
            assignment=np.array(assignment, np.int8),
            access_assignment=np.array([car if kind in candidates else 0 for kind in kinds], np.int8),
            stations=tuple(name if kind in candidates else "" for name, kind in zip(names, kinds, strict=True)),
            capacity=tuple("capacity" if kind == "park_and_ride" else "" for kind in kinds),
            daily_cost=tuple("daily_cost" if kind == "park_and_ride" else "" for kind in kinds),
            nests=tuple(terms.NESTS[n] for n in nests),
            nest_column=nests,
            nest_parent=np.full(len(nests), -1, np.int32),
            nest_code=np.array([keys.NESTS[terms.NESTS[n]] for n in nests], np.int64),
            transit_groups=("transit",),
            classes=("car", "transit"),
        )


def load_modes(modes: Any, nests: Any, file: str, transit_groups: tuple[str, ...], los_params: np.ndarray) -> ModeTable:
    """The table of the `modes` and `nests` mappings of a settings file, validated

    Parameters
    ----------
    modes, nests
        The two mappings as the file gives them. Without `nests`, every mode hangs from the root.
    file : str
        The file's name, which errors give.
    transit_groups : tuple of str
        The transit skim groups: those of `skims.transit`, or the one group of a model without it.
    los_params : numpy.ndarray
        float64[len(terms.LOS_PARAMS)], whose walk and bike speeds and ranges are the defaults of a mode's.

    Returns
    -------
    ModeTable
        The modes in the order of `modes` and the nests in the order of `nests`, which give `column` and `nest_column`;
        the classes in the order in which the modes first name them, each mode's `assignment` before its
        `access_assignment`. A mode named after its kind has the kind's code of `keys.KINDS` unless it gives another,
        and the nests `car`, `transit` and `active` have theirs of `keys.NESTS`.
    """
    from simpletour._data.settings import check_mapping, check_number  # settings.py imports this module

    def name_of(value: Any, at: str) -> str:
        if not isinstance(value, str) or not value:
            raise ValueError(f"{at}: expected a name, got {value!r}")
        return value

    def code(value: Any, at: str, low: int, taken: dict[str, int]) -> int:
        """`value` as a code from `low` to 99 that none of `taken` has"""
        value = check_number(value, f"{at}.code", int)
        if not low <= value <= 99:
            raise ValueError(f"{at}.code: must be between {low} and 99")
        other = next((key for key, used in taken.items() if used == value), None)
        if other is not None:
            raise ValueError(f"{at}.code: {value} is the code of {other}")
        return value

    def positive(entry: dict, key: str, at: str, default: float) -> float:
        if key not in entry:
            return default
        value = check_number(entry[key], f"{at}.{key}")
        if value <= 0:
            raise ValueError(f"{at}.{key}: must be positive")
        return value

    where = f"{file}: nests"
    nest_names: list[str] = []
    nest_parent: list[int] = []
    nest_code: dict[str, int] = {}
    for name, entry in check_mapping(nests, where).items():
        at = f"{where}.{name}"
        if name_of(name, where) == "root":
            raise ValueError(f"{where}: the name root is taken by the root")
        entry = check_mapping(entry, at, ("parent", "code"))
        parent = entry.get("parent", "root")
        if parent != "root" and parent not in nest_names:
            raise ValueError(f"{at}.parent: expected root or a nest declared before it, got {parent!r}")
        known = keys.NESTS.get(name)
        if known is None and "code" not in entry:
            raise ValueError(f"{at}: needs a code, not being one of {', '.join(keys.NESTS)}")
        nest_parent.append(nest_names.index(parent) if parent != "root" else -1)
        nest_code[name] = code(entry.get("code", known), at, 0, nest_code)
        if known is not None and nest_code[name] != known:
            raise ValueError(f"{at}.code: the code of {name} is {known}")
        nest_names.append(name)

    where = f"{file}: modes"
    entries = check_mapping(modes, where)
    if not entries:
        raise ValueError(f"{where}: expected one mode at least")
    los = dict(zip(terms.LOS_PARAMS, los_params.tolist(), strict=True))
    classes: dict[str, int] = {}  # their ids, from 1 in order of first use
    rows: list[dict[str, Any]] = []
    codes: dict[str, int] = {}
    for name, entry in entries.items():
        at = f"{where}.{name}"
        name_of(name, where)
        kind = check_mapping(entry, at, required=("kind",))["kind"]
        if kind not in terms.KINDS:
            raise ValueError(f"{at}.kind: expected one of {', '.join(terms.KINDS)}, got {kind!r}")
        own = _KEYS[kind]
        required = ("nest", "candidates") if "candidates" in own else ("nest",)
        entry = check_mapping(entry, at, ("kind", "nest", "code", "assignment", *own), required)
        if entry["nest"] != "root" and entry["nest"] not in nest_names:
            raise ValueError(f"{at}.nest: expected root or one of the nests, got {entry['nest']!r}")
        if name != kind and "code" not in entry:
            raise ValueError(f"{at}: needs a code, not being named after its kind")
        codes[name] = code(entry.get("code", keys.KINDS[kind]), at, 1, codes)
        row = {
            "kind": terms.KINDS.index(kind),
            "nest": nest_names.index(entry["nest"]) if entry["nest"] != "root" else -1,
            "transit": -1,
            "speed_kmh": np.nan,
            "max_km": np.nan,
            "candidates": 0,
            "stations": "",
            "capacity": "",
            "daily_cost": "",
        }
        if "skims" in own:
            if len(transit_groups) > 1 and "skims" not in entry:
                raise ValueError(f"{at}: missing key 'skims', the model having several transit groups")
            group = entry.get("skims", transit_groups[0])
            if group not in transit_groups:
                raise ValueError(f"{at}.skims: expected one of {', '.join(transit_groups)}, got {group!r}")
            row["transit"] = transit_groups.index(group)
        if "speed_kmh" in own:
            leg = "walk" if kind == "walk" else "bike"
            row["speed_kmh"] = positive(entry, "speed_kmh", at, los[f"{leg}_speed_kmh"])
            row["max_km"] = positive(entry, "max_km", at, los[f"max_{leg}_km"])
        if "candidates" in own:
            row["candidates"] = check_number(entry["candidates"], f"{at}.candidates", int)
            if row["candidates"] < 1:
                raise ValueError(f"{at}.candidates: must be at least 1")
            row["stations"] = name_of(entry.get("stations", name), f"{at}.stations")
        if "capacity" in own:
            lots = ("capacity", "daily_cost") if kind == "park_and_ride" else ("", "")
            for key, default in zip(("capacity", "daily_cost"), lots, strict=True):
                row[key] = name_of(entry[key], f"{at}.{key}") if key in entry else default
        for key in ("assignment", "access_assignment"):
            row[key] = classes.setdefault(name_of(entry[key], f"{at}.{key}"), len(classes) + 1) if key in entry else 0
        rows.append(row)

    held = [False] * len(nest_names)  # the nests above a mode
    for row in rows:
        n = row["nest"]
        while n >= 0 and not held[n]:
            held[n], n = True, nest_parent[n]
    if not all(held):
        raise ValueError(f"{file}: nests.{nest_names[held.index(False)]}: holds no mode")

    def column(key: str, dtype: type) -> np.ndarray:
        return np.array([row[key] for row in rows], dtype)

    return ModeTable(
        names=tuple(entries),
        column=np.arange(len(rows), dtype=np.int32),
        kind=column("kind", np.int8),
        transit=column("transit", np.int32),
        nest=column("nest", np.int32),
        code=np.array(list(codes.values()), np.int64),
        speed_kmh=column("speed_kmh", np.float64),
        max_km=column("max_km", np.float64),
        candidates=column("candidates", np.int32),
        assignment=column("assignment", np.int8),
        access_assignment=column("access_assignment", np.int8),
        stations=tuple(row["stations"] for row in rows),
        capacity=tuple(row["capacity"] for row in rows),
        daily_cost=tuple(row["daily_cost"] for row in rows),
        nests=tuple(nest_names),
        nest_column=np.arange(len(nest_names), dtype=np.int32),
        nest_parent=np.array(nest_parent, np.int32),
        nest_code=np.array(list(nest_code.values()), np.int64),
        transit_groups=tuple(transit_groups),
        classes=tuple(classes),
    )
