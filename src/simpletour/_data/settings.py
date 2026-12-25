"""Loading and validation of the settings and coefficient files.

The Model files section of the documentation (https://pedrocamargo.github.io/simpletour/) defines the schema.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Collection, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from simpletour import _keys as keys
from simpletour import _terms as terms
from simpletour._data.centroids import Stations
from simpletour._data.landuse import LandUse, read_table
from simpletour._data.modes import ModeTable, load_modes
from simpletour._data.population import LAYOUT_COLUMNS, check_columns

# The usual location of the tours of a known purpose: the zone that work or school location chooses
USUAL_LOCATIONS = {"work": "work", "education": "school"}
# The person types without population.person_types, terms.PERSON_TYPES: the first rule that applies
PERSON_TYPE_RULES = (
    {"type": "preschool", "max_age": 5},
    {"type": "school_child", "max_age": 15},
    {"type": "driving_age_student", "max_age": 17},
    {"type": "full_time_worker", "worker": 1},
    {"type": "university_student", "student": "tertiary"},  # where a school level is named tertiary
    {"type": "part_time_worker", "worker": 2},
    {"type": "retired", "min_age": 65},
    {"type": "non_worker"},
)
DEPARTURE_TERMS = ("out_hour", "ret_hour", "duration")
LOT_PRICING = {"max_iterations": 20, "tolerance": 0.01}  # defaults of shadow_pricing in departure_mode.yml
CAR_TERMS = (
    "constant",
    "adults",
    "workers",
    "children",
    "log_income",
    "work_accessibility",
    "shopping_accessibility",
)


@dataclass(frozen=True)
class Period:
    """A demand period: contiguous hours of the model day"""

    name: str
    start: int
    capacity_factor: float
    transit_period: int


@dataclass(frozen=True)
class PersonTypeRule:
    """A rule of the person types: the persons of whom every condition given holds are of its type"""

    person_type: int  # position in Settings.person_types
    min_age: int | None = None
    max_age: int | None = None
    worker: int | None = None  # 0, 1 or 2
    student: int | None = None  # 0 not a student, k the k-th school level


@dataclass(frozen=True)
class FareTable:
    """The fares between fare zones that the settings give"""

    where: str = field(compare=False)  # the table's file, or its key in the settings: named by errors
    fares: dict[tuple[int, int], float]  # by (from, to) fare zone


@dataclass(frozen=True)
class ZoneFares:
    """The fares between the model's fare zones, whose indices follow their codes, and the fare zones of its places"""

    fare: np.ndarray  # float64[F, G, N, N], by fare class, transit group, from and to fare zone; 0 without a table
    zone: np.ndarray  # int32[Z], of every zone
    station: np.ndarray  # int32[S], of every station


@dataclass(frozen=True)
class Settings:
    """The settings file and the arrays derived from it"""

    folder: Path
    file: str  # the settings file's name, which errors give
    seed: int
    threads: int
    logsum_memory: float  # GiB of destination logsums held at once; one purpose is always held
    landuse_path: Path
    households_path: Path
    persons_path: Path
    centroids_path: Path | None
    coefficients_folder: Path
    long_term_paths: tuple[Path, Path] | None  # households and persons of the fixed decisions
    day_start: int
    periods: tuple[Period, ...]
    transit_periods: tuple[str, ...]
    purposes: tuple[str, ...]
    max_tours: np.ndarray
    purpose_codes: np.ndarray
    usual_location: tuple[str | None, ...]  # of each purpose: "work" or "school" where its tours go, or None
    accessibility_purpose: int  # the position of shopping, whose accessibility car ownership reads; -1 without
    modes_enabled: np.ndarray  # uint8, of each of terms.MODES, which the list of names enables (until M9)
    declared_modes: ModeTable | None  # the table of the modes and nests mappings; None with the list of names
    driving_age: int
    sectors: tuple[str, ...]
    school_levels: tuple[str, ...]
    person_types: tuple[str, ...]  # their order is that of every array by person type
    person_type_rules: tuple[PersonTypeRule, ...]  # the first that applies; none with a column
    person_type_column: str | None  # the persons column of the types (names, or numbers from 1), in place of rules
    income_bands: tuple[float, ...]  # the upper limits of household income of the first bands; none: one band
    population_columns: dict[str, str]  # the population files' name of a column of the layout, where it isn't its own
    reference_period: int
    intrazonal_ratio: float
    los_params: np.ndarray
    fares: np.ndarray  # float64 (fare classes, transit groups, len(terms.FARE_PARAMS))
    fare_class: np.ndarray  # int8, the fare class of each person type
    fare_tables: tuple[tuple[FareTable | None, ...], ...]  # by fare class and transit group; None: no fare zones
    parking_cost_column: str
    pnr_candidates: int  # of transit_access, with the list of names (until M9)
    knr_candidates: int
    hour_period: np.ndarray
    pairs: np.ndarray
    transit_period_of: np.ndarray

    @property
    def modes(self) -> tuple[str, ...]:
        """The names of the modes"""
        return self.mode_table.names

    @property
    def mode_table(self) -> ModeTable:
        """The modes and their nests, as the kernels take them: those of the mappings, or the enabled ones of the list
        of names (until M9)"""
        if self.declared_modes is not None:
            return self.declared_modes
        return ModeTable.legacy(self.modes_enabled, self.los_params, self.pnr_candidates, self.knr_candidates)


@dataclass
class DepartureModeCoefficients:
    """Departure-time and mode coefficients as dense arrays; the first axis is the purpose

    The last axis of `asc` is the modes of `Settings.mode_table` at their `column`, and that of `nest_scale` its nests
    at their `nest_column`.
    """

    mode_terms: np.ndarray  # with the cost of the first income band
    cost_by_band: np.ndarray  # float64 (purposes, bands): the cost of each income band; one band where all are equal
    asc: np.ndarray
    nest_scale: np.ndarray
    time_scale: np.ndarray
    lot_scale: np.ndarray
    out_hour: np.ndarray
    ret_hour: np.ndarray
    duration: np.ndarray
    out_hour_pt: np.ndarray
    ret_hour_pt: np.ndarray
    duration_pt: np.ndarray
    person_columns: dict[str, dict[str, float]]
    shadow_pricing: dict[str, float]  # of the park-and-ride lots


@dataclass
class Coefficients:
    """The coefficient files, validated, with sections merged and missing terms set to zero"""

    departure_mode: DepartureModeCoefficients
    work_location: dict
    school_location: dict
    car_ownership: dict
    tour_frequency: dict
    tour_destination: dict
    detours: dict


class _Loader(yaml.SafeLoader):
    """yaml.SafeLoader, but a key given twice in a mapping is an error: the last one would silently win"""

    def compose_mapping_node(self, anchor: str) -> yaml.MappingNode:
        node = super().compose_mapping_node(anchor)
        seen = set()
        for key, _ in node.value:
            if isinstance(key, yaml.ScalarNode):
                if (key.tag, key.value) in seen:
                    raise yaml.MarkedYAMLError(problem=f"key {key.value!r} given twice", problem_mark=key.start_mark)
                seen.add((key.tag, key.value))
        return node


def _read_yaml(path: Path) -> Any:
    if not path.is_file():
        raise ValueError(f"{path.name}: no file {path}")
    try:
        return yaml.load(path.read_text(encoding="utf-8"), _Loader)
    except (yaml.YAMLError, UnicodeDecodeError) as error:
        raise ValueError(f"{path.name}: {error}") from None


def _sub(where: str, key: object) -> str:
    """Extend `file.yml` or `file.yml: a.b` with one more key"""
    return f"{where}.{key}" if ": " in where else f"{where}: {key}"


def check_mapping(
    value: Any,
    where: str,
    allowed: Collection[str] | None = None,
    required: Iterable[str] = (),
    what: str = "key",
) -> dict:
    value = {} if value is None else value
    if not isinstance(value, dict):
        raise ValueError(f"{where}: expected a mapping, got {value!r}")  # noqa: TRY004 (bad input, not a bug)
    for key in value:
        if allowed is not None and key not in allowed:
            raise ValueError(f"{where}: unknown {what} {key!r}; expected one of {', '.join(allowed)}")
    for key in required:
        if key not in value:
            raise ValueError(f"{where}: missing key {key!r}")
    return value


def check_list(value: Any, where: str) -> list:
    if not isinstance(value, list):
        raise ValueError(f"{where}: expected a list, got {value!r}")  # noqa: TRY004 (bad input, not a bug)
    return value


def check_number(value: Any, where: str, kind: type = float) -> Any:
    """`value` as a finite number; `kind` int takes whole numbers only"""
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{where}: expected a number, got {value!r}") from None
    if not math.isfinite(number) or (kind is int and not number.is_integer()):
        raise ValueError(f"{where}: expected {'an integer' if kind is int else 'a finite number'}, got {value!r}")
    return kind(value if isinstance(value, int) else number)


def _fill(value: Any, spec: Any, where: str) -> Any:
    """Validate a coefficient entry against `spec`, reading missing terms as zero

    `spec` is `float` or `int` (a number), `n` (a list of n numbers; 0: one or more), `[n]` (a number, or a list of
    one for each of n income bands; read as the list), a dict of specs (those keys only) or a tuple (allowed keys or
    None, spec of each value, what a key is called).
    """
    if isinstance(spec, dict):
        value = check_mapping(value, where, spec)
        return {k: _fill(value.get(k), s, _sub(where, k)) for k, s in spec.items()}
    if isinstance(spec, tuple):
        allowed, item, what = spec
        value = check_mapping(value, where, allowed, what=what)
        return {k: _fill(v, item, _sub(where, k)) for k, v in value.items()}
    if spec is float or spec is int:
        return spec() if value is None else check_number(value, where, spec)
    if isinstance(spec, list):
        bands = spec[0]
        if isinstance(value, list) and len(value) != bands:
            raise ValueError(f"{where}: expected a number, or a list of {bands}: one per income band")
        return _fill(value if isinstance(value, list) else [0.0 if value is None else value] * bands, bands, where)
    values = [0.0] * max(spec, 1) if value is None else value
    if not isinstance(values, list) or not values or (spec and len(values) != spec):
        raise ValueError(f"{where}: expected a list of {spec or 'one or more'} numbers")
    return [check_number(v, where) for v in values]


def _merge_purpose(section: dict, purpose: str) -> dict:
    """The `all` entry with the purpose's on top, key by key, one level deep"""
    entry = dict(section.get("all") or {})
    for key, new in (section.get(purpose) or {}).items():
        old = entry.get(key)
        entry[key] = old | new if isinstance(old, dict) and isinstance(new, dict) else new
    return entry


def _named(own: Iterable[str], known: Iterable[str]) -> tuple[str, ...]:
    """The names that coefficient entries may have: the known ones, ignored where the model lacks them, and its own"""
    known = tuple(known)
    return (*known, *(name for name in own if name not in known))


def _by_purpose(
    value: Any,
    spec: dict,
    purposes: Iterable[str],
    where: str,
    allowed: Iterable[str],
    optional: bool = False,
) -> dict[str, dict]:
    """The `all` entry overridden key by key, one level deep, by each purpose's entry

    Entries of the `allowed` purposes that aren't `purposes` are checked and ignored. Without `all`, a section with
    entries needs one for every purpose, unless `optional`.
    """
    section = check_mapping(value, where, ("all", *allowed), what="purpose")
    if section and "all" not in section and not optional:
        check_mapping(section, where, required=purposes)
    for name, entry in section.items():
        _fill(entry, spec, _sub(where, name))  # so that errors name the entry they come from
    return {purpose: _fill(_merge_purpose(section, purpose), spec, _sub(where, purpose)) for purpose in purposes}


def wfh_tiers(work_from_home: dict) -> dict[str, dict]:
    """The alternatives of work from home with terms, by name, in the order of their codes from 1: `home`, full time,
    with the terms of `work_from_home`, then its `hybrid` tiers"""
    return {"home": work_from_home, **work_from_home["hybrid"]}


def _check_size(size: dict[str, float] | None, where: str) -> None:
    if not size or min(size.values()) < 0 or max(size.values()) == 0:
        raise ValueError(f"{where}: a size term needs non-negative coefficients, at least one of them positive")


def _load_fare_table(value: Any, where: str, folder: Path) -> FareTable:
    """A {from: {to: fare}} mapping, or the path of a table with the columns from, to and fare"""
    if isinstance(value, str):
        path = folder / value.replace("\\", "/")
        table = read_table(path, ("from", "to", "fare"), where)
        rows, where = table[["from", "to", "fare"]].itertuples(index=False, name=None), path.name
    else:
        rows = [
            (a, b, fare)
            for a, row in check_mapping(value, where).items()
            for b, fare in check_mapping(row, _sub(where, a)).items()
        ]
    fares = {}
    for a, b, fare in rows:
        pair = check_number(a, where, int), check_number(b, where, int)
        at = f"{where}: from {pair[0]} to {pair[1]}"
        if pair in fares:
            raise ValueError(f"{at}: given twice")
        fares[pair] = check_number(fare, at)
        if fares[pair] < 0:
            raise ValueError(f"{at}: negative fare")
    return FareTable(where, fares)


def _person_types(
    value: Any, where: str, levels: tuple[str, ...]
) -> tuple[tuple[str, ...], tuple[PersonTypeRule, ...], str | None]:
    """The names of the person types, by default terms.PERSON_TYPES, and their rules or the persons column of them"""
    if value is None:  # without a level named tertiary, nobody is a university student
        value = {"rules": [rule for rule in PERSON_TYPE_RULES if rule.get("student") in (None, *levels)]}
    entry = check_mapping(value, where, ("names", "rules", "column"))
    names = check_list(entry.get("names", list(terms.PERSON_TYPES)), _sub(where, "names"))
    if not names or not all(isinstance(name, str) for name in names) or len(set(names)) < len(names) or "all" in names:
        raise ValueError(f"{_sub(where, 'names')}: expected distinct names, other than all")
    if ("rules" in entry) == ("column" in entry):
        raise ValueError(f"{where}: expected rules or a column, one of the two")
    if "column" in entry:
        if not isinstance(entry["column"], str):
            raise ValueError(f"{_sub(where, 'column')}: expected a column name, got {entry['column']!r}")
        return tuple(names), (), entry["column"]

    where_rules = _sub(where, "rules")
    rules = check_list(entry["rules"], where_rules)
    parsed = []
    for i, rule in enumerate(rules):
        at = f"{where_rules}[{i}]"
        rule = check_mapping(rule, at, ("type", "min_age", "max_age", "worker", "student"), ("type",))
        if rule["type"] not in names:
            raise ValueError(f"{at}.type: unknown person type {rule['type']!r}")
        if (len(rule) > 1) != (i < len(rules) - 1):
            raise ValueError(f"{where_rules}: every rule but the last needs a condition, and the last has none")
        integers = [key for key in ("min_age", "max_age", "worker") if key in rule]
        found = {key: check_number(rule[key], _sub(at, key), int) for key in integers}
        if min(found.values(), default=0) < 0 or found.get("worker", 0) > 2:
            raise ValueError(f"{at}: ages can't be negative, and worker is 0, 1 or 2")
        if "student" in rule:
            if rule["student"] not in ("none", *levels):
                raise ValueError(f"{at}.student: expected none or a school level, got {rule['student']!r}")
            found["student"] = ("none", *levels).index(rule["student"])
        parsed.append(PersonTypeRule(names.index(rule["type"]), **found))
    if not parsed:
        raise ValueError(f"{where_rules}: expected one rule at least")
    return tuple(names), tuple(parsed), None


# A fare: the numbers of terms.FARE_PARAMS, and the fares between fare zones, if any
Fare = tuple[tuple[float, ...], FareTable | None]


def _load_fare(value: Any, where: str, folder: Path, person_types: tuple[str, ...]) -> tuple[Fare, dict[str, Fare]]:
    """A fare of the settings, and that of each person type of the model for which it has an entry, in entry order"""
    names = terms.FARE_PARAMS
    entry_keys = (*names, "zones")
    general = check_mapping(value, where, (*entry_keys, "person_type"), names)
    where_types = _sub(where, "person_type")
    allowed = _named(person_types, terms.PERSON_TYPES)
    by_type = check_mapping(general.get("person_type"), where_types, allowed, what="person type")

    def fare(entry: dict, at: str) -> tuple[float, ...]:
        return tuple(check_number(entry[name], _sub(at, name)) for name in names)

    def table(entry: dict, at: str, default: FareTable | None = None) -> FareTable | None:
        return _load_fare_table(entry["zones"], _sub(at, "zones"), folder) if "zones" in entry else default

    own = fare(general, where), table(general, where)
    types = {}
    for person_type, entry in by_type.items():
        at = _sub(where_types, person_type)
        entry = check_mapping(entry, at, entry_keys)
        found = fare(general | entry, at), table(entry, at, own[1])
        if person_type in person_types:  # not a known type that the model doesn't have
            types[person_type] = found
    return own, types


def _fare_classes(
    fares: list[tuple[Fare, dict[str, Fare]]], person_types: tuple[str, ...]
) -> tuple[np.ndarray, np.ndarray, tuple[tuple[FareTable | None, ...], ...]]:
    """The fare classes of the fares of the transit groups: the distinct tuples of a person type's fares over the groups

    That of the types without entries first, then in the order of the types' first entries, group by group. Returns the
    numbers of each class's fares, float64 (classes, groups, 3), the class of each person type, and the fare tables of
    each class on each group.
    """
    classes = [tuple(own for own, _ in fares)]
    fare_class = np.zeros(len(person_types), np.int8)
    for person_type in dict.fromkeys(name for _, types in fares for name in types):
        found = tuple(types.get(person_type, own) for own, types in fares)
        if found not in classes:
            classes.append(found)
        fare_class[person_types.index(person_type)] = classes.index(found)
    numbers = np.array([[values for values, _ in of_class] for of_class in classes])
    return numbers, fare_class, tuple(tuple(table for _, table in of_class) for of_class in classes)


def load_settings(path: str | Path) -> Settings:
    """Read and validate a settings file

    Parameters
    ----------
    path : str or Path
        The YAML settings file; relative paths in it resolve from its folder.

    Returns
    -------
    Settings
    """
    path = Path(path).resolve()
    folder, file = path.parent, path.name
    top = (
        "seed",
        "threads",
        "inputs",
        "coefficients",
        "day_start",
        "periods",
        "purposes",
        "modes",
        "population",
        "skims",
    )
    optional = ("nests", "transit_periods", "transit_access", "long_term_decisions", "logsum_memory")
    cfg = check_mapping(_read_yaml(path), file, (*top, *optional), top)

    def section(value: Any, where: str, required: tuple[str, ...], optional: tuple[str, ...] = ()) -> dict:
        return check_mapping(value, f"{file}: {where}", (*required, *optional), required)

    def number(value: Any, where: str, kind: type = float) -> Any:
        return check_number(value, f"{file}: {where}", kind)

    def names(value: Any, where: str) -> list:
        return check_list(value, f"{file}: {where}")

    def file_path(value: Any, where: str) -> Path:
        if not isinstance(value, str):
            raise ValueError(f"{file}: {where}: expected a path, got {value!r}")  # noqa: TRY004
        return folder / value.replace("\\", "/")  # a path written on Windows reads everywhere

    inputs = section(cfg["inputs"], "inputs", ("landuse", "households", "persons"), ("centroids",))
    required = ("driving_age", "sectors", "school_levels")
    population = section(cfg["population"], "population", required, ("person_types", "income_bands", "columns"))
    school_levels = tuple(names(population["school_levels"], "population.school_levels"))
    person_types, type_rules, type_column = _person_types(
        population.get("person_types"), f"{file}: population.person_types", school_levels
    )
    bands = names(population.get("income_bands", []), "population.income_bands")
    income_bands = tuple(number(limit, "population.income_bands") for limit in bands)
    if len(income_bands) > 2 or list(income_bands) != sorted(set(income_bands)):
        raise ValueError(f"{file}: population.income_bands: expected at most two limits, in increasing order")
    where = f"{file}: population.columns"
    population_columns = check_mapping(population.get("columns"), where, LAYOUT_COLUMNS, what="column")
    found = list(population_columns.values())
    if not all(isinstance(name, str) for name in found) or len(set(found)) < len(found):
        raise ValueError(f"{where}: expected the files' name of each column, no name given twice")
    skim_keys = (*terms.LOS_PARAMS, "reference_period", "parking_cost_column")
    skims = section(cfg["skims"], "skims", skim_keys, ("fare", "transit", "intrazonal_ratio"))
    los_params = np.array([number(skims[name], f"skims.{name}") for name in terms.LOS_PARAMS])
    for name in ("walk_speed_kmh", "bike_speed_kmh"):
        if los_params[terms.LOS_PARAMS.index(name)] <= 0:
            raise ValueError(f"{file}: skims.{name}: must be positive")

    long_term = None
    if "long_term_decisions" in cfg:
        tables = ("households", "persons")
        entry = section(cfg["long_term_decisions"], "long_term_decisions", tables)
        households, persons = (file_path(entry[name], f"long_term_decisions.{name}") for name in tables)
        long_term = households, persons

    # The modes: the mappings of modes and nests, or until M9 a list of names of terms.MODES with transit_access
    declared, candidates, groups = None, {"pnr_candidates": 0, "knr_candidates": 0}, {"transit": {}}
    if isinstance(cfg["modes"], list):
        modes = cfg["modes"]
        unknown = [mode for mode in modes if mode not in terms.MODES]
        if unknown:
            raise ValueError(f"{file}: modes: unknown mode {unknown[0]!r}")
        for key, given in (("nests", "nests" in cfg), ("skims.transit", "transit" in skims)):
            if given:
                raise ValueError(f"{file}: {key}: needs modes as a mapping")
        needed = [key for key in candidates if key.removesuffix("_candidates") in modes]
        access = check_mapping(cfg.get("transit_access"), f"{file}: transit_access", tuple(candidates), needed)
        for key in candidates:
            count = candidates[key] = number(access.get(key, 0), f"transit_access.{key}", int)
            if count < 0:
                raise ValueError(f"{file}: transit_access.{key}: must not be negative")
            if count == 0 and key in needed:
                raise ValueError(f"{file}: transit_access.{key}: must be at least 1 when its mode is enabled")
        enabled = np.array([mode in modes for mode in terms.MODES], np.uint8)
        table = ModeTable.legacy(enabled, los_params, candidates["pnr_candidates"], candidates["knr_candidates"])
    else:
        if "transit_access" in cfg:
            raise ValueError(f"{file}: transit_access: not with modes as a mapping, whose modes give their candidates")
        if "transit" in skims:
            where = f"{file}: skims.transit"
            groups = check_mapping(skims["transit"], where)
            if not groups or not all(isinstance(name, str) and name for name in groups):
                raise ValueError(f"{where}: expected the transit groups, by name")
            groups = {name: check_mapping(group, f"{where}.{name}", ("fare",)) for name, group in groups.items()}
        table = declared = load_modes(cfg["modes"], cfg.get("nests"), file, tuple(groups), los_params)
        enabled = np.isin(terms.MODES, table.names).astype(np.uint8)

    # The fare of each transit group: its own, or skims.fare, which a model with transit needs for the groups without
    transit = bool((table.transit >= 0).any())
    shared_needed = transit and any("fare" not in group for group in groups.values())
    shared = _load_fare(
        skims.get("fare", None if shared_needed else dict.fromkeys(terms.FARE_PARAMS, 0.0)),
        f"{file}: skims.fare",
        folder,
        person_types,
    )
    fares, fare_class, fare_tables = _fare_classes(
        [
            _load_fare(group["fare"], f"{file}: skims.transit.{name}.fare", folder, person_types)
            if "fare" in group
            else shared
            for name, group in groups.items()
        ],
        person_types,
    )
    if not transit:  # the fares then change nothing: one set of logsums
        fares, fare_class, fare_tables = fares[:1], np.zeros_like(fare_class), ((None,) * len(groups),)

    day_start = number(cfg["day_start"], "day_start", int)
    period_keys = ("name", "start", "capacity_factor")
    entries = [
        section(entry, "periods", period_keys, ("transit_period",)) for entry in names(cfg["periods"], "periods")
    ]
    services = [entry.get("transit_period", "all") for entry in entries]  # the transit period of each period
    transit_periods = tuple(names(cfg.get("transit_periods") or list(dict.fromkeys(services)), "transit_periods"))
    starts = [number(entry["start"], "periods.start", int) for entry in entries]
    offsets = [(start - day_start) % 24 for start in starts]
    in_day = all(0 <= hour < 24 for hour in (day_start, *starts))
    if not in_day or offsets[:1] != [0] or offsets != sorted(set(offsets)):
        raise ValueError(
            f"{file}: periods: hours must be 0..23, the first period must start at day_start ({day_start}) "
            "and each later one after the one before it"
        )
    lengths = np.diff([*offsets, 24])
    periods = []
    for entry, start, service in zip(entries, starts, services, strict=True):
        if service not in transit_periods:
            raise ValueError(f"{file}: periods: unknown transit_period {service!r}")
        factor = number(entry["capacity_factor"], "periods.capacity_factor")
        if factor <= 0:
            raise ValueError(f"{file}: periods.capacity_factor: must be positive")
        periods.append(Period(entry["name"], start, factor, transit_periods.index(service)))
    period_names = [period.name for period in periods]
    if len(set(period_names)) != len(period_names):
        raise ValueError(f"{file}: periods: duplicated name")
    if skims["reference_period"] not in period_names:
        raise ValueError(f"{file}: skims.reference_period: unknown period {skims['reference_period']!r}")

    purposes = check_mapping(cfg["purposes"], f"{file}: purposes")
    max_tours, codes, usual = [], {}, {}
    for name, entry in purposes.items():
        where = f"purposes.{name}"
        if not isinstance(name, str) or name == "all":
            raise ValueError(f"{file}: purposes: a purpose is named with text other than all, got {name!r}")
        entry = section(entry, where, ("max_tours",), ("code", "usual_location"))
        max_tours.append(number(entry["max_tours"], where, int))
        if not 1 <= max_tours[-1] <= 9:  # tour ids hold the instance in one digit
            raise ValueError(f"{file}: {where}.max_tours: must be between 1 and 9")
        known = keys.PURPOSES.get(name)  # a known purpose has its code and usual location
        if known is None and "code" not in entry:
            raise ValueError(f"{file}: {where}: needs a code, not being one of {', '.join(keys.PURPOSES)}")
        code = codes[name] = number(entry.get("code", known), f"{where}.code", int)
        taken = [other for other in codes if codes[other] == code and other != name]
        if known is not None and code != known:
            raise ValueError(f"{file}: {where}.code: the code of {name} is {known}")
        if not 1 <= code <= 9:  # tour ids hold the purpose code in one digit
            raise ValueError(f"{file}: {where}.code: must be between 1 and 9")
        if taken:
            raise ValueError(f"{file}: {where}.code: {code} is the code of {taken[0]}")
        location = usual[name] = entry.get("usual_location", USUAL_LOCATIONS.get(name))
        if known is not None and location != USUAL_LOCATIONS.get(name):
            raise ValueError(f"{file}: {where}.usual_location: {name} has {USUAL_LOCATIONS.get(name) or 'none'}")
        if location not in ("work", "school", None) or (location and list(usual.values()).count(location) > 1):
            raise ValueError(f"{file}: {where}.usual_location: expected work or school, of no other purpose")

    intrazonal_ratio = number(skims.get("intrazonal_ratio", 0.5), "skims.intrazonal_ratio")
    if intrazonal_ratio <= 0:
        raise ValueError(f"{file}: skims.intrazonal_ratio: must be positive")
    seed = number(cfg["seed"], "seed", int)
    if not 0 <= seed < 2**64:
        raise ValueError(f"{file}: seed: must be from 0 to 2^64 - 1")
    logsum_memory = number(cfg.get("logsum_memory", 2.0), "logsum_memory")
    if logsum_memory < 0:
        raise ValueError(f"{file}: logsum_memory: must not be negative")
    return Settings(
        folder=folder,
        file=file,
        seed=seed,
        threads=number(cfg["threads"], "threads", int),
        logsum_memory=logsum_memory,
        landuse_path=file_path(inputs["landuse"], "inputs.landuse"),
        households_path=file_path(inputs["households"], "inputs.households"),
        persons_path=file_path(inputs["persons"], "inputs.persons"),
        centroids_path=file_path(inputs["centroids"], "inputs.centroids") if inputs.get("centroids") else None,
        coefficients_folder=file_path(cfg["coefficients"], "coefficients"),
        long_term_paths=long_term,
        day_start=day_start,
        periods=tuple(periods),
        transit_periods=transit_periods,
        purposes=tuple(purposes),
        max_tours=np.array(max_tours, np.int8),
        purpose_codes=np.array(list(codes.values()), np.int64),
        usual_location=tuple(usual.values()),
        accessibility_purpose=list(purposes).index("shopping") if "shopping" in purposes else -1,
        modes_enabled=enabled,
        declared_modes=declared,
        driving_age=number(population["driving_age"], "population.driving_age", int),
        sectors=tuple(names(population["sectors"], "population.sectors")),
        school_levels=school_levels,
        person_types=person_types,
        person_type_rules=type_rules,
        person_type_column=type_column,
        income_bands=income_bands,
        population_columns=population_columns,
        reference_period=period_names.index(skims["reference_period"]),
        intrazonal_ratio=intrazonal_ratio,
        los_params=los_params,
        fares=fares,
        fare_class=fare_class,
        fare_tables=fare_tables,
        parking_cost_column=skims["parking_cost_column"],
        pnr_candidates=candidates["pnr_candidates"],
        knr_candidates=candidates["knr_candidates"],
        hour_period=np.repeat(np.arange(len(periods), dtype=np.int8), lengths),
        pairs=np.column_stack(np.triu_indices(len(periods))).astype(np.int8),
        transit_period_of=np.array([period.transit_period for period in periods], np.int32),
    )


def load_zone_fares(settings: Settings, landuse: LandUse, stations: Stations) -> ZoneFares | None:
    """The fare zones of the zones and stations, `fare_zone` in their tables, and the fares between them

    None when the settings give no fares between fare zones.
    """
    tables = settings.fare_tables
    if all(table is None for of_class in tables for table in of_class):
        return None
    found = []
    for path, key, ids, values in (
        (settings.landuse_path, "zone_id", landuse.zone_ids, landuse.columns.get("fare_zone")),
        (settings.centroids_path, "centroid_id", stations.centroid_id, stations.fare_zone),
    ):
        values = np.full(len(ids), np.nan) if values is None else values
        bad = ids[~np.isfinite(values) | (values != np.round(values))]
        if bad.size:
            name = path.name if path else "centroids"
            raise ValueError(f"{name}: zone fares need a whole number fare_zone for {key} {bad[0]}")
        found.append(values.astype(np.int64))
    used, index = np.unique(np.concatenate(found), return_inverse=True)
    fare = np.zeros((len(tables), len(tables[0]), len(used), len(used)))
    for f, g in np.ndindex(fare.shape[:2]):  # fare class, transit group
        table = tables[f][g]
        if table is None:
            continue
        for (i, a), (j, b) in itertools.product(enumerate(used.tolist()), repeat=2):
            if (a, b) not in table.fares:
                raise ValueError(f"{table.where}: no fare from fare zone {a} to fare zone {b}")
            fare[f, g, i, j] = table.fares[a, b]
    index = index.astype(np.int32)
    return ZoneFares(fare, index[: len(landuse.zone_ids)], index[len(landuse.zone_ids) :])


def load_coefficients(settings: Settings, landuse: LandUse, population: bool = True) -> Coefficients:
    """Read and validate the coefficient files

    Parameters
    ----------
    settings : Settings
        Gives the coefficients folder, the purposes, sectors and school levels, and the household and person tables.
    landuse : LandUse
        Must have every land-use column that the settings and coefficient files name.
    population : bool, default True
        Check that the household and person columns that the files name are complete numbers, which reads those tables.

    Returns
    -------
    Coefficients
        Entries of the known purposes and person types that the settings leave out are checked and ignored.
    """
    needed = [("skims.parking_cost_column", settings.parking_cost_column)]
    needed += [("population.sectors", f"emp_{sector}") for sector in settings.sectors]
    needed += [("population.school_levels", f"enrol_{level}") for level in settings.school_levels]
    for key, column in needed:
        if column not in landuse.columns:
            raise ValueError(f"{settings.file}: {key}: land use has no numeric column {column!r}")

    folder = settings.coefficients_folder
    if not folder.is_dir():
        raise ValueError(f"{settings.file}: coefficients: no folder {folder}")
    columns = (tuple(landuse.columns), float, "numeric land-use column")
    named = (None, float, "column")
    location = {"logsum": float, "distance": {"linear": float, "log": float}, "intrazonal": float}
    shadow = {"max_iterations": int, "tolerance": float, "damping": float}

    def location_file(file: str, spec: dict) -> dict:
        raw = check_mapping(_read_yaml(folder / file), file)
        check_mapping(raw.get("shadow_pricing"), f"{file}: shadow_pricing", required=shadow)
        return _fill(raw, spec | {"shadow_pricing": shadow}, file)

    wfh = {
        "constant": float,
        "part_time": float,
        "income_100k": float,
        "commute_logsum": float,
        "sector": dict.fromkeys(settings.sectors, float),
        "person_columns": named,
    }
    wfh["hybrid"] = (None, wfh | {"commute_probability": float}, "tier")
    commute = location | {"sector_size": (settings.sectors, columns, "sector"), "zone_columns": columns}
    work = location_file("work_location.yml", {"work_from_home": wfh, "commute": commute})
    for name, tier in work["work_from_home"]["hybrid"].items():
        where = f"work_location.yml: work_from_home.hybrid.{name}"
        if name == "home":
            raise ValueError(f"{where}: the name home is taken by working from home full time")
        if not 0 < tier["commute_probability"] < 1:
            raise ValueError(f"{where}.commute_probability: must be between 0 and 1")
    for sector in settings.sectors:
        _check_size(work["commute"]["sector_size"].get(sector), f"work_location.yml: commute.sector_size.{sector}")

    levels = (settings.school_levels, {"size": columns} | location, "school level")
    school = location_file("school_location.yml", {"levels": levels})
    for level in settings.school_levels:
        _check_size(school["levels"].get(level, {}).get("size"), f"school_location.yml: levels.{level}.size")

    car_spec = {
        "terms": dict.fromkeys(CAR_TERMS, 4),
        "household_columns": (None, 4, "column"),
        "zone_columns": (tuple(landuse.columns), 4, "numeric land-use column"),
    }
    car = _fill(_read_yaml(folder / "car_ownership.yml"), car_spec, "car_ownership.yml")

    purposes = _named(settings.purposes, keys.PURPOSES)
    frequency_spec = {
        "constant": 0,
        "person_type": dict.fromkeys(_named(settings.person_types, terms.PERSON_TYPES), float),
        "accessibility": float,
        "tours_so_far": float,
        "log_income": float,
        "person_columns": named,
        "household_columns": named,
        "zone_columns": columns,
    }
    file = "tour_frequency.yml"
    frequency = _by_purpose(_read_yaml(folder / file), frequency_spec, settings.purposes, file, purposes)
    for entry in frequency.values():  # without the known types that the model doesn't have
        entry["person_type"] = {name: entry["person_type"][name] for name in settings.person_types}

    file = "tour_destination.yml"
    usual = dict(zip(settings.purposes, settings.usual_location, strict=True))
    destination = _by_purpose(
        _read_yaml(folder / file),
        {"size": columns} | location | {"zone_columns": columns, "zone_constants": (None, float, "zone")},
        [p for p in settings.purposes if usual[p] is None],
        file,
        [p for p in purposes if usual.get(p, USUAL_LOCATIONS.get(p)) is None],
    )
    zone_ids = set(landuse.zone_ids.tolist())
    for purpose, entry in destination.items():
        _check_size(entry["size"], f"{file}: {purpose}.size")
        for zone in entry["zone_constants"]:
            if zone not in zone_ids:
                raise ValueError(f"{file}: {purpose}.zone_constants: unknown zone id {zone!r}")

    departure = _load_departure_mode(settings)
    person, household, either = ("person",), ("household",), ("person", "household")
    named: list[tuple[str, tuple[str, ...], str]] = []  # population columns: file, tables, name
    for tier in wfh_tiers(work["work_from_home"]).values():
        named += [("work_location.yml", either, name) for name in tier["person_columns"]]
    named += [("car_ownership.yml", household, name) for name in car["household_columns"]]
    for entry in frequency.values():
        named += [("tour_frequency.yml", person, name) for name in entry["person_columns"]]
        named += [("tour_frequency.yml", household, name) for name in entry["household_columns"]]
    for columns_of_mode in departure.person_columns.values():
        named += [("departure_mode.yml", either, name) for name in columns_of_mode]
    if population:
        check_columns(settings.households_path, settings.persons_path, named, settings.population_columns)

    return Coefficients(
        departure_mode=departure,
        work_location=work,
        school_location=school,
        car_ownership=car,
        tour_frequency=frequency,
        tour_destination=destination,
        detours=_load_detours(settings, columns),
    )


def _load_detours(settings: Settings, columns: tuple) -> dict:
    file = "detours.yml"
    raw = check_mapping(_read_yaml(settings.coefficients_folder / file), file, ("frequency", "purpose", "location"))
    named = _named(settings.purposes, keys.PURPOSES)
    frequency_spec = dict.fromkeys(("constant", "duration", "transit", "active"), 4)
    frequency = _by_purpose(raw.get("frequency"), frequency_spec, settings.purposes, f"{file}: frequency", named)

    stops = (named, float, "purpose")
    legs = (named, {"outbound": stops, "return": stops}, "purpose")
    table = _fill(raw.get("purpose"), legs, f"{file}: purpose")
    location_spec = {
        "impedance": dict.fromkeys(("car", "transit", "walk", "bike"), float),
        "size": (named, columns, "purpose"),
    }
    location = _fill(raw.get("location"), location_spec, f"{file}: location")
    for mode, beta in location["impedance"].items():
        if beta > 0:
            raise ValueError(f"{file}: location.impedance.{mode}: must not be positive")
    location["size"] = {p: size for p, size in location["size"].items() if p in settings.purposes}

    purposes: dict = {}
    for tour in settings.purposes:
        purposes[tour] = {}
        for leg in ("outbound", "return"):
            given = table.get(tour, {}).get(leg, {})
            weights = {p: w for p, w in given.items() if p in settings.purposes}
            if not given or min(weights.values(), default=0) < 0:
                raise ValueError(f"{file}: purpose.{tour}.{leg}: needs weights, none negative")
            total = sum(weights.values()) or 1.0  # 0: the leg has no stops
            purposes[tour][leg] = {p: w / total for p, w in weights.items()}
            for stop in (p for p, w in weights.items() if w > 0):
                _check_size(location["size"].get(stop), f"{file}: location.size.{stop}")
    return {"frequency": frequency, "purpose": purposes, "location": location}


def _load_departure_mode(settings: Settings) -> DepartureModeCoefficients:
    file = "departure_mode.yml"
    sections = ("nesting", "utility", "constants", "person_columns", "departure", "person_type_departure")
    sections += ("shadow_pricing",)
    raw = check_mapping(_read_yaml(settings.coefficients_folder / file), file, sections)
    purposes, named = settings.purposes, _named(settings.purposes, keys.PURPOSES)
    table = settings.mode_table
    # The modes and nests that the file names: those of the mappings, or with the list of names all of terms.MODES
    # and terms.NESTS (until M9)
    modes, nests = (table.names, table.nests) if settings.declared_modes is not None else (terms.MODES, terms.NESTS)

    def by_purpose(name: str, spec: dict, optional: bool = False) -> dict[str, dict]:
        return _by_purpose(raw.get(name), spec, purposes, f"{file}: {name}", named, optional=optional)

    scales = {"nest_scale": dict.fromkeys(nests, float), "time_scale": float, "lot_scale": float}
    nesting = by_purpose("nesting", scales)
    bands = len(settings.income_bands) + 1
    utility = by_purpose("utility", dict.fromkeys(terms.MODE_TERMS, float) | {"cost": [bands]})
    # optional: no constants is a meaningful set, and calibration may write them for one purpose only
    constants = by_purpose("constants", dict.fromkeys(modes, terms.N_SEGMENTS), optional=True)
    departure = by_purpose("departure", dict.fromkeys(DEPARTURE_TERMS, terms.HOURS))
    person_spec = (modes, (None, float, "column"), "mode")
    person_columns = _fill(raw.get("person_columns"), person_spec, f"{file}: person_columns")
    where = f"{file}: shadow_pricing"
    pricing = LOT_PRICING | check_mapping(raw.get("shadow_pricing"), where, tuple(LOT_PRICING))
    pricing = {key: check_number(pricing[key], _sub(where, key), type(value)) for key, value in LOT_PRICING.items()}

    nest_scale = np.array([[nesting[p]["nest_scale"][nest] for nest in nests] for p in purposes])
    time_scale = np.array([nesting[p]["time_scale"] for p in purposes])
    lot_scale = np.array([nesting[p]["lot_scale"] for p in purposes])
    scale = np.column_stack([nest_scale[:, table.nest_column], np.ones(len(purposes))])  # the table's nests, the root
    if len(unscaled := np.argwhere(scale[:, :-1] <= 0)):  # such as a declared nest that the file leaves out
        p, n = unscaled[0]
        raise ValueError(f"{file}: nesting.{purposes[p]}.nest_scale.{table.nests[n]}: needs a value above 0")
    ordered = (lot_scale > 0) & (lot_scale <= time_scale)
    ordered &= time_scale <= scale[:, table.nest].min(axis=1, initial=1.0)  # of each mode's nest; -1: the root
    ordered &= (scale[:, :-1] <= scale[:, table.nest_parent]).all(axis=1)
    for purpose, ok in zip(purposes, ordered, strict=True):
        if not ok:
            raise ValueError(
                f"{file}: nesting.{purpose}: needs 0 < lot_scale <= time_scale <= the nest_scale of every nest that "
                "holds a mode, and every nest_scale <= its parent's <= 1"
            )
    cost = np.array([utility[p]["cost"] for p in purposes])  # by purpose and income band
    if (cost == cost[:, :1]).all():  # the same in every band: one band in the kernels
        cost = cost[:, :1].copy()
    first = [utility[p] | {"cost": utility[p]["cost"][0]} for p in purposes]  # with the cost of the first band

    hourly = {term: np.array([departure[p][term] for p in purposes]) for term in DEPARTURE_TERMS}
    n_types = len(settings.person_types)
    by_type = {term: np.repeat(values[:, None, :], n_types, axis=1) for term, values in hourly.items()}
    if name := raw.get("person_type_departure"):
        path = settings.coefficients_folder / name.replace("\\", "/") if isinstance(name, str) else None
        if path is None or not path.is_file():
            raise ValueError(f"{file}: person_type_departure: no file {name!r}")
        _add_person_type_shifts(path, settings, by_type)

    return DepartureModeCoefficients(
        mode_terms=np.array([[entry[term] for term in terms.MODE_TERMS] for entry in first]),
        cost_by_band=cost,
        asc=np.array([[constants[p][mode] for mode in modes] for p in purposes]).transpose(0, 2, 1),
        nest_scale=nest_scale,
        time_scale=time_scale,
        lot_scale=lot_scale,
        out_hour=hourly["out_hour"],
        ret_hour=hourly["ret_hour"],
        duration=hourly["duration"],
        out_hour_pt=by_type["out_hour"],
        ret_hour_pt=by_type["ret_hour"],
        duration_pt=by_type["duration"],
        person_columns=person_columns,
        shadow_pricing=pricing,
    )


def _add_person_type_shifts(path: Path, settings: Settings, by_type: dict[str, np.ndarray]) -> None:
    try:
        table = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        table = pd.DataFrame()
    purposes, types = settings.purposes, settings.person_types
    allowed = {
        "purpose": _named(purposes, keys.PURPOSES),
        "person_type": _named(types, terms.PERSON_TYPES),
        "term": DEPARTURE_TERMS,
        "hour": range(terms.HOURS),
    }
    if set(table.columns) != {*allowed, "value"}:
        raise ValueError(f"{path.name}: expected the columns {', '.join(allowed)}, value")
    for column, values in allowed.items():
        bad = table[column][~table[column].isin(values)]
        if len(bad):
            raise ValueError(f"{path.name}: unknown {column} '{bad.iloc[0]}'")
    if table.duplicated(list(allowed)).any():
        raise ValueError(f"{path.name}: duplicated rows")
    if not np.isfinite(pd.to_numeric(table["value"], errors="coerce")).all():
        raise ValueError(f"{path.name}: value must be a finite number")
    for term, rows in table[table["purpose"].isin(purposes) & table["person_type"].isin(types)].groupby("term"):
        index = (
            pd.Index(purposes).get_indexer(rows["purpose"]),
            pd.Index(types).get_indexer(rows["person_type"]),
            rows["hour"].to_numpy(int),
        )
        by_type[str(term)][index] += rows["value"].to_numpy(float)
