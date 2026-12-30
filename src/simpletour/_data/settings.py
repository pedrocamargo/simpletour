"""Loading and validation of the settings and coefficient files.

The Model files section of the documentation (https://pedrocamargo.github.io/simpletour/) defines the schema.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Collection, Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from simpletour import _keys as keys
from simpletour import _terms as terms
from simpletour._data.centroids import Stations
from simpletour._data.containers import STOP_NAMES
from simpletour._data.landuse import LandUse, Source, _read_database, read_table
from simpletour._data.modes import ModeTable, load_modes
from simpletour._data.population import LAYOUT_COLUMNS, check_columns
from simpletour._forms import BY, FORMS, Term, parts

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
OUT_OF_HOME_DURATIONS = 4  # hours away: 0, 1, 2 and 3 or more
OUT_OF_HOME_MOST = 9  # out-of-home tours of a person, which tour ids hold in one digit
LOT_PRICING = {"max_iterations": 20, "tolerance": 0.01}  # defaults of shadow_pricing in departure_mode.yml
PARKING_KEYS = ("parking_rate_column", "parking_cap_column", "free_parking_column")  # optional keys of skims
MEASURE_MODES = ("car", "transit", "walk", "bike")  # of the accessibility measures
CAR_TERMS = (
    "constant",
    "adults",
    "workers",
    "children",
    "log_income",
    "income",
    "work_accessibility",
    "shopping_accessibility",
)


@dataclass(frozen=True)
class Period:
    """A demand period: whole hours of the model day, from `start` to `end`

    Attributes
    ----------
    name : str
        The name that `skims.set_road`, `trip_matrices` and the tables take.
    start, end : int
        The clock hours, 0 to 23, at which it starts and ends: its end is the start of the next period, and that of the
        last period is the start of the first, `day_start`.
    transit_period : str
        The transit period whose skims it reads.
    """

    name: str
    start: int
    end: int
    transit_period: str


@dataclass(frozen=True)
class Measure:
    """An accessibility measure of the settings' `accessibility`, a value per zone that the coefficient files read as a
    zone column

    Either the land-use `column` summed over the zones within `minutes` by `mode` in `period`, or the destination logsum
    of `purpose` for households of `car_sufficiency`.

    Attributes
    ----------
    column : str
        The land-use column that is summed; empty for a logsum.
    minutes : float
        The most a zone may be away.
    mode : str
        `car`, `transit`, `walk` or `bike`.
    period : str
        The period whose skims are read.
    purpose : str or None
        `logsum`, a purpose without a usual location.
    car_sufficiency : int
        0, 1 or 2, of the logsum.
    """

    column: str = ""
    minutes: float = 0.0
    mode: str = ""
    period: str = ""
    purpose: str | None = None
    car_sufficiency: int = 2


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
    """The checked settings file, `DemandModel.settings`

    The fields mirror the settings file, whose page of the documentation
    (https://pedrocamargo.github.io/simpletour/files/settings.html) describes each key; paths are resolved from the
    file's folder. The modes are `DemandModel.modes`.

    Attributes
    ----------
    folder : Path
        The settings file's folder.
    file : str
        The settings file's name, which errors give.
    seed, threads : int
        `seed` and `threads`, or the `threads` that `DemandModel` was given.
    logsum_memory : float
        `logsum_memory`: GiB of destination logsums held at once.
    households_path, persons_path : Path
        `inputs.households` and `inputs.persons`.
    centroids_path : Path or None
        `inputs.centroids`.
    coefficients_folder : Path
        `coefficients`, or the folder of `DemandModel.load_coefficients`.
    long_term_paths : tuple of Path or None
        `long_term_decisions.households` and `.persons`.
    day_start : int
        `day_start`, the clock hour at which the model day starts.
    periods : tuple of Period
        `periods`, in order from `day_start`.
    transit_periods, transit_groups : tuple of str
        `transit_periods` and the names of `transit_groups` (one group, `transit`, without them).
    purposes : tuple of str
        The names of `purposes`, in order.
    usual_location : tuple of str or None
        Of each purpose: `work` or `school` where its tours go to the usual location, else None.
    driving_age : int
        `population.driving_age`.
    sectors, school_levels, person_types : tuple of str
        `population.sectors`, `population.school_levels` and the names of `population.person_types`.
    income_bands : tuple of float
        `population.income_bands`, the upper limits of household income of the first bands.
    reference_period : str
        `skims.reference_period`.
    intrazonal_ratio : float
        `skims.intrazonal_ratio`.
    parking_cost_column, parking_rate_column, parking_cap_column, free_parking_column : str or None
        The land-use columns of `skims`.
    districts : str or None
        `districts`, the land-use column of district ids.
    accessibility : dict
        `accessibility`, the accessibility measures by name, each a [](`~simpletour.Measure`).
    """

    folder: Path
    file: str
    seed: int
    threads: int
    logsum_memory: float
    landuse_sources: tuple[Source, ...]
    households_path: Path
    persons_path: Path
    centroids_path: Path | None
    coefficients_folder: Path
    long_term_paths: tuple[Path, Path] | None
    day_start: int
    periods: tuple[Period, ...]
    transit_periods: tuple[str, ...]
    transit_groups: tuple[str, ...]
    purposes: tuple[str, ...]
    usual_location: tuple[str | None, ...]
    driving_age: int
    sectors: tuple[str, ...]
    school_levels: tuple[str, ...]
    person_types: tuple[str, ...]
    income_bands: tuple[float, ...]
    reference_period: str
    intrazonal_ratio: float
    parking_cost_column: str
    parking_rate_column: str | None
    parking_cap_column: str | None
    free_parking_column: str | None
    districts: str | None
    accessibility: dict[str, Measure]
    # Derived, as the engine takes them
    _max_tours: np.ndarray
    _purpose_codes: np.ndarray
    _accessibility_purpose: int  # the position of shopping, whose accessibility car ownership reads; -1 without
    _mode_table: ModeTable  # the modes and their nests
    _person_type_rules: tuple[PersonTypeRule, ...]  # the first that applies; none with a column
    _person_type_column: str | None  # the persons column of the types (names, or numbers from 1), in place of rules
    _population_columns: dict[str, str]  # the population files' name of a column of the layout, where it isn't its own
    _reference_index: int  # the position of reference_period
    _los_params: np.ndarray
    _fares: np.ndarray  # float64 (fare classes, transit groups, len(terms.FARE_PARAMS))
    _fare_class: np.ndarray  # int8, the fare class of each person type
    _fare_tables: tuple[tuple[FareTable | None, ...], ...]  # by fare class and transit group; None: no fare zones
    _hour_period: np.ndarray  # int8, the period of each hour from day_start
    _pairs: np.ndarray  # int8 (period pairs, 2), out and return period
    _transit_period_of: np.ndarray  # int32, the position of each period's transit period


@dataclass
class DepartureModeCoefficients:
    """Departure-time and mode coefficients as dense arrays; the first axis is the purpose

    The last axis of `asc` is the modes of `Settings._mode_table`, and that of `nest_scale` its nests, in table order.
    """

    mode_terms: np.ndarray  # with the cost of the first income band
    # float64 (purposes, bands): the cost of each income band; one band where all are equal and no purpose has a
    # cost_income_elasticity
    cost_by_band: np.ndarray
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
    segment_by: str | None  # what `segment_departure` shifts the hour terms by
    segment_values: tuple[int, ...]
    # float64 (purposes, 1 + segment values, 24): what each segment adds to the hour terms; the first row, of the
    # others, is 0
    out_hour_seg: np.ndarray
    ret_hour_seg: np.ndarray
    duration_seg: np.ndarray
    # float64 (purposes, modes, 24): what each mode adds to the purpose's hour terms
    out_hour_mode: np.ndarray
    ret_hour_mode: np.ndarray
    duration_mode: np.ndarray
    person_columns: dict[str, dict[str, dict]]  # {mode: {column: term}}
    zone_columns: dict[str, dict[str, dict]]  # {mode: {land-use column of the destination: term}}
    distance: dict[str, dict]  # {mode: term of the road km of each leg}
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
    stops: dict
    out_of_home: dict = field(default_factory=dict)  # empty: no out-of-home tours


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
    one for each of n income bands; read as the list), a `Term` (a number or a functional form), a dict of specs (those
    keys only) or a tuple (allowed keys or None, spec of each value, what a key is called).
    """
    if isinstance(spec, (Term, Segments, DistrictPairs, SizeForm, SizeScale, FirstOf)):
        return spec.parse(value, where)
    if isinstance(spec, dict):
        value = check_mapping(value, where, spec)
        return {k: _fill(value.get(k), s, _sub(where, k)) for k, s in spec.items()}
    if isinstance(spec, tuple):
        allowed, item, what = spec
        value = check_mapping(value, where, allowed, what=what)
        return {k: _fill(v, item, _sub(where, k)) for k, v in value.items()}
    if (spec is float or isinstance(spec, list)) and isinstance(value, dict) and "by" in value:
        raise ValueError(f"{where}: takes no `by`: it is a number, the same for every chooser")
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


class FirstOf:
    """The spec of a list of n numbers or more, of which the first n are read; missing, n zeros"""

    def __init__(self, n: int):
        self.n = n

    def parse(self, value: Any, where: str) -> list[float]:
        values = [0.0] * self.n if value is None else value
        if not isinstance(values, list) or len(values) < self.n:
            raise ValueError(f"{where}: expected a list of at least {self.n} numbers")
        return [check_number(v, where) for v in values][: self.n]


class SizeForm:
    """The spec of a location entry's `size_form`: log_sum (default) or separate"""

    def parse(self, value: Any, where: str) -> str:
        if value not in (None, "log_sum", "separate"):
            raise ValueError(f"{where}: expected log_sum or separate, got {value!r}")
        return value or "log_sum"


class SizeScale:
    """The spec of a location entry's `size_scale`, the coefficient of the log of its size: above 0, by default 1"""

    def parse(self, value: Any, where: str) -> float:
        scale = 1.0 if value is None else check_number(value, where)
        if scale <= 0:
            raise ValueError(f"{where}: must be above 0")
        return scale


class Segments:
    """The spec of a location entry's `segments`: other terms for the choosers of some segments

    `by` is income_band (1 to the number of bands), person_type (a name of the settings), car_sufficiency (0 no car,
    1 fewer cars than adults, 2 at least one per adult) or an integer column of the persons or households table, whose
    codes are the segments; `values` maps a segment to its `distance`, `time` and `same_district` terms, which replace
    those of the entry for its choosers. Parsed: {"by": ..., "values": {segment: {key: term}}}, with only the keys a
    segment gives.
    """

    BY = BY

    def __init__(self, terms: dict[str, Term | type], segments: dict[str, tuple]):
        self.terms, self.segments = terms, segments

    def parse(self, value: Any, where: str) -> dict:
        value = check_mapping(value, where, ("by", "values"))
        if not value.get("values"):
            return {"by": None, "values": {}}
        by = value.get("by")
        if not isinstance(by, str):
            raise ValueError(f"{where}.by: expected one of {', '.join(self.BY)} or a population column, got {by!r}")
        allowed = self.segments.get(by)  # None: the codes of a population column
        values = check_mapping(value.get("values"), f"{where}.values")
        out = {}
        for segment, entry in values.items():
            if allowed is None:
                segment = check_number(segment, f"{where}.values: a code of the population column {by!r}", int)
            elif segment not in allowed:
                expected = ", ".join(map(str, allowed))
                raise ValueError(f"{where}.values: unknown {by} {segment!r}; expected one of {expected}")
            entry = check_mapping(entry, _sub(f"{where}.values", segment), tuple(self.terms))
            out[segment] = {k: _fill(v, self.terms[k], _sub(f"{where}.values.{segment}", k)) for k, v in entry.items()}
        return {"by": by, "values": out}


class DistrictPairs:
    """The spec of a location entry's `district_pairs`: a list of {from, to, value}, the utility of a zone of district
    `to` for a chooser of district `from`. Parsed: a tuple of (from, to, value).
    """

    def parse(self, value: Any, where: str) -> tuple[tuple[int, int, float], ...]:
        keys = {"from": int, "to": int, "value": float}
        pairs = []
        for i, pair in enumerate(check_list([] if value is None else value, where)):
            pair = check_mapping(pair, _sub(where, i), keys, keys)
            pairs.append(tuple(check_number(pair[k], _sub(_sub(where, i), k), kind) for k, kind in keys.items()))
        return tuple(pairs)


def _merge_purpose(section: dict, purpose: str) -> dict:
    """The `all` entry with the purpose's on top, key by key, one level deep"""
    entry = dict(section.get("all") or {})
    for key, new in (section.get(purpose) or {}).items():
        old = entry.get(key)
        whole = ("form",) if key == "segments" else ("form", "by")
        mergeable = isinstance(old, dict) and isinstance(new, dict) and not any(k in old or k in new for k in whole)
        entry[key] = old | new if mergeable else new  # a functional form or `by` replaces the term as a whole
    return entry


def _by_columns(node: Any) -> Iterator[str]:
    """The population columns that the `by` terms under `node` of the parsed coefficients read"""
    if not isinstance(node, dict):
        return
    if node.get("form") == "by":
        if node["by"] not in BY:
            yield node["by"]
    else:
        for value in node.values():
            yield from _by_columns(value)


def _named(own: Iterable[str], known: Iterable[str]) -> tuple[str, ...]:
    """The names that coefficient entries may have: the known ones, ignored where the model lacks them, and its own"""
    known = tuple(known)
    return (*known, *(name for name in own if name not in known))


def _by_purpose(
    value: Any,
    spec: dict | tuple,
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


def _check_size(size: dict[str, float] | None, where: str, form: str = "log_sum") -> None:
    if form == "separate":  # coefficients of either sign
        if not size:
            raise ValueError(f"{where}: a size term needs a column")
    elif not size or min(size.values()) < 0 or max(size.values()) == 0:
        raise ValueError(f"{where}: a size term needs non-negative coefficients, at least one of them positive")


def _check_districts(settings: Settings, landuse: LandUse, where: str, entry: dict) -> None:
    """The district terms of a location entry need `districts`, and ids of its column"""
    pairs = entry["district_pairs"]
    if not pairs and not any(own.get("same_district") for own in (entry, *entry["segments"]["values"].values())):
        return
    if settings.districts is None:
        raise ValueError(f"{where}: same_district and district_pairs need districts in {settings.file}")
    ids = set(landuse.column(settings.districts).tolist())
    for district in (d for pair in pairs for d in pair[:2]):
        if district not in ids:
            raise ValueError(f"{where}.district_pairs: no zone of district {district} in column {settings.districts!r}")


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


def load_settings(path: str | Path, extra: dict | None = None) -> Settings:
    """Read and validate a settings file

    Parameters
    ----------
    path : str or Path
        The YAML settings file; relative paths in it resolve from its folder.
    extra : dict, optional
        Top-level keys that take the place of the file's.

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
    optional = ("nests", "transit_periods", "transit_groups", "long_term_decisions", "logsum_memory", "districts")
    optional += ("accessibility",)
    raw = _read_yaml(path) if extra is None else _read_yaml(path) | extra
    cfg = check_mapping(raw, file, (*top, *optional), top)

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

    def landuse_sources(value: Any) -> tuple[Source, ...]:
        sources = []
        for item in value if isinstance(value, list) else [value]:
            if isinstance(item, dict):
                entry = section(item, "inputs.landuse", ("database", "table"))
                if not isinstance(entry["table"], str):
                    raise ValueError(f"{file}: inputs.landuse: table: expected a name, got {entry['table']!r}")
                sources.append(Source(file_path(entry["database"], "inputs.landuse: database"), entry["table"]))
            else:
                sources.append(Source(file_path(item, "inputs.landuse")))
        if not sources:
            raise ValueError(f"{file}: inputs.landuse: expected a file, a database table or a list of them")
        return tuple(sources)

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
    skims = section(cfg["skims"], "skims", skim_keys, ("fare", "intrazonal_ratio", *PARKING_KEYS))
    if skims.get("parking_cap_column") and not skims.get("parking_rate_column"):
        raise ValueError(f"{file}: skims.parking_cap_column: a cap needs skims.parking_rate_column")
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

    # The modes and nests, on the transit skim groups of transit_groups, or on one group
    groups = {"transit": {}}
    if "transit_groups" in cfg:
        where = f"{file}: transit_groups"
        groups = check_mapping(cfg["transit_groups"], where)
        if not groups or not all(isinstance(name, str) and name for name in groups):
            raise ValueError(f"{where}: expected the transit groups, by name")
        groups = {name: check_mapping(group, f"{where}.{name}", ("fare",)) for name, group in groups.items()}
    table = load_modes(cfg["modes"], cfg.get("nests"), file, tuple(groups), los_params)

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
            _load_fare(group["fare"], f"{file}: transit_groups.{name}.fare", folder, person_types)
            if "fare" in group
            else shared
            for name, group in groups.items()
        ],
        person_types,
    )
    if not transit:  # the fares then change nothing: one set of logsums
        fares, fare_class, fare_tables = fares[:1], np.zeros_like(fare_class), ((None,) * len(groups),)

    day_start = number(cfg["day_start"], "day_start", int)
    period_keys = ("name", "start")
    if isinstance(cfg["periods"], dict):
        entry = section(cfg["periods"], "periods", ("database", "table"))
        entries = _database_periods(file_path(entry["database"], "periods: database"), entry["table"], file)
    else:
        entries = names(cfg["periods"], "periods")
    entries = [section(entry, "periods", period_keys, ("transit_period",)) for entry in entries]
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
    for entry, start, end, service in zip(entries, starts, [*starts[1:], day_start], services, strict=True):
        if service not in transit_periods:
            raise ValueError(f"{file}: periods: unknown transit_period {service!r}")
        periods.append(Period(entry["name"], start, end, service))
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

    accessibility = {}
    for name, entry in check_mapping(cfg.get("accessibility"), f"{file}: accessibility").items():
        where = f"accessibility.{name}"
        if not isinstance(name, str):
            raise ValueError(f"{file}: accessibility: expected a measure named with text, got {name!r}")
        if isinstance(entry, dict) and "logsum" in entry:
            entry = section(entry, where, ("logsum",), ("car_sufficiency",))
            purpose = entry["logsum"]
            if purpose not in usual or usual[purpose] is not None:
                raise ValueError(
                    f"{file}: {where}.logsum: expected a purpose without a usual location, got {purpose!r}"
                )
            sufficiency = number(entry.get("car_sufficiency", 2), f"{where}.car_sufficiency", int)
            if not 0 <= sufficiency < terms.N_SEGMENTS:
                raise ValueError(f"{file}: {where}.car_sufficiency: expected 0, 1 or 2")
            accessibility[name] = Measure(purpose=purpose, car_sufficiency=sufficiency)
        else:
            entry = section(entry, where, ("column", "minutes", "mode"), ("period",))
            if entry["mode"] not in MEASURE_MODES:
                raise ValueError(f"{file}: {where}.mode: expected one of {', '.join(MEASURE_MODES)}")
            if "period" in entry and entry["mode"] in ("walk", "bike"):
                raise ValueError(f"{file}: {where}.period: the walk and bike skims have no periods")
            period = entry.get("period", skims["reference_period"])
            if period not in period_names:
                raise ValueError(f"{file}: {where}.period: unknown period {period!r}")
            minutes = number(entry["minutes"], f"{where}.minutes")
            if minutes <= 0:
                raise ValueError(f"{file}: {where}.minutes: must be positive")
            accessibility[name] = Measure(entry["column"], minutes, entry["mode"], period)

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
        landuse_sources=landuse_sources(inputs["landuse"]),
        households_path=file_path(inputs["households"], "inputs.households"),
        persons_path=file_path(inputs["persons"], "inputs.persons"),
        centroids_path=file_path(inputs["centroids"], "inputs.centroids") if inputs.get("centroids") else None,
        coefficients_folder=file_path(cfg["coefficients"], "coefficients"),
        long_term_paths=long_term,
        day_start=day_start,
        periods=tuple(periods),
        transit_periods=transit_periods,
        transit_groups=tuple(groups),
        purposes=tuple(purposes),
        usual_location=tuple(usual.values()),
        driving_age=number(population["driving_age"], "population.driving_age", int),
        sectors=tuple(names(population["sectors"], "population.sectors")),
        school_levels=school_levels,
        person_types=person_types,
        income_bands=income_bands,
        reference_period=skims["reference_period"],
        intrazonal_ratio=intrazonal_ratio,
        parking_cost_column=skims["parking_cost_column"],
        **{key: skims.get(key) for key in PARKING_KEYS},
        districts=cfg.get("districts"),
        accessibility=accessibility,
        _max_tours=np.array(max_tours, np.int8),
        _purpose_codes=np.array(list(codes.values()), np.int64),
        _accessibility_purpose=list(purposes).index("shopping") if "shopping" in purposes else -1,
        _mode_table=table,
        _person_type_rules=type_rules,
        _person_type_column=type_column,
        _population_columns=population_columns,
        _reference_index=period_names.index(skims["reference_period"]),
        _los_params=los_params,
        _fares=fares,
        _fare_class=fare_class,
        _fare_tables=fare_tables,
        _hour_period=np.repeat(np.arange(len(periods), dtype=np.int8), lengths),
        _pairs=np.column_stack(np.triu_indices(len(periods))).astype(np.int8),
        _transit_period_of=np.array([transit_periods.index(period.transit_period) for period in periods], np.int32),
    )


def _database_periods(path: Path, table: str, file: str) -> list[dict]:
    """The periods of a table such as the periods table of an AequilibraE project, as the entries of `periods`

    Its rows in `period_id` order, but for one that covers the whole day: `period_start` and `period_end` in seconds
    from midnight, the name from `name`, or else `period_description`, and `transit_period`, an optional column.
    """
    where = f"{path.name}:{table}"
    if not path.is_file():
        raise ValueError(f"{where}: no file {path} (periods)")
    rows = _read_database(path, table, where)
    name = "name" if "name" in rows else "period_description"
    for column in ("period_id", "period_start", "period_end", name):
        if column not in rows:
            raise ValueError(f"{where}: missing column {column!r}, which the periods of {file} read")
    rows = rows.sort_values("period_id")
    rows = rows[~((rows["period_start"] == 0) & (rows["period_end"] == 24 * 3600))]
    starts, ends = rows["period_start"].to_numpy(), rows["period_end"].to_numpy()
    if (starts % 3600).any() or (ends % 3600).any() or not np.array_equal(ends % 86400, np.roll(starts, -1) % 86400):
        raise ValueError(f"{where}: periods must start and end on whole hours, each where the one before it ends")
    columns = [column for column in (name, "transit_period") if column in rows]
    entries = rows[columns].rename(columns={name: "name"}).to_dict("records")
    return [entry | {"start": int(start) // 3600 % 24} for entry, start in zip(entries, starts, strict=True)]


def load_zone_fares(settings: Settings, landuse: LandUse, stations: Stations) -> ZoneFares | None:
    """The fare zones of the zones and stations, `fare_zone` in their tables, and the fares between them

    None when the settings give no fares between fare zones.
    """
    tables = settings._fare_tables
    if all(table is None for of_class in tables for table in of_class):
        return None
    found = []
    centroids = settings.centroids_path.name if settings.centroids_path else "centroids"
    for name, key, ids, values in (
        (landuse.origin.get("fare_zone", "land use"), "zone_id", landuse.zone_ids, landuse.columns.get("fare_zone")),
        (centroids, "centroid_id", stations.centroid_id, stations.fare_zone),
    ):
        values = np.full(len(ids), np.nan) if values is None else values
        bad = ids[~np.isfinite(values) | (values != np.round(values))]
        if bad.size:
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


def load_coefficients(
    settings: Settings,
    landuse: LandUse,
    population: bool = True,
    out_of_home: bool = True,
    frames: tuple | None = None,
) -> Coefficients:
    """Read and validate the coefficient files

    Parameters
    ----------
    settings : Settings
        Gives the coefficients folder, the purposes, sectors and school levels, and the household and person tables.
    landuse : LandUse
        Must have every land-use column that the settings and coefficient files name.
    population : bool, default True
        Check that the household and person columns that the files name are complete numbers, which reads those tables.
    out_of_home : bool, default True
        Read out_of_home.yml.
    frames : tuple of (pandas.DataFrame, pandas.DataFrame), optional
        The households and persons to check, in place of the files of the settings.

    Returns
    -------
    Coefficients
        Entries of the known purposes and person types that the settings leave out are checked and ignored.
    """
    needed = [("skims.parking_cost_column", settings.parking_cost_column)]
    needed += [("population.sectors", f"emp_{sector}") for sector in settings.sectors]
    needed += [("population.school_levels", f"enrol_{level}") for level in settings.school_levels]
    parking = {key: column for key in PARKING_KEYS if (column := getattr(settings, key))}
    needed += [(f"skims.{key}", column) for key, column in parking.items()]
    if settings.districts is not None:
        needed.append(("districts", settings.districts))
    for name, measure in settings.accessibility.items():
        if name in landuse.columns:
            raise ValueError(f"{settings.file}: accessibility.{name}: land use has a column of this name")
        if measure.column:
            needed.append((f"accessibility.{name}.column", measure.column))
    for key, column in needed:
        if column not in landuse.columns:
            raise ValueError(f"{settings.file}: {key}: land use has no numeric column {column!r}")
    for key, column in parking.items():
        values = landuse.column(column)
        most, bounds = (1.0, "from 0 to 1") if key == "free_parking_column" else (np.inf, "0 or more")
        bad = landuse.zone_ids[(values < 0) | (values > most)]
        if bad.size:
            where = f"{landuse.origin.get(column, 'land use')}: column {column!r} (skims.{key})"
            raise ValueError(f"{where} must be {bounds}, got otherwise at zone_id {bad[0]}")

    folder = settings.coefficients_folder
    if not folder.is_dir():
        raise ValueError(f"{settings.file}: coefficients: no folder {folder}")
    columns = (tuple(landuse.columns), float, "numeric land-use column")
    named = (None, float, "column")
    impedance = tuple(form for form in FORMS if form != "categories")
    segments = {
        "income_band": tuple(range(1, len(settings.income_bands) + 2)),
        "person_type": settings.person_types,
        "car_sufficiency": tuple(range(terms.N_SEGMENTS)),
    }
    # The zone columns at the home zone, and those of the location choices, which the logsum measures would loop into
    logsum_measures = [name for name, measure in settings.accessibility.items() if measure.purpose is not None]
    home_names = (*landuse.columns, *settings.accessibility)
    home_what = "numeric land-use column or accessibility measure"
    location_names = tuple(name for name in home_names if name not in logsum_measures)

    # Of each `by` of BY, the data code of each of its codes
    by = {
        "income_band": {band: band - 1 for band in segments["income_band"]},
        "person_type": {name: i for i, name in enumerate(settings.person_types)},
        "car_sufficiency": {cars: cars for cars in segments["car_sufficiency"]},
    }
    impedances = {
        "distance": Term(forms=impedance, default="linear_log", by=by),
        "time": Term(forms=impedance, by=by),
    }
    location = {
        "size_form": SizeForm(),
        "size_scale": SizeScale(),
        "logsum": float,
        **impedances,
        "intrazonal": float,
        "same_district": float,
        "district_pairs": DistrictPairs(),
        "segments": Segments(impedances | {"same_district": float}, segments),
    }
    shadow = {"max_iterations": int, "tolerance": float, "damping": float}

    def location_file(file: str, spec: dict) -> dict:
        if (folder / file).is_file() or any(settings.usual_location):
            raw = check_mapping(_read_yaml(folder / file), file)
        else:  # no usual locations, as of visitors
            raw = {"shadow_pricing": dict.fromkeys(shadow, 0)}
        where = f"{file}: shadow_pricing"
        pricing = dict(check_mapping(raw.get("shadow_pricing"), where, ("method", *shadow), required=shadow))
        method = pricing.pop("method", "prices")
        if method not in ("prices", "cap"):
            raise ValueError(f"{where}.method: expected prices or cap, got {method!r}")
        filled = _fill(raw | {"shadow_pricing": pricing}, spec | {"shadow_pricing": shadow}, file)
        filled["shadow_pricing"]["method"] = method
        return filled

    before_cars = {name: by[name] for name in ("income_band", "person_type")}  # cars are chosen after
    wfh = {
        "constant": float,
        "part_time": float,
        "income_100k": Term(by=before_cars),
        # forms defined at negative logsums
        "commute_logsum": Term(forms=("linear", "spline", "bands"), by=before_cars),
        "sector": dict.fromkeys(settings.sectors, float),
        "person_columns": (None, Term(by=before_cars), "column"),
        "zone_columns": (home_names, Term(by=before_cars), home_what),
    }
    wfh["hybrid"] = (None, wfh | {"commute_probability": float}, "tier")
    zonal = (location_names, Term(), home_what)
    commute = location | {"sector_size": (settings.sectors, columns, "sector"), "zone_columns": zonal}
    work = location_file("work_location.yml", {"work_from_home": wfh, "commute": commute})
    for name, tier in work["work_from_home"]["hybrid"].items():
        where = f"work_location.yml: work_from_home.hybrid.{name}"
        if name == "home":
            raise ValueError(f"{where}: the name home is taken by working from home full time")
        if not 0 < tier["commute_probability"] < 1:
            raise ValueError(f"{where}.commute_probability: must be between 0 and 1")
    for sector in settings.sectors:
        size, where = work["commute"]["sector_size"].get(sector), f"work_location.yml: commute.sector_size.{sector}"
        _check_size(size, where, work["commute"]["size_form"])

    levels = (settings.school_levels, {"size": columns} | location | {"zone_columns": zonal}, "school level")
    school = location_file("school_location.yml", {"levels": levels})
    for level in settings.school_levels:
        entry = school["levels"].get(level, {})
        _check_size(entry.get("size"), f"school_location.yml: levels.{level}.size", entry.get("size_form"))

    of_household = {"income_band": by["income_band"]}
    by_cars, logsum_forms = Term(width=4, by=of_household), ("linear", "spline", "bands")  # which may be negative
    of_cars = Term(4, forms=logsum_forms, by=of_household)
    accessibility = dict.fromkeys(("work_accessibility", "shopping_accessibility"), of_cars)
    car_spec = {
        "terms": dict.fromkeys(CAR_TERMS, by_cars) | {"constant": 4, "log_income": of_cars} | accessibility,
        "household_columns": (None, by_cars, "column"),
        "zone_columns": (home_names, by_cars, home_what),
    }
    car = _fill(_read_yaml(folder / "car_ownership.yml"), car_spec, "car_ownership.yml")

    purposes = _named(settings.purposes, keys.PURPOSES)
    frequency_spec = {
        "constant": 0,
        "person_type": dict.fromkeys(_named(settings.person_types, terms.PERSON_TYPES), float),
        "accessibility": Term(forms=logsum_forms, by=by),
        "tours_so_far": Term(by=by),
        "log_income": float,
        "income": Term(by=by),
        "person_columns": (None, Term(by=by), "column"),
        "household_columns": (None, Term(by=by), "column"),
        "zone_columns": (home_names, Term(by=by), home_what),
    }
    file = "tour_frequency.yml"
    frequency = _by_purpose(_read_yaml(folder / file), frequency_spec, settings.purposes, file, purposes)
    for entry in frequency.values():  # without the known types that the model doesn't have
        entry["person_type"] = {name: entry["person_type"][name] for name in settings.person_types}

    file = "tour_destination.yml"
    usual = dict(zip(settings.purposes, settings.usual_location, strict=True))
    destination = _by_purpose(
        _read_yaml(folder / file),
        {"size": columns} | location | {"zone_columns": zonal, "zone_constants": (None, float, "zone")},
        [p for p in settings.purposes if usual[p] is None],
        file,
        [p for p in purposes if usual.get(p, USUAL_LOCATIONS.get(p)) is None],
    )
    zone_ids = set(landuse.zone_ids.tolist())
    for purpose, entry in destination.items():
        _check_size(entry["size"], f"{file}: {purpose}.size", entry["size_form"])
        for zone in entry["zone_constants"]:
            if zone not in zone_ids:
                raise ValueError(f"{file}: {purpose}.zone_constants: unknown zone id {zone!r}")

    choices = [("work_location.yml: commute", work["commute"])]
    choices += [(f"school_location.yml: levels.{level}", entry) for level, entry in school["levels"].items()]
    choices += [(f"{file}: {purpose}", entry) for purpose, entry in destination.items()]
    for where, entry in choices:
        if entry["size_form"] == "separate" and entry["size_scale"] != 1:
            raise ValueError(f"{where}.size_scale: size_form separate has no log of a sum to scale")
        _check_districts(settings, landuse, where, entry)

    departure = _load_departure_mode(settings, landuse, by)
    stops = _load_stops(settings, columns, (home_names, home_what), by)
    away = _load_out_of_home(settings, columns, (home_names, home_what), by, stops) if out_of_home else {}
    out_numbers = list(away["number"].values()) if away else []

    at_home = [("car_ownership.yml", car), *(("tour_frequency.yml", entry) for entry in frequency.values())]
    at_home += [("work_location.yml", tier) for tier in wfh_tiers(work["work_from_home"]).values()]
    stop_terms = [*stops["frequency"].values(), *stops["number"].values()]
    at_home += [("stops.yml", entry) for entry in stop_terms]
    at_home += [("out_of_home.yml", entry) for entry in out_numbers]
    for where, entry in at_home:
        for name, term in entry["zone_columns"].items():
            if name in logsum_measures and any(part["form"] not in logsum_forms for _, part in parts(term)):
                expected = ", ".join(logsum_forms)
                raise ValueError(
                    f"{where}: zone_columns.{name}: a logsum may be negative: expected a form of {expected}"
                )
    person, household, either = ("person",), ("household",), ("person", "household")
    named: list[tuple[str, tuple[str, ...], str]] = []  # population columns: file, tables, name
    for tier in wfh_tiers(work["work_from_home"]).values():
        named += [("work_location.yml", either, name) for name in tier["person_columns"]]
    named += [("car_ownership.yml", household, name) for name in car["household_columns"]]
    for entry in frequency.values():
        named += [("tour_frequency.yml", person, name) for name in entry["person_columns"]]
        own = [name for name in entry["household_columns"] if name != "car_sufficiency"]  # which frequency derives
        named += [("tour_frequency.yml", household, name) for name in own]
    for columns_of_mode in departure.person_columns.values():
        named += [("departure_mode.yml", either, name) for name in columns_of_mode]
    for entry in stop_terms:
        named += [("stops.yml", person, name) for name in entry["person_columns"]]
        named += [("stops.yml", household, name) for name in entry["household_columns"]]
    for entry in out_numbers:
        named += [("out_of_home.yml", either, name) for name in entry["person_columns"]]
    by_column: list[tuple[str, tuple[str, ...], str]] = [
        (f"{where}.segments.by", either, by)
        for where, entry in choices
        if (by := entry["segments"]["by"]) and by not in Segments.BY
    ]
    if departure.segment_by not in (None, "income_band", "car_sufficiency"):
        by_column.append(("departure_mode.yml: segment_departure.by", either, departure.segment_by))
    mode_columns = {"person_columns": departure.person_columns, "zone_columns": departure.zone_columns}
    for file, tables, node in (
        ("work_location.yml", either, work),
        ("school_location.yml", either, school),
        ("car_ownership.yml", household, car),
        ("tour_frequency.yml", either, frequency),
        ("tour_destination.yml", either, destination),
        ("departure_mode.yml", either, mode_columns),
        ("stops.yml", either, stops),
        ("out_of_home.yml", either, away["number"] if away else {}),
    ):
        by_column += [(f"{file}: by", tables, name) for name in dict.fromkeys(_by_columns(node))]
    if population:
        households, persons = frames or (settings.households_path, settings.persons_path)
        check_columns(households, persons, named, settings._population_columns, integers=by_column)

    return Coefficients(
        departure_mode=departure,
        work_location=work,
        school_location=school,
        car_ownership=car,
        tour_frequency=frequency,
        tour_destination=destination,
        stops=stops,
        out_of_home=away,
    )


def _load_stops(settings: Settings, columns: tuple, home: tuple[tuple[str, ...], str], by: dict) -> dict:
    file = "stops.yml"
    sections = ("max_per_leg", "frequency", "number", "purpose", "location")
    raw = check_mapping(_read_yaml(settings.coefficients_folder / file), file, sections)
    named = _named(settings.purposes, keys.PURPOSES)
    most = check_number(raw.get("max_per_leg", 1), f"{file}: max_per_leg", int)
    if not 1 <= most <= len(STOP_NAMES[0]):
        raise ValueError(f"{file}: max_per_leg: expected 1 to {len(STOP_NAMES[0])}, got {most}")

    def stop_spec(width: int, longer: bool = False) -> dict:  # a coefficient per alternative
        term = Term(width=width, by=by, longer=longer)
        numbers = FirstOf(width) if longer else width
        return {
            "constant": numbers,
            "duration": term,
            "transit": numbers,
            "active": numbers,
            "return_hour": term,
            "distance": term,
            "person_columns": (None, term, "column"),
            "household_columns": (None, term, "column"),
            "zone_columns": (home[0], term, home[1]),
        }

    # Which legs have a stop, and how many a leg that has one has
    frequency = _by_purpose(raw.get("frequency"), stop_spec(4), settings.purposes, f"{file}: frequency", named)
    number_spec = stop_spec(most, longer=True) | {"return_leg": FirstOf(most)}  # max_per_leg can change under them
    number = _by_purpose(raw.get("number"), number_spec, settings.purposes, f"{file}: number", named)

    stops = (named, float, "purpose")
    legs = (named, {"outbound": stops, "return": stops}, "purpose")
    table = _fill(raw.get("purpose"), legs, f"{file}: purpose")
    impedance = Term(forms=tuple(form for form in FORMS if form != "categories"))
    location_spec = {
        "impedance": dict.fromkeys(("car", "transit", "walk", "bike"), impedance),
        "size": (named, columns, "purpose"),
    }
    location = _fill(raw.get("location"), location_spec, f"{file}: location")
    for mode, term in location["impedance"].items():
        if term["form"] in ("linear", "log", "box_cox") and term["value"] > 0:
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
            total = math.fsum(weights.values()) or 1.0  # 0: the leg has no stops; fsum, as calibration writes them
            purposes[tour][leg] = {p: w / total for p, w in weights.items()}
            for stop in (p for p, w in weights.items() if w > 0):
                _check_size(location["size"].get(stop), f"{file}: location.size.{stop}")
    return {"max_per_leg": most, "frequency": frequency, "number": number, "purpose": purposes, "location": location}


def usual_purposes(settings: Settings) -> list[str]:
    """The purposes with a usual location: the anchors of out_of_home.yml without `anchors`"""
    return [name for name, usual in zip(settings.purposes, settings.usual_location, strict=True) if usual]


# out_of_home.yml, empty without the file or with `max_per_tour: 0`. `allowed` is bool (anchor tour's mode, mode),
# `constant` float64 (purposes, modes), and `departure` by anchor purpose float64[24] by clock hour
def _load_out_of_home(
    settings: Settings, columns: tuple, home: tuple[tuple[str, ...], str], by: dict, stops: dict
) -> dict:
    file = "out_of_home.yml"
    path = settings.coefficients_folder / file
    if not path.is_file():
        return {}
    sections = ("anchors", "max_per_tour", "number", "purpose", "destination", "departure", "duration", "mode")
    raw = check_mapping(_read_yaml(path), file, sections, ("max_per_tour",))
    most = check_number(raw["max_per_tour"], f"{file}: max_per_tour", int)
    if most == 0:
        return {}
    purposes, named = settings.purposes, _named(settings.purposes, keys.PURPOSES)
    anchors = check_list(raw.get("anchors", usual_purposes(settings)), f"{file}: anchors")
    for name in anchors:
        if name not in named:
            raise ValueError(f"{file}: anchors: unknown purpose {name!r}; expected one of {', '.join(named)}")
    anchors = [name for name in purposes if name in anchors]  # without the known purposes that the model lacks
    if not anchors:
        raise ValueError(f"{file}: anchors: the model has none of these purposes")
    tours = int(sum(settings._max_tours[purposes.index(name)] for name in anchors))
    if most < 0 or most * tours > OUT_OF_HOME_MOST:
        raise ValueError(
            f"{file}: max_per_tour: expected 0 to {OUT_OF_HOME_MOST // tours}, as a person has at most "
            f"{OUT_OF_HOME_MOST} out-of-home tours and {tours} anchor tours (max_tours of {settings.file})"
        )

    modes, table = settings._mode_table.names, settings._mode_table
    term = Term(width=most, by=by)
    number_spec = {
        "constant": most,
        "stay_hours": term,
        "by_mode": (modes, most, "mode"),
        "person_columns": (None, term, "column"),
        "zone_columns": (home[0], term, home[1]),
    }
    number = _by_purpose(raw.get("number"), number_spec, anchors, f"{file}: number", named)
    for anchor in anchors:  # without them, every number of tours would be as likely as none
        if "constant" not in _merge_purpose(raw.get("number") or {}, anchor):
            raise ValueError(f"{file}: number.{anchor}.constant: missing; give it there or under number.all")

    given = _by_purpose(raw.get("purpose"), (named, float, "purpose"), anchors, f"{file}: purpose", named)
    weights = {}
    for anchor, entry in given.items():
        own = {p: w for p, w in entry.items() if p in purposes}
        total = math.fsum(own.values())  # as calibration writes them
        if not own or min(own.values()) < 0 or total <= 0:
            raise ValueError(f"{file}: purpose.{anchor}: needs weights, none negative and at least one positive")
        weights[anchor] = {p: w / total for p, w in own.items()}

    distance = Term(forms=tuple(form for form in FORMS if form != "categories"))
    spec = {"distance": distance, "same_zone": float, "size": columns}
    destination = _by_purpose(raw.get("destination"), spec, purposes, f"{file}: destination", named, optional=True)
    for purpose, entry in destination.items():
        entry["size"] = entry["size"] or stops["location"]["size"].get(purpose, {})
        if any(own.get(purpose) for own in weights.values()):
            where = f"{file}: destination.{purpose}.size"
            if not entry["size"]:
                raise ValueError(f"{where}: stops.yml has no size terms of {purpose} to take, so give them here")
            _check_size(entry["size"], where)

    def by_anchor(name: str) -> dict:  # the `all` entry and each anchor purpose's
        return check_mapping(raw.get(name), f"{file}: {name}", ("all", *named), what="purpose")

    given = {}  # every entry, checked, those of purposes that aren't anchors too
    for key, entry in by_anchor("departure").items():
        where = f"{file}: departure.{key}"
        hours = given[key] = {}
        for hour, value in check_mapping(entry, where).items():
            if hour not in range(terms.HOURS):
                raise ValueError(f"{where}: unknown clock hour {hour!r}; expected 0 to {terms.HOURS - 1}")
            hours[int(hour)] = check_number(value, f"{where}.{hour}")
    departure = {}
    for anchor in anchors:
        hours = departure[anchor] = np.zeros(terms.HOURS)
        for hour, value in (given.get("all", {}) | given.get(anchor, {})).items():
            hours[hour] = value
    section = by_anchor("duration")
    given = {k: _fill(v, OUT_OF_HOME_DURATIONS, f"{file}: duration.{k}") for k, v in section.items()}
    none = [0.0] * OUT_OF_HOME_DURATIONS
    duration = {anchor: list(given.get(anchor, given.get("all", none))) for anchor in anchors}

    mode = check_mapping(raw.get("mode"), f"{file}: mode", ("allowed", "constant", "time", "cost"), ("allowed",))
    where = f"{file}: mode.allowed"
    lists = check_mapping(mode["allowed"], where, (*modes, "other"), what="mode")
    allowed = np.zeros((len(modes), len(modes)), bool)
    for m, name in enumerate(modes):
        key = name if name in lists else "other"
        if key not in lists:
            raise ValueError(f"{where}: no modes for anchor tours by {name}: list it or give `other`")
        for chosen in check_list(lists[key], f"{where}.{key}"):
            if chosen not in modes:
                raise ValueError(f"{where}.{key}: unknown mode {chosen!r}; expected one of {', '.join(modes)}")
            if table.stations[modes.index(chosen)]:
                raise ValueError(f"{where}.{key}: {chosen} has station access, which starts at home")
            allowed[m, modes.index(chosen)] = True
    constant = np.zeros((len(purposes), len(modes)))
    where = f"{file}: mode.constant"
    for name, value in check_mapping(mode.get("constant"), where, modes, what="mode").items():
        at, m = _sub(where, name), modes.index(name)
        if not isinstance(value, dict):
            constant[:, m] = check_number(value, at)
            continue
        value = check_mapping(value, at, ("all", *named), what="purpose")
        constant[:, m] = check_number(value.get("all", 0.0), f"{at}.all")
        for r, purpose in enumerate(purposes):
            if purpose in value:
                constant[r, m] = check_number(value[purpose], f"{at}.{purpose}")

    return {
        "anchors": tuple(anchors),
        "max_per_tour": most,
        "number": number,
        "purpose": weights,
        "destination": destination,
        "departure": departure,
        "duration": duration,
        "allowed": allowed,
        "constant": constant,
        "time": check_number(mode.get("time", 0.0), f"{file}: mode.time"),
        "cost": check_number(mode.get("cost", 0.0), f"{file}: mode.cost"),
    }


def _load_departure_mode(settings: Settings, landuse: LandUse, by: dict) -> DepartureModeCoefficients:
    file = "departure_mode.yml"
    sections = ("nesting", "utility", "constants", "person_columns", "zone_columns", "distance", "departure")
    sections += ("person_type_departure", "segment_departure", "mode_departure", "shadow_pricing")
    raw = check_mapping(_read_yaml(settings.coefficients_folder / file), file, sections)
    purposes, named = settings.purposes, _named(settings.purposes, keys.PURPOSES)
    table = settings._mode_table
    modes, nests = table.names, table.nests  # those that the file may name

    def by_purpose(name: str, spec: dict, optional: bool = False) -> dict[str, dict]:
        return _by_purpose(raw.get(name), spec, purposes, f"{file}: {name}", named, optional=optional)

    scales = {"nest_scale": dict.fromkeys(nests, float), "time_scale": float, "lot_scale": float}
    nesting = by_purpose("nesting", scales)
    bands = len(settings.income_bands) + 1
    utility = by_purpose("utility", dict.fromkeys(terms.MODE_TERMS, float) | {"cost": [bands]})
    for purpose, entry in utility.items():
        where = f"{file}: utility.{purpose}"
        for elasticity, reference in (
            ("cost_income_elasticity", "income_reference"),
            ("cost_distance_elasticity", "cost_distance_reference"),
        ):
            if entry[elasticity] and entry[reference] <= 0:
                raise ValueError(f"{where}.{reference}: needs a value above 0 with {elasticity}")
        if entry["cost_distance_minimum"] < 0:
            raise ValueError(f"{where}.cost_distance_minimum: must not be negative")
        if entry["cost_distance_elasticity"] and not entry["cost_distance_minimum"]:
            if _merge_purpose(raw.get("utility") or {}, purpose).get("cost_distance_minimum") is not None:
                # a distance of 0 would be damped infinitely
                raise ValueError(f"{where}.cost_distance_minimum: must be above 0 with cost_distance_elasticity")
            entry["cost_distance_minimum"] = 1.0  # km
    # optional: no constants is a meaningful set, and calibration may write them for one purpose only
    constants = by_purpose("constants", dict.fromkeys(modes, terms.N_SEGMENTS), optional=True)
    departure = by_purpose("departure", dict.fromkeys(DEPARTURE_TERMS, terms.HOURS))
    person_spec = (modes, (None, Term(by=by), "column"), "mode")
    person_columns = _fill(raw.get("person_columns"), person_spec, f"{file}: person_columns")
    zone_spec = (modes, (tuple(landuse.columns), Term(by=by), "numeric land-use column"), "mode")
    zone_columns = _fill(raw.get("zone_columns"), zone_spec, f"{file}: zone_columns")
    of_km = Term(forms=("linear", "log", "linear_log", "box_cox", "spline", "bands"))
    distance = _fill(raw.get("distance"), (modes, of_km, "mode"), f"{file}: distance")
    where = f"{file}: shadow_pricing"
    pricing = LOT_PRICING | check_mapping(raw.get("shadow_pricing"), where, tuple(LOT_PRICING))
    pricing = {key: check_number(pricing[key], _sub(where, key), type(value)) for key, value in LOT_PRICING.items()}

    nest_scale = np.array([[nesting[p]["nest_scale"][nest] for nest in nests] for p in purposes])
    time_scale = np.array([nesting[p]["time_scale"] for p in purposes])
    lot_scale = np.array([nesting[p]["lot_scale"] for p in purposes])
    scale = np.column_stack([nest_scale, np.ones(len(purposes))])  # the table's nests, the root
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
    # the same in every band: one band in the kernels, unless the bands' incomes scale it
    if (cost == cost[:, :1]).all() and not any(utility[p]["cost_income_elasticity"] for p in purposes):
        cost = cost[:, :1].copy()
    first = [utility[p] | {"cost": utility[p]["cost"][0]} for p in purposes]  # with the cost of the first band
    # the destination logsums have these zone terms by logsum segment, which tells no other travellers apart
    segmented = ("car_sufficiency", "income_band") if cost.shape[1] > 1 else ("car_sufficiency",)
    for mode, named_terms in zone_columns.items():
        for column, term in named_terms.items():
            if term["form"] == "by" and term["by"] not in segmented:
                raise ValueError(
                    f"{file}: zone_columns.{mode}.{column}.by: expected {' or '.join(segmented)}, got {term['by']!r}; "
                    "income_band needs a cost by band or a cost_income_elasticity"
                )

    hourly = {term: np.array([departure[p][term] for p in purposes]) for term in DEPARTURE_TERMS}
    n_types = len(settings.person_types)
    by_type = {term: np.repeat(values[:, None, :], n_types, axis=1) for term, values in hourly.items()}
    by_mode = {term: np.zeros((len(purposes), len(modes), terms.HOURS)) for term in DEPARTURE_TERMS}
    person_types = _named(settings.person_types, terms.PERSON_TYPES)
    for key, column, names, known, into in (
        ("person_type_departure", "person_type", settings.person_types, person_types, by_type),
        ("mode_departure", "mode", modes, modes, by_mode),
    ):
        if name := raw.get(key):
            path, table = _read_shifts(settings, f"{file}: {key}", name)
            _add_shifts(path.name, table, settings, column, names, known, into)

    segment_by, segment_values = None, ()
    by_segment = {term: np.zeros((len(purposes), 1, terms.HOURS)) for term in DEPARTURE_TERMS}
    if spec := raw.get("segment_departure"):
        where = f"{file}: segment_departure"
        spec = check_mapping(spec, where, ("by", "file"), ("by", "file"))
        segment_by = spec["by"]
        if not isinstance(segment_by, str) or segment_by == "person_type":  # which has person_type_departure
            raise ValueError(f"{where}.by: expected income_band, car_sufficiency or a population column")
        path, table = _read_shifts(settings, f"{where}.file", spec["file"])
        if segment_by == "income_band":
            segment_values = tuple(range(1, len(settings.income_bands) + 2))
        elif segment_by == "car_sufficiency":
            segment_values = tuple(range(terms.N_SEGMENTS))
        else:  # the codes of a population column that the table gives
            codes = pd.to_numeric(table.get("segment", pd.Series(dtype=float)), errors="coerce")
            segment_values = tuple(int(code) for code in np.unique(codes[codes % 1 == 0]))
        most = 127 // n_types - 1  # the kernels hold a pair of person type and segment in an int8
        if len(segment_values) > most:
            raise ValueError(f"{where}: {path.name} has {len(segment_values)} segments, at most {most}")
        by_segment = {term: np.zeros((len(purposes), 1 + len(segment_values), terms.HOURS)) for term in DEPARTURE_TERMS}
        shifts = {term: values[:, 1:] for term, values in by_segment.items()}
        _add_shifts(path.name, table, settings, "segment", segment_values, segment_values, shifts)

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
        segment_by=segment_by,
        segment_values=segment_values,
        out_hour_seg=by_segment["out_hour"],
        ret_hour_seg=by_segment["ret_hour"],
        duration_seg=by_segment["duration"],
        out_hour_mode=by_mode["out_hour"],
        ret_hour_mode=by_mode["ret_hour"],
        duration_mode=by_mode["duration"],
        person_columns=person_columns,
        zone_columns=zone_columns,
        distance=distance,
        shadow_pricing=pricing,
    )


# The CSV table of shifts that the key `where` names, and its path
def _read_shifts(settings: Settings, where: str, name: object) -> tuple[Path, pd.DataFrame]:
    path = settings.coefficients_folder / name.replace("\\", "/") if isinstance(name, str) else None
    if path is None or not path.is_file():
        raise ValueError(f"{where}: no file {name!r}")
    try:
        return path, pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return path, pd.DataFrame()


# Add a CSV table of shifts to the hour terms of `into`, by term (purposes, names, 24). `column` is its column of
# the `names`; `known` the values that it may hold, those of rows that are ignored included
def _add_shifts(
    file: str,
    table: pd.DataFrame,
    settings: Settings,
    column: str,
    names: tuple,
    known: tuple,
    into: dict[str, np.ndarray],
) -> None:
    purposes = settings.purposes
    allowed = {
        "purpose": _named(purposes, keys.PURPOSES),
        column: known,
        "term": DEPARTURE_TERMS,
        "hour": range(terms.HOURS),
    }
    if set(table.columns) != {*allowed, "value"}:
        raise ValueError(f"{file}: expected the columns {', '.join(allowed)}, value")
    for name, values in allowed.items():
        bad = table[name][~table[name].isin(values)]
        if len(bad):
            raise ValueError(f"{file}: unknown {name} '{bad.iloc[0]}'")
    if table.duplicated(list(allowed)).any():
        raise ValueError(f"{file}: duplicated rows")
    if not np.isfinite(pd.to_numeric(table["value"], errors="coerce")).all():
        raise ValueError(f"{file}: value must be a finite number")
    for term, rows in table[table["purpose"].isin(purposes) & table[column].isin(names)].groupby("term"):
        index = (
            pd.Index(purposes).get_indexer(rows["purpose"]),
            pd.Index(names).get_indexer(rows[column]),
            rows["hour"].to_numpy(int),
        )
        into[str(term)][index] += rows["value"].to_numpy(float)
