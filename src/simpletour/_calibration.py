"""Calibration of a base year on fixed skims, behind `DemandModel.calibrate` and `DemandModel.write_coefficients`.

A target of a `by` or `districts` entry is of a `Group` of choosers, and moves what they alone have.

Shares of mode, departure hour, return hour and tour duration are expected values, from the tours' probabilities; those
of trips by mode and departure hour are the expected tours times the mean trips of the simulated ones. The other
measures are simulated; the keyed errors make them deterministic, so they serve as their own expectations.
"""

from __future__ import annotations

import copy
import dataclasses
import logging
import math
import shutil
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
import yaml

from simpletour import _forms
from simpletour import _terms as terms
from simpletour import _trips as trips
from simpletour._context import ModelContext
from simpletour._data.settings import (
    DEPARTURE_TERMS,
    Coefficients,
    DepartureModeCoefficients,
    DistrictPairs,
    Settings,
    _read_yaml,
    check_mapping,
    check_number,
    load_coefficients,
    wfh_tiers,
)
from simpletour._engine import _rng
from simpletour._steps import departure_mode, destination, frequency, long_term, out_of_home, stops, tours
from simpletour._steps.cars import N_CARS
from simpletour._steps.common import UNREACHABLE_KM, size_utility

MEASURES = (
    "tour_rates",
    "mode_shares",
    "tour_distances",
    "departure_hours",
    "return_hours",
    "tour_durations",
    "stop_rates",
    "stops_per_leg",
    "car_ownership",
    "work_from_home",
    "zone_arrivals",
    "trip_mode_shares",
    "trip_distances",
    "trip_departure_hours",
    "same_district_shares",
    "mode_departure_hours",
    "mode_return_hours",
    "trip_dest_purpose_shares",
    "mode_trip_distances",
    "out_of_home_rates",
    "out_of_home_purposes",
    "out_of_home_mode_shares",
    "out_of_home_distances",
    "out_of_home_hours",
    "district_pair_shares",
)
# Shares of the tours from a home district in another, whose category names the pair, `from->to`
PAIRS = "district_pair_shares"
# Of the out-of-home tours: those by the purpose of the anchor tour, and those by their own
OF_ANCHOR = ("out_of_home_rates", "out_of_home_purposes", "out_of_home_hours")
OUT_OF_HOME = (*OF_ANCHOR, "out_of_home_mode_shares", "out_of_home_distances")
# The measure of trips by the purpose of their destination, and what a trip home can have: that of the place left, or
# none, as it is left out
DEST_PURPOSES = "trip_dest_purpose_shares"
HOME_TRIPS = ("place_left", "left_out")
# The measures of trips whose section says whether they count those of out-of-home tours, `out_of_home`
TRIP_MEASURES = ("trip_mode_shares", "trip_distances", "trip_departure_hours", DEST_PURPOSES, "mode_trip_distances")
OUT_OF_HOME_TRIPS = ("counted", "left_out")
# Those of the hours of a purpose's tours of one mode, which move that mode's shifts
MODE_HOURS = ("mode_departure_hours", "mode_return_hours")
# Of alternatives that exclude each other
SHARES = ("mode_shares", "departure_hours", "return_hours", "tour_durations", "car_ownership", "work_from_home")
SHARES += ("trip_mode_shares", "trip_departure_hours", *MODE_HOURS, DEST_PURPOSES, "stops_per_leg")
SHARES += ("out_of_home_purposes", "out_of_home_mode_shares", "out_of_home_hours")
MODE_SHARES = ("mode_shares", "trip_mode_shares")
DISTANCES = ("tour_distances", "trip_distances")
# Of households or workers, or of the tours of a mode: the file names no purpose, and the report gives `all`
NOT_BY_PURPOSE = ("car_ownership", "work_from_home", "mode_trip_distances")
# Of one number a purpose or group, whose group the report names in its category, not in its purpose
SINGLE = ("tour_rates", *DISTANCES, "same_district_shares")
# Those by the segments of `segment_departure`, which move its shifts
SEGMENTED = ("departure_hours", "return_hours", "tour_durations", "trip_departure_hours")
DISTRICTS = ("tour_rates", "car_ownership", "work_from_home")  # those that may be by home district
# Those whose entries may be by the codes of a `by`
GROUPED = (*SINGLE, *SEGMENTED, *MODE_SHARES, "car_ownership", "work_from_home")
# The measures of trips, and those of tours of the same quantity, of which a purpose can't have targets too
OF_TOURS = {
    "trip_mode_shares": ("mode_shares",),
    "trip_distances": ("tour_distances",),
    "trip_departure_hours": ("departure_hours", "return_hours"),
}
# The measures from expected values, and their tables in ModelContext.expected_departure, which for those of hours and
# durations are also the names of the coefficients that they move
EXPECTED: dict[str, tuple[str, ...]] = {
    "mode_shares": ("mode",),
    "departure_hours": ("out_hour",),
    "return_hours": ("ret_hour",),
    "tour_durations": ("duration",),
    "trip_mode_shares": ("mode",),
    "trip_departure_hours": ("out_hour", "ret_hour"),
    "mode_departure_hours": ("out_hour_mode",),
    "mode_return_hours": ("ret_hour_mode",),
}
# The stop frequency alternatives [none, outbound, return, both] with a stop on each leg
STOP_ALTERNATIVES = {"outbound": (1, 3), "return": (2, 3)}
IMPEDANCES = ("distance", "time")  # the terms of the location choices in what their zones are away
MIN_REST = 0.005  # smallest share taken for the alternatives without a target
# Share that the targets of out-of-home hours and modes leave to the unlisted ones, unless those start with less, as
# the constants of targets that leave them nothing would all rise
REST_FLOOR = 0.025
MIN_SENSITIVITY = 0.05  # of a tour rate to its constants
# Sections by purpose that a file may leave out, and that then need an entry for every purpose or `all`
OPTIONAL_PURPOSE_SECTIONS = {("departure_mode.yml", "departure"), ("stops.yml", "frequency"), ("stops.yml", "number")}
MAX_STEP = 2.0  # largest step of one adjustment, in logs of the share, rate or odds
MIN_VALUE = 1e-6  # taken for a model value of zero, so that it can recover
MAX_CONSTANT = 10.0  # largest size of district terms and of out-of-home hour and mode constants that targets move

logger = logging.getLogger(__name__)


class Group(NamedTuple):
    """The choosers of a target of a `by` or `districts` entry"""

    purpose: str  # "all" for car ownership and work from home
    by: str  # income_band, person_type, car_sufficiency, a population column, or the land-use column of districts
    label: int | str  # their code as the targets give it: income bands from 1, person types by name
    district: bool = False  # by home district


def calibrate(
    ctx: ModelContext,
    targets_path: str | Path,
    max_iterations: int,
    tolerance: float,
    members: np.ndarray | None = None,
) -> pd.DataFrame:
    """`DemandModel.calibrate` on a context with skims and station candidates, whose coefficients it changes

    With `members`, the persons of each party of a visitor model, the measures and adjustments are of persons.
    """
    targets, zones, groups, home_trips, home_based = _read_targets(Path(targets_path), ctx)
    # The groups whose expected values are summed on their own, by `by` and code
    summed = {(g.by, g.label): g for i, g in groups.items() if targets["measure"][i] in EXPECTED}
    if ctx.fixed_long_term and (names := _long_term_targets(targets, ctx.settings)):
        where = f"{Path(targets_path).name}: {', '.join(names)}"
        raise ValueError(f"{where}: the long-term decisions are fixed, so these targets can't be calibrated")
    simulated = not ctx.fixed_long_term
    _rng.set_num_threads(ctx.settings.threads)
    given = {}  # by row of a pair, its purpose's location entries, each with its `district_pairs` before calibration
    for i in np.flatnonzero(targets["measure"] == PAIRS).tolist():
        purpose = targets["purpose"][i]
        usual = ctx.settings.usual_location[ctx.settings.purposes.index(purpose)]
        entries = _location_entries(ctx.coefficients, usual, purpose)
        given[i] = [(entry, entry["district_pairs"]) for entry in entries]
    history = []  # model values with the coefficients of each iteration
    exponent, side = np.full(len(targets), 2.0), np.zeros(len(targets))  # of distance steps; side of each target
    warned: set[int] = set()  # the targets that have been skipped, as out of reach
    while True:
        # The logsums of each iteration are of its coefficients: tours.run drops them, and these compute them anew
        if simulated:
            long_term.run(ctx)
        tours.run(ctx)
        persons = [_members(ctx, group) for group in summed.values()]
        by_mode = bool(set(targets["measure"]) & set(MODE_HOURS))
        if members is None:
            sums = departure_mode.run(ctx, expected=True, by_mode=by_mode, persons=persons)
        else:
            sums = _sums_of_persons(ctx, members, persons, by_mode)
        stops.run(ctx)
        out_of_home.run(ctx)
        seen = ctx if members is None else _by_member(ctx, members)  # whose choosers are measured
        if not history:  # a group without choosers, as their car sufficiency and tours are only now known
            for i, group in groups.items():
                measure = targets["measure"][i]
                if not _choosers(seen, measure, group.purpose, group):
                    of = {"car_ownership": "household", "work_from_home": "worker", "tour_rates": "person"}
                    where = _place(Path(targets_path).name, measure, group.purpose)
                    raise ValueError(f"{where}: no {of.get(measure, 'tour')} has {group.by} {group.label!r}")
            for measure, purpose, category, _ in targets[targets["measure"] == PAIRS].itertuples(index=False):
                district, label = str(ctx.settings.districts), _pair(category)[0]
                if not _choosers(seen, measure, purpose, Group(purpose, district, label, True)):
                    where = _place(Path(targets_path).name, measure, purpose)
                    raise ValueError(f"{where}: no tour has a home in {district} {label}")
            _check_every_pair(seen, targets, Path(targets_path).name)
        found = dict(zip(summed, sums, strict=True))
        history.append(_measure(seen, targets, zones, groups, found, home_trips, home_based))
        goal = _goals(targets, history[-1])
        goal, floor = _reachable(ctx, targets, goal, history[0], warned, Path(targets_path).name)
        if len(history) > 2:  # a pair whose share two steps have left at 0 is skipped, and keeps its value
            for i in np.flatnonzero((targets["measure"] == PAIRS) & ~np.any(history[-3:], axis=0)).tolist():
                floor[i] = np.nan
                for entry, before in given[i]:
                    _restore_pair(entry, _pair(targets["category"][i]), before)
                if i not in warned:
                    warned.add(i)
                    where = f"{Path(targets_path).name}: {PAIRS}.{targets['purpose'][i]}.{targets['category'][i]}"
                    logger.warning("%s: the target of %g is skipped, as its share stays 0", where, goal[i])
        errors = np.where(np.isnan(floor), 0.0, np.abs(history[-1] / goal - 1))
        error, median = errors.max(), np.median(errors)
        logger.info(
            "calibration iteration %d: largest relative error %.4f, median %.4f", len(history) - 1, error, median
        )
        if error <= tolerance or len(history) > max_iterations:
            if error > tolerance:
                off = (errors > tolerance).sum()
                text = "calibration stopped after %d iterations, targets off by more than %g%%: %d, the worst by %.1f%%"
                logger.warning(text, len(history) - 1, 100 * tolerance, off, 100 * error)
            met = np.where(np.isclose(goal, targets["target"], rtol=1e-9, atol=0), np.nan, goal)
            report = targets.assign(goal=met, initial=history[0], final=history[-1])
            report.attrs["history"] = pd.DataFrame(np.column_stack(history), index=report.index).rename_axis(
                columns="iteration"
            )
            return report
        before, side = side, np.sign(history[-1] - goal)
        exponent = np.where(side * before < 0, exponent / 2, np.minimum(2 * exponent, 2.0))
        _adjust(seen, targets, zones, goal, history[-1], exponent, groups, home_trips, home_based, floor)


# departure_mode.run with `expected` for parties, which it chooses for as they are: the sums of those of each size times
# its members
def _sums_of_persons(ctx: ModelContext, members: np.ndarray, persons: list, by_mode: bool) -> list[dict]:
    sizes = np.unique(members).tolist()
    masks = [np.ones(len(members), bool), *persons]
    of_size = [mask & (members == size) for mask in masks for size in sizes]
    found = departure_mode.run(ctx, expected=True, by_mode=by_mode, persons=of_size)
    totals = []
    for i in range(0, len(found), len(sizes)):
        parts = found[i : i + len(sizes)]
        totals.append({name: sum(s * part[name] for s, part in zip(sizes, parts, strict=True)) for name in parts[0]})
    ctx.expected_departure = totals[0]
    return totals[1:]


# `ctx` and its choices with every member of a party as a chooser of its own, who makes the party's tours
def _by_member(ctx: ModelContext, members: np.ndarray) -> ModelContext:
    population = ctx.population
    party = np.repeat(np.arange(len(members)), members)
    values: dict[str, Any] = {}
    for field in dataclasses.fields(population):
        value = getattr(population, field.name)
        values[field.name] = {n: v[party] for n, v in value.items()} if isinstance(value, dict) else value[party]
    values["household_index"] = np.arange(len(party), dtype=np.int32)
    out = copy.copy(ctx)
    out.population = type(population)(**values)
    out.tours = ctx.tours.take(np.repeat(np.arange(len(ctx.tours)), members[ctx.tours.person_index]))
    first = np.cumsum(members, dtype=np.int32) - members
    out.tours.person_index = out.tours.household_index = first[out.tours.person_index]
    for name in ("cars", "segment", "work_zone", "school_zone", "wfh_tier"):
        if (value := getattr(ctx, name)).size:
            setattr(out, name, value[party])
    return out


# The targets that the long-term decisions make: of car ownership, work from home and where work and school are
def _long_term_targets(targets: pd.DataFrame, settings: Settings) -> list[str]:
    usual = {name for name, role in zip(settings.purposes, settings.usual_location, strict=True) if role}
    names = []
    for measure, purpose in zip(targets["measure"], targets["purpose"], strict=True):
        if measure in ("car_ownership", "work_from_home"):
            names.append(measure)
        elif measure in (*DISTANCES, "same_district_shares", PAIRS) and purpose in usual:
            names.append(f"{measure}.{purpose}")
    return list(dict.fromkeys(names))


def coefficient_files(ctx: ModelContext) -> dict[str, dict]:
    """`DemandModel.coefficients` of a context"""
    return _current_files(ctx)[0]


def write_coefficients(ctx: ModelContext, folder: str | Path) -> None:
    """`DemandModel.write_coefficients` of a context"""
    files, changed, tables = _current_files(ctx)
    folder = Path(folder)
    if not folder.exists() or not folder.samefile(ctx.settings.coefficients_folder):
        shutil.copytree(ctx.settings.coefficients_folder, folder, dirs_exist_ok=True)
    for name in changed:
        text = yaml.safe_dump(files[name], sort_keys=False, default_flow_style=None, width=120)
        (folder / f"{name}.yml").write_text(text, encoding="utf-8")
    for name, table in tables.items():
        table.to_csv(folder / name.replace("\\", "/"), index=False)


def mode_shift_table(settings: Settings, shifts: DepartureModeCoefficients, name: str | None) -> pd.DataFrame:
    """The table of `mode_departure` with the modes' shifts of `shifts`, and the rows of the file `name` of the
    coefficients folder of purposes that the settings leave out"""
    rows = []
    for term in DEPARTURE_TERMS:
        values = getattr(shifts, f"{term}_mode")
        for r, m, h in zip(*np.nonzero(values), strict=True):
            purpose, mode = settings.purposes[r], settings._mode_table.names[m]
            rows.append((purpose, mode, term, int(h), float(values[r, m, h])))
    return _with_left_out(settings, pd.DataFrame(rows, columns=["purpose", "mode", "term", "hour", "value"]), name)


# The table of the shifts of `segment_departure`, with a row for every segment of the model, and the rows of the file
# `name` of purposes that the settings leave out
def _segment_shift_table(settings: Settings, shifts: DepartureModeCoefficients, name: str) -> pd.DataFrame:
    rows = []
    for term in DEPARTURE_TERMS:
        values = getattr(shifts, f"{term}_seg")[:, 1:]  # the first row is of the choosers without a segment
        for r, s, h in zip(*np.nonzero(values), strict=True):
            rows.append((settings.purposes[r], shifts.segment_values[s], term, int(h), float(values[r, s, h])))
    # the segments of a population column are those of the table
    found = {row[1] for row in rows}
    rows += [(settings.purposes[0], s, "out_hour", 0, 0.0) for s in shifts.segment_values if s not in found]
    return _with_left_out(settings, pd.DataFrame(rows, columns=["purpose", "segment", "term", "hour", "value"]), name)


def _with_left_out(settings: Settings, table: pd.DataFrame, name: str | None) -> pd.DataFrame:
    if name:
        given = pd.read_csv(settings.coefficients_folder / name.replace("\\", "/"))
        table = pd.concat([table, given[~given["purpose"].isin(settings.purposes)]])
    return table


def _current_files(ctx: ModelContext) -> tuple[dict[str, dict], set[str], dict[str, pd.DataFrame]]:
    """The coefficient files by name as YAML data with the current values, the names of the changed ones, and the CSV
    tables of the hour shifts that have changed, by file name"""
    settings, new = ctx.settings, ctx.coefficients
    # Checked when the model loaded, but for an out_of_home.yml added since to a model without out-of-home tours, which
    # may hold just the starting values of their estimation
    old = load_coefficients(settings, ctx.landuse, population=False, out_of_home=bool(new.out_of_home))
    changes = []  # (file, keys down to the value, value)

    def compare(file: str, keys: tuple, value: object, before: object) -> None:
        if value != before:
            changes.append((file, keys, value))

    def compare_impedances(file: str, keys: tuple, entry: dict, before: dict) -> None:
        for name in IMPEDANCES:
            compare(file, (*keys, name), _forms.plain(entry[name]), _forms.plain(before[name]))
        compare(file, (*keys, "same_district"), entry["same_district"], before["same_district"])
        pairs, given = (
            [{"from": a, "to": b, "value": v} for a, b, v in own["district_pairs"]] for own in (entry, before)
        )
        compare(file, (*keys, "district_pairs"), pairs, given)
        # As a whole, since a purpose's `segments` replaces the values of the `all` entry's
        compare(file, (*keys, "segments"), _plain_segments(entry["segments"]), _plain_segments(before["segments"]))

    def compare_columns(file: str, keys: tuple, columns: dict, before: dict) -> None:
        for name, term in columns.items():
            loaded = before.get(name)
            compare(file, (*keys, name), _forms.plain(term), loaded and _forms.plain(loaded))

    for r, purpose in enumerate(settings.purposes):
        section, before = new.tour_frequency[purpose], old.tour_frequency[purpose]
        compare("tour_frequency.yml", (purpose, "constant"), section["constant"], before["constant"])
        for name, value in section["person_type"].items():
            compare("tour_frequency.yml", (purpose, "person_type", name), value, before["person_type"][name])
        for key in ("person_columns", "household_columns", "zone_columns"):
            compare_columns("tour_frequency.yml", (purpose, key), section[key], before[key])
        if purpose in new.tour_destination:
            entry, loaded = new.tour_destination[purpose], old.tour_destination[purpose]
            compare_impedances("tour_destination.yml", (purpose,), entry, loaded)
            compare(
                "tour_destination.yml", (purpose, "zone_constants"), entry["zone_constants"], loaded["zone_constants"]
            )
        stops, before = new.stops["frequency"][purpose], old.stops["frequency"][purpose]
        compare("stops.yml", ("frequency", purpose, "constant"), stops["constant"], before["constant"])
        number, before = new.stops["number"][purpose], old.stops["number"][purpose]
        compare("stops.yml", ("number", purpose, "constant"), number["constant"], before["constant"])
        for leg, weights in new.stops["purpose"][purpose].items():
            compare("stops.yml", ("purpose", purpose, leg), weights, old.stops["purpose"][purpose][leg])
        for m, mode in enumerate(settings._mode_table.names):
            asc, before = new.departure_mode.asc[r, :, m], old.departure_mode.asc[r, :, m]
            compare("departure_mode.yml", ("constants", purpose, mode), asc.tolist(), before.tolist())
        for term in DEPARTURE_TERMS:
            hours, before = getattr(new.departure_mode, term)[r], getattr(old.departure_mode, term)[r]
            compare("departure_mode.yml", ("departure", purpose, term), hours.tolist(), before.tolist())
    if new.out_of_home:
        own, before = new.out_of_home, old.out_of_home
        file = "out_of_home.yml"
        for anchor in own["anchors"]:
            constant, loaded = own["number"][anchor]["constant"], before["number"][anchor]["constant"]
            compare(file, ("number", anchor, "constant"), constant, loaded)
            compare(file, ("purpose", anchor), own["purpose"][anchor], before["purpose"][anchor])
            hours, loaded = own["departure"][anchor].tolist(), before["departure"][anchor].tolist()
            compare(file, ("departure", anchor), dict(enumerate(hours)), dict(enumerate(loaded)))
        for purpose, entry in own["destination"].items():
            term, loaded = entry["distance"], before["destination"][purpose]["distance"]
            compare(file, ("destination", purpose, "distance"), _forms.plain(term), _forms.plain(loaded))
        for m, mode in enumerate(settings._mode_table.names):
            values = own["constant"][:, m].tolist()
            if values != before["constant"][:, m].tolist():
                value = values[0] if len(set(values)) == 1 else dict(zip(settings.purposes, values, strict=True))
                changes.append((file, ("mode", "constant", mode), value))
    compare_impedances("work_location.yml", ("commute",), new.work_location["commute"], old.work_location["commute"])
    section, before = new.work_location["work_from_home"], old.work_location["work_from_home"]
    for name, tier in wfh_tiers(section).items():
        prefix = ("work_from_home",) if name == "home" else ("work_from_home", "hybrid", name)
        loaded = wfh_tiers(before)[name]
        compare("work_location.yml", (*prefix, "constant"), tier["constant"], loaded["constant"])
        for key in ("person_columns", "zone_columns"):
            compare_columns("work_location.yml", (*prefix, key), tier[key], loaded[key])
    for level, values in new.school_location["levels"].items():
        compare_impedances("school_location.yml", ("levels", level), values, old.school_location["levels"][level])
    constant, before = new.car_ownership["terms"]["constant"], old.car_ownership["terms"]["constant"]
    compare("car_ownership.yml", ("terms", "constant"), constant, before)
    for key in ("household_columns", "zone_columns"):
        compare_columns("car_ownership.yml", (key,), new.car_ownership[key], old.car_ownership[key])
    for mode, columns in new.departure_mode.person_columns.items():
        loaded = old.departure_mode.person_columns.get(mode, {})
        compare_columns("departure_mode.yml", ("person_columns", mode), columns, loaded)
    compare_columns("departure_mode.yml", ("distance",), new.departure_mode.distance, old.departure_mode.distance)

    files = {
        path.stem: yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        for path in sorted(settings.coefficients_folder.glob("*.yml"))
    }
    for file, path, value in changes:
        node = files[file.removesuffix(".yml")]
        if (file, path[0]) in OPTIONAL_PURPOSE_SECTIONS and not node.get(path[0]):
            node[path[0]] = {"all": {}}  # a new section: `all` keeps the defaults of the purposes it doesn't list
        for key in path[:-1]:
            node[key] = node = dict(node.get(key) or {})
        if (file, path[0]) == ("stops.yml", "purpose"):
            value = _with_left_out_weights(settings, value, node[path[-1]])
        elif (file, path[0]) == ("stops.yml", "number"):  # keep the entries beyond max_per_leg
            given = node.get(path[-1]) or (files["stops"]["number"].get("all") or {}).get(path[-1], [])
            value = value + given[len(value) :]
        node[path[-1]] = value
    changed, tables = {file.removesuffix(".yml") for file, _, _ in changes}, {}

    def moved(suffix: str) -> bool:
        names = [f"{term}_{suffix}" for term in DEPARTURE_TERMS]
        return any((getattr(new.departure_mode, t) != getattr(old.departure_mode, t)).any() for t in names)

    if moved("mode"):
        name = files["departure_mode"].get("mode_departure")
        table = mode_shift_table(settings, new.departure_mode, name)
        if not name:
            files["departure_mode"]["mode_departure"] = name = "mode_departure.csv"
            changed.add("departure_mode")
        tables[name] = table
    if moved("seg"):
        name = files["departure_mode"]["segment_departure"]["file"]
        tables[name] = _segment_shift_table(settings, new.departure_mode, name)
    return files, changed, tables


# The weights of a leg of stop purposes with those of the file's leg `given` of purposes that the settings leave out,
# in the same ratio to the others
def _with_left_out_weights(settings: Settings, weights: dict, given: dict) -> dict:
    total = sum(float(w or 0) for p, w in given.items() if p in settings.purposes) or 1.0
    return {p: float(w or 0) / total for p, w in given.items() if p not in settings.purposes} | weights


# The `segments` of a location entry as a coefficient file writes them
def _plain_segments(segments: dict) -> dict:
    values = {
        segment: {name: _forms.plain(term) if isinstance(term, dict) else term for name, term in own.items()}
        for segment, own in segments["values"].items()
    }
    return {"by": segments["by"], "values": values}


# The targets, by zone id the purposes, mode column and period index (None: any) that each zone target counts, by row
# of the targets the group of choosers of each target that has one, and what a trip home has as its purpose
def _read_targets(
    path: Path, ctx: ModelContext
) -> tuple[pd.DataFrame, dict[int, tuple], dict[int, Group], str, set[str]]:
    settings, file = ctx.settings, path.name
    raw = check_mapping(_read_yaml(path), file, MEASURES, what="section")
    rows, zones, groups, home_trips = [], {}, {}, HOME_TRIPS[0]
    home_based = set()  # the measures of trips that leave those of out-of-home tours out
    for measure, section in raw.items():
        if not section:
            raise ValueError(f"{file}: {measure}: no targets")
        if measure == "zone_arrivals":
            where = f"{file}: {measure}"
            for zone, value in check_mapping(section, where).items():
                label, trips_wanted, zones[zone] = _read_zone(zone, value, f"{where}.{zone}", ctx)
                rows.append((measure, label, zone, trips_wanted))
            continue
        if measure in TRIP_MEASURES:
            section = dict(check_mapping(section, f"{file}: {measure}"))
            if measure == DEST_PURPOSES:
                home_trips = section.pop("home_trips", home_trips)
                if home_trips not in HOME_TRIPS:
                    raise ValueError(f"{file}: {measure}.home_trips: expected one of {', '.join(HOME_TRIPS)}")
            if measure == "mode_trip_distances" and "out_of_home" in settings._mode_table.names:
                where = f"{file}: {measure}.out_of_home"
                raise ValueError(f"{where}: a keyword of the targets, so a mode can't have this name")
            out_of_home = section.pop("out_of_home", OUT_OF_HOME_TRIPS[0])
            if out_of_home not in OUT_OF_HOME_TRIPS:
                raise ValueError(f"{file}: {measure}.out_of_home: expected one of {', '.join(OUT_OF_HOME_TRIPS)}")
            if out_of_home == "left_out":
                home_based.add(measure)
            if not section:
                raise ValueError(f"{file}: {measure}: no targets")
        if measure in NOT_BY_PURPOSE:
            section = {"all": section}
        elif measure in MODE_HOURS:  # by purpose and mode, which the report gives as one, `purpose.mode`
            where = f"{file}: {measure}"
            by_mode = {}
            for purpose, modes in check_mapping(section, where, settings.purposes, what="purpose").items():
                if not modes:
                    raise ValueError(f"{where}.{purpose}: no targets")
                modes = check_mapping(modes, f"{where}.{purpose}", settings._mode_table.names, what="mode")
                by_mode |= {f"{purpose}.{mode}": hours for mode, hours in modes.items()}
            section = by_mode
        elif measure in OUT_OF_HOME:
            section = _out_of_home_section(ctx, measure, section, f"{file}: {measure}")
        else:
            # Shares of mode, destination purpose and stops per leg also of every purpose together, under `all`
            of_all = (*MODE_SHARES, DEST_PURPOSES, "stops_per_leg")
            allowed = (*settings.purposes, "all") if measure in of_all else settings.purposes
            section = check_mapping(section, f"{file}: {measure}", allowed, what="purpose")
        for purpose, value in section.items():
            where = _place(file, measure, purpose)
            for group, entries, at in _purpose_targets(ctx, measure, purpose, value, where):
                for category, target in entries.items():
                    label = purpose
                    if group:
                        name = f"{group.by}={group.label}"
                        _check_group(ctx, measure, group, category, at)
                        if measure in SINGLE:
                            category = name
                        elif measure in ("car_ownership", "work_from_home"):
                            label = f"districts.{name}" if group.district else name
                        else:
                            label = f"{purpose}.{name}"
                        groups[len(rows)] = group
                    rows.append((measure, label, category, target))
    if not rows:
        raise ValueError(f"{file}: no targets")
    _check_stops(raw, file)
    for of_trips, others in OF_TOURS.items():
        for measure in others:
            if both := [purpose for purpose in raw.get(of_trips, {}) if purpose in raw.get(measure, {})]:
                where = f"{file}: {of_trips}.{both[0]} and {measure}.{both[0]}"
                raise ValueError(f"{where}: of the same quantity, by trips and by tours, which would fight each other")
    shares = [
        (groups[i].purpose, groups[i].by, category) if i in groups else (purpose, None, category)
        for i, (measure, purpose, category, _) in enumerate(rows)
        if measure in MODE_SHARES
    ]
    by_purpose = {(by, mode) for purpose, by, mode in shares if purpose != "all"}
    if both := [mode for purpose, by, mode in shares if purpose == "all" and (by, mode) in by_purpose]:
        where = f"{file}: mode shares: {', '.join(both)}"
        raise ValueError(f"{where}: under `all` and under a purpose, which would fight each other")
    every_mode = set(raw.get("mode_trip_distances", ())) >= set(settings._mode_table.names)
    if every_mode and (of_purposes := [measure for measure in DISTANCES if measure in raw]):
        where = f"{file}: mode_trip_distances of every mode and {' and '.join(of_purposes)}"
        raise ValueError(f"{where}: of the trips' km twice, which would fight each other")
    _check_dest_purposes(ctx, rows, file)
    _check_out_of_home(ctx, rows, file)
    _check_pairs(ctx, rows, file)
    segmented: dict[str, set] = {}  # by purpose, the `by` of its targets that move its location entries
    for i, group in groups.items():
        if rows[i][0] in (*DISTANCES, "same_district_shares"):
            segmented.setdefault(group.purpose, set()).add(group.by)
    for purpose, by in segmented.items():
        if len(by) > 1:
            where = f"{file}: {purpose}: targets of distances and same-district shares by {' and '.join(sorted(by))}"
            raise ValueError(f"{where}: a location entry has one `by` of segments")
    table = pd.DataFrame(rows, columns=["measure", "purpose", "category", "target"])
    return table, zones, groups, home_trips, home_based


# The place of the entry of a purpose of a measure in the targets file
def _place(file: str, measure: str, purpose: str) -> str:
    return f"{file}: {measure}" if measure in NOT_BY_PURPOSE else f"{file}: {measure}.{purpose}"


# The entries by purpose of a measure of the out-of-home tours, under purposes or `all`, not both
def _out_of_home_section(ctx: ModelContext, measure: str, section: object, where: str) -> dict:
    own = ctx.coefficients.out_of_home
    if not own:
        raise ValueError(f"{where}: the model has no out-of-home tours, which out_of_home.yml gives")
    allowed = own["anchors"] if measure in OF_ANCHOR else ctx.settings.purposes
    if measure != "out_of_home_rates":
        allowed = (*allowed, "all")
    section = check_mapping(section, where, allowed, what="purpose")
    if "all" in section and len(section) > 1:
        raise ValueError(f"{where}: under `all` and under a purpose, which would fight each other")
    return section


# Refuse targets of out-of-home tours that nothing moves
def _check_out_of_home(ctx: ModelContext, rows: list[tuple], file: str) -> None:
    own, settings = ctx.coefficients.out_of_home, ctx.settings
    for measure, purpose, category, _ in rows:
        if measure not in OUT_OF_HOME:
            continue
        where = f"{file}: {measure}.{purpose}"
        if measure == "out_of_home_purposes":
            anchors = own["anchors"] if purpose == "all" else [purpose]
            if not any(own["purpose"][anchor].get(category) for anchor in anchors):
                raise ValueError(f"{where}.{category}: out_of_home.yml gives the purpose no weight")
        if measure in OF_ANCHOR or purpose == "all":
            found = settings.purposes if measure == "out_of_home_distances" else ()
        else:
            found = (purpose,)
            if not any(weights.get(purpose) for weights in own["purpose"].values()):
                raise ValueError(
                    f"{where}: no out-of-home tour has this purpose, as out_of_home.yml gives it no weight"
                )
        if (
            measure == "out_of_home_mode_shares"
            and not own["allowed"][:, settings._mode_table.names.index(category)].any()
        ):
            raise ValueError(f"{where}.{category}: mode.allowed of out_of_home.yml has no such mode")
        if measure == "out_of_home_distances":
            for name in found:
                if (form := own["destination"][name]["distance"]["form"]) in ("log", "box_cox"):  # can't take a slope
                    here = f"destination.{name}.distance of out_of_home.yml has the form {form}"
                    raise ValueError(f"{where}: {here}; the target needs linear, linear_log, spline or bands")


# Refuse pairs to a district that the tours of the purpose can't go to
def _check_pairs(ctx: ModelContext, rows: list[tuple], file: str) -> None:
    for measure, purpose, category, _ in rows:
        if measure == PAIRS:
            a, b = _pair(category)
            if not (destination.zone_districts(ctx)[_open_zones(ctx, purpose)] == b).any():
                where = f"{file}: {PAIRS}.{purpose}: from {a} to {b}"
                raise ValueError(f"{where}: no zone of district {b} has a size, jobs or places for {purpose} tours")


# Refuse targets of destination purposes that no stop purpose weight moves, or that fight each other, and of the stops
# per leg of legs that can't have stops
def _check_dest_purposes(ctx: ModelContext, rows: list[tuple], file: str) -> None:
    table = ctx.coefficients.stops["purpose"]
    for purpose in {purpose for measure, purpose, _, _ in rows if measure == "stops_per_leg"}:
        tours = ctx.settings.purposes if purpose == "all" else [purpose]
        if not any(w for tour in tours for weights in table[tour].values() for w in weights.values()):
            of = "any tour" if purpose == "all" else f"{purpose} tours"
            where = f"{file}: stops_per_leg.{purpose}"
            raise ValueError(f"{where}: stops.yml gives stops of {of} no weight, so nothing moves it")
    own = [(purpose, category) for measure, purpose, category, _ in rows if measure == DEST_PURPOSES]
    for purpose, category in own:
        where = f"{file}: {DEST_PURPOSES}.{purpose}.{category}"
        tours = ctx.settings.purposes if purpose == "all" else [purpose]
        if not any(weights.get(category) for tour in tours for weights in table[tour].values()):
            of = "any tour" if purpose == "all" else f"{purpose} tours"
            raise ValueError(f"{where}: stops.yml gives stops of {of} no {category} weight, so nothing moves it")
        if purpose == "all" and any(other != "all" and name == category for other, name in own):
            raise ValueError(f"{where}: also under a tour purpose, which would fight each other")


# The targets of the stops per leg against those of the share of legs with stops, and `all` against purposes
def _check_stops(raw: dict, file: str) -> None:
    numbers, rates = raw.get("stops_per_leg", {}), raw.get("stop_rates", {})
    if "all" in numbers and len(numbers) > 1:
        raise ValueError(f"{file}: stops_per_leg: under `all` and under a purpose, which would fight each other")
    for purpose, shares in numbers.items():
        if 0 in shares and (rates if purpose == "all" else purpose in rates):
            where = f"{file}: stops_per_leg.{purpose}.0 and stop_rates"
            raise ValueError(f"{where}: of the same quantity, which would fight each other")


# Of the entry of a purpose of a measure, the targets by category of every chooser (group None) and of each group that
# it names, with their place in the file
def _purpose_targets(
    ctx: ModelContext, measure: str, purpose: str, value: object, where: str
) -> list[tuple[Group | None, dict, str]]:
    plain, grouped = value, []  # grouped: (group, its value, place)
    if measure in GROUPED and isinstance(value, dict):
        if measure in (*MODE_SHARES, "work_from_home"):
            wfh = measure == "work_from_home"
            names = (
                wfh_tiers(ctx.coefficients.work_location["work_from_home"]) if wfh else ctx.settings._mode_table.names
            )
            if clash := [key for key in ("all", "by", "values", "districts") if key in value and key in names]:
                of = "tier" if wfh else "mode"
                raise ValueError(f"{where}.{clash[0]}: a keyword of the targets, so a {of} can't have this name")
        plain = dict(value)
        districts = plain.pop("districts", None) if measure in DISTRICTS else None
        by, values = plain.pop("by", None), plain.pop("values", None)
        if (by is None) != (values is None):
            raise ValueError(f"{where}: by and values go together")
        if measure == "tour_rates":
            plain = plain or None
        elif by is not None or districts is not None or "all" in plain:
            plain = check_mapping(plain, where, ("all",)).get("all")
        if districts is not None:
            grouped += _read_districts(districts, f"{where}.districts", measure, purpose, ctx)
        if by is not None:
            for label, own in check_mapping(values, f"{where}.values").items():
                group = _read_group(ctx, measure, purpose, by, label, where)
                grouped.append((group, own, f"{where}.values.{label}"))
    found = [] if plain is None else [(None, _entries(ctx, measure, plain, where), where)]
    for group, own, at in grouped:
        found.append((group, {"all": own} if measure in SINGLE else _entries(ctx, measure, own, at), at))
    if not found:
        raise ValueError(f"{where}: no targets")
    return [(group, _checked(ctx.settings, measure, entries, at), at) for group, entries, at in found]


# The targets by category of one entry of a measure
def _entries(ctx: ModelContext, measure: str, value: object, where: str) -> dict:
    settings = ctx.settings
    if measure == "tour_rates":
        value = value if isinstance(value, dict) else {"all": value}
        entries = check_mapping(value, where, ("all", *settings.person_types), what="person type")
        return dict(sorted(entries.items(), key=lambda entry: entry[0] != "all"))  # as _adjust reads them
    if measure in MODE_SHARES:
        return check_mapping(value, where, settings._mode_table.names, what="mode")
    if measure == DEST_PURPOSES:
        return check_mapping(value, where, settings.purposes, what="purpose")
    if measure == "mode_trip_distances":
        entries = check_mapping(value, where, settings._mode_table.names, what="mode")
        for mode in entries:
            form = ctx.coefficients.departure_mode.distance.get(mode, {}).get("form")
            if form in ("log", "box_cox"):  # which can't take a slope
                found = f"distance.{mode} of departure_mode.yml has the form {form}"
                raise ValueError(f"{where}.{mode}: {found}; the target needs linear, linear_log, spline or bands")
        return entries
    if measure in (*DISTANCES, "same_district_shares", "out_of_home_rates", "out_of_home_distances"):
        return {"all": value}
    if measure == "out_of_home_purposes":
        return check_mapping(value, where, settings.purposes, what="purpose")
    if measure == "out_of_home_mode_shares":
        return check_mapping(value, where, settings._mode_table.names, what="mode")
    if measure == "work_from_home":
        tiers = (*wfh_tiers(ctx.coefficients.work_location["work_from_home"]), "worked_at_home")
        entries = check_mapping(value, where, tiers, what="tier")
        if "worked_at_home" in entries and len(entries) > 1:
            raise ValueError(f"{where}: worked_at_home is of every tier, so no tier can have a target too")
        return entries
    if measure == "stop_rates":
        return check_mapping(value, where, tuple(STOP_ALTERNATIVES), what="leg")
    if measure == PAIRS:
        return _pair_entries(ctx, value, where)
    # by number of stops, clock hour, hours of duration or number of cars
    allowed, what = range(terms.HOURS), "clock hour"
    if measure == "tour_durations":
        what = "number of hours"
    elif measure == "car_ownership":
        allowed, what = range(N_CARS), "number of cars"
    elif measure == "stops_per_leg":
        most = ctx.coefficients.stops["max_per_leg"]  # at 1, a leg with stops has one, so only 0 can be moved
        allowed, what = range(most + 1 if most > 1 else 1), "number of stops"
    entries = check_mapping(value, where)
    for key in entries:
        if key not in allowed:
            raise ValueError(f"{where}: unknown {what} {key!r}; expected 0..{allowed[-1]}")
    return entries


def _pair_entries(ctx: ModelContext, value: object, where: str) -> dict:
    settings = ctx.settings
    if settings.districts is None:
        raise ValueError(f"{where}: needs districts in {settings.file}")
    ids, entries = set(ctx.landuse.column(settings.districts).tolist()), {}
    for a, b, share in DistrictPairs().parse(value, where):
        at = f"{where}: from {a} to {b}"
        if a == b:
            raise ValueError(f"{at}: the share staying in the home district is a same_district_shares target")
        if missing := [district for district in (a, b) if district not in ids]:
            raise ValueError(f"{at}: no zone of district {missing[0]} in column {settings.districts!r}")
        if f"{a}->{b}" in entries:
            raise ValueError(f"{at}: given twice")
        entries[f"{a}->{b}"] = share
    return entries


# Which zones the tours of a purpose can go to: those with a size and, of a usual location, jobs or places
def _open_zones(ctx: ModelContext, purpose: str) -> np.ndarray:
    settings, landuse, coefficients = ctx.settings, ctx.landuse, ctx.coefficients
    usual = settings.usual_location[settings.purposes.index(purpose)]
    if usual == "work":
        commute = coefficients.work_location["commute"]
        kinds = [(commute, commute["sector_size"][name], f"emp_{name}") for name in settings.sectors]
    elif usual == "school":
        levels = coefficients.school_location["levels"]
        kinds = [(levels[name], levels[name]["size"], f"enrol_{name}") for name in settings.school_levels]
    else:
        entry = coefficients.tour_destination[purpose]
        return np.isfinite(size_utility(landuse, entry, entry["size"]))
    found = [np.isfinite(size_utility(landuse, e, size)) & (landuse.column(column) > 0) for e, size, column in kinds]
    return np.any(found, axis=0)


# Refuse a same-district share of a purpose whose pairs name every other district from every home district, which leave
# nothing for it to set
def _check_every_pair(ctx: ModelContext, targets: pd.DataFrame, file: str) -> None:
    of_pairs = targets[targets["measure"] == PAIRS]
    stay = set(targets["purpose"][targets["measure"] == "same_district_shares"])
    for purpose, own in of_pairs[of_pairs["purpose"].isin(stay)].groupby("purpose"):
        district = destination.zone_districts(ctx)
        homes = district[ctx.tours.origin[ctx.tours.purpose == ctx.settings.purposes.index(purpose)]]
        reached = set(district[_open_zones(ctx, purpose)].tolist())
        pairs = set(map(_pair, own["category"]))
        if all((a, b) in pairs for a in set(homes.tolist()) for b in reached if a != b):
            where = f"{file}: same_district_shares.{purpose} and {PAIRS}.{purpose}"
            raise ValueError(f"{where}: the pairs name every other district, so they set the share staying already")


# The districts of the category of a district pair share
def _pair(category: str) -> tuple[int, int]:
    a, _, b = category.partition("->")
    return int(a), int(b)


def _checked(settings: Settings, measure: str, entries: dict, where: str) -> dict:
    entries = {category: check_number(entry, f"{where}.{category}") for category, entry in entries.items()}
    if not entries:
        raise ValueError(f"{where}: no targets")
    if not all(target > 0 for target in entries.values()):
        raise ValueError(f"{where}: targets must be positive")
    if measure in SHARES and sum(entries.values()) > 1.001:
        raise ValueError(f"{where}: the shares add up to more than 1")
    if measure == "stop_rates" and any(target >= 1 for target in entries.values()):
        raise ValueError(f"{where}: the rate is of the tours with a stop on the leg, so below 1")
    if measure == "same_district_shares":
        if settings.districts is None:
            raise ValueError(f"{where}: needs districts in {settings.file}")
        if entries["all"] >= 1:
            raise ValueError(f"{where}: a share is below 1")
    if measure == PAIRS:
        for origin in {_pair(category)[0] for category in entries}:
            if sum(share for category, share in entries.items() if _pair(category)[0] == origin) > 1 - 1e-9:
                raise ValueError(f"{where}: the shares from district {origin} leave none staying")
    return entries


# The group of a code of a `by` entry, which the model must have
def _read_group(ctx: ModelContext, measure: str, purpose: str, by: object, label: Any, where: str) -> Group:
    settings, population = ctx.settings, ctx.population
    at = f"{where}.by"
    if not isinstance(by, str):
        raise ValueError(f"{at}: expected a name, got {by!r}")  # noqa: TRY004 (bad input, not a bug)
    if measure in SEGMENTED:
        departure = ctx.coefficients.departure_mode
        if by != departure.segment_by:
            given = f"by {departure.segment_by}" if departure.segment_by else "not given"
            raise ValueError(f"{at}: hour targets move the shifts of segment_departure in departure_mode.yml, {given}")
        codes = departure.segment_values
    elif by == "person_type":
        if measure not in (*DISTANCES, "same_district_shares"):
            raise ValueError(f"{at}: person_type is for distances and same-district shares")
        codes = settings.person_types
    elif by == "car_sufficiency":
        if measure in ("car_ownership", "work_from_home"):
            raise ValueError(f"{at}: cars are not chosen before {measure}")
        codes = range(terms.N_SEGMENTS)
    elif measure in MODE_SHARES and purpose != "all":
        raise ValueError(f"{at}: the person_columns of departure_mode.yml are of every purpose: give {by} under all")
    elif by == "income_band":
        if not settings.income_bands:
            raise ValueError(f"{at}: {settings.file} has no population.income_bands")
        if measure in (*MODE_SHARES, "work_from_home") and "income" in population.person_columns:
            raise ValueError(f"{at}: the persons have an income column, which person_columns read")
        codes = range(1, len(settings.income_bands) + 2)
    else:
        tables = [population.hh_columns]
        if measure != "car_ownership":
            tables.insert(0, population.person_columns)
        column = next((table[by] for table in tables if by in table), None)
        if column is None or (column % 1).any():
            of = "households" if measure == "car_ownership" else "persons or households"
            raise ValueError(f"{at}: no integer column {by!r} of the {of}")
        codes = np.unique(column)
    if label not in codes:
        if measure in SEGMENTED and by not in ("income_band", "car_sufficiency"):
            missing = f"the file of segment_departure has no row for {by} {label!r}"
            raise ValueError(f"{where}.values: {missing}; a row of zeros is enough")
        raise ValueError(f"{where}.values: the model has no {by} {label!r}")
    return Group(purpose, by, label if by == "person_type" else int(label))


# The targets of home districts: (group, value, place)
def _read_districts(value: object, where: str, measure: str, purpose: str, ctx: ModelContext) -> list[tuple]:
    key = "rates" if measure == "tour_rates" else "shares"
    value = check_mapping(value, where, ("column", key), ("column", key))
    column = value["column"]
    if column not in ctx.landuse.columns:
        raise ValueError(f"{where}.column: land use has no numeric column {column!r}")
    homes = ctx.landuse.column(column)[ctx.population.home_zone]
    own = check_mapping(value[key], f"{where}.{key}")
    for district in own:
        if district not in homes:
            raise ValueError(f"{where}.{key}: no household lives in a zone with {column} {district!r}")
    return [(Group(purpose, column, district, True), v, f"{where}.{key}.{district}") for district, v in own.items()]


# Refuse a target of a group whose terms calibration can't move
def _check_group(ctx: ModelContext, measure: str, group: Group, category: Any, where: str) -> None:
    settings, by = ctx.settings, group.by
    if measure in (*DISTANCES, "same_district_shares"):
        usual = settings.usual_location[settings.purposes.index(group.purpose)]
        for entry in _location_entries(ctx.coefficients, usual, group.purpose):
            segments = entry["segments"]
            if measure == "same_district_shares":
                if segments["by"] not in (None, by):
                    raise ValueError(f"{where}: the segments of {group.purpose} are by {segments['by']}, not {by}")
            elif not _moves_segments(entry, by):
                for own in (entry, *segments["values"].values()):
                    for name in IMPEDANCES:
                        other = own.get(name, {}).get("by", by)
                        if other != by:
                            here = f"{name} of {group.purpose} differs by {other}"
                            raise ValueError(f"{where}: {here}, so it can't have terms by {by} too")
    elif measure in DISTRICTS or (measure in MODE_SHARES and by != "car_sufficiency"):
        column, form = ("income", "bands") if by == "income_band" else (by, "categories")
        for columns, here in _columns(ctx, measure, group, category):
            term = columns.get(column)
            if term and (term["form"] != form or (form == "bands" and term["edges"] != list(settings.income_bands))):
                of = " of population.income_bands" if form == "bands" else ""
                found = f"{here}.{column} has the form {term['form']}"
                raise ValueError(f"{where}: {found}; targets by {by} need {form}{of}")


# The mappings of terms by column, of the coefficient files, that the targets of a group move, each with its place
def _columns(ctx: ModelContext, measure: str, group: Group, category: Any) -> list[tuple[dict, str]]:
    coefficients, population = ctx.coefficients, ctx.population
    if measure == "tour_rates":
        of_person = group.by not in ("income_band", "car_sufficiency") and group.by in population.person_columns
        key = "zone_columns" if group.district else "person_columns" if of_person else "household_columns"
        return [(coefficients.tour_frequency[group.purpose][key], f"tour_frequency.yml: {group.purpose}.{key}")]
    if measure in MODE_SHARES:
        columns = coefficients.departure_mode.person_columns.setdefault(category, {})
        return [(columns, f"departure_mode.yml: person_columns.{category}")]
    if measure == "car_ownership":
        key = "zone_columns" if group.district else "household_columns"
        return [(coefficients.car_ownership[key], f"car_ownership.yml: {key}")]
    key = "zone_columns" if group.district else "person_columns"
    tiers = wfh_tiers(coefficients.work_location["work_from_home"])
    names = tiers if category == "worked_at_home" else [category]
    return [(tiers[name][key], f"work_location.yml: {name}.{key}") for name in names]


# Which persons, or households, have the code of a group
def _members(ctx: ModelContext, group: Group, households: bool = False) -> np.ndarray:
    population = ctx.population
    household = slice(None) if households else population.household_index
    if group.by == "person_type" and not group.district:
        return population.person_type == ctx.settings.person_types.index(group.label)
    if group.district:
        codes = ctx.landuse.column(group.by)[population.home_zone[household]]
    elif group.by == "income_band":
        codes = population.income_band[household] + 1
    elif group.by == "car_sufficiency":
        codes = ctx.segment[household]
    elif households:
        codes = population.hh_columns[group.by]
    else:
        codes = population.column(group.by, np.arange(len(population.person_id)))
    return codes == group.label


# The persons of a `tour_rates` target: of its group, or else all or those of a person type
def _persons(ctx: ModelContext, category: str, group: Group | None) -> np.ndarray:
    if group:
        return _members(ctx, group)
    if category == "all":
        return np.ones(len(ctx.population.person_id), bool)
    return ctx.population.person_type == ctx.settings.person_types.index(category)


# A zone target: the report's purpose, the trips per day, and the (purposes, mode, period) of the trips counted
def _read_zone(zone: object, value: object, where: str, ctx: ModelContext) -> tuple[str, float, tuple]:
    settings, landuse = ctx.settings, ctx.landuse
    if zone not in landuse.zone_ids.tolist():
        raise ValueError(f"{where}: unknown zone id {zone!r}")
    value = value if isinstance(value, dict) else {"trips": value}
    value = check_mapping(value, where, ("trips", "purposes", "mode", "period"), ("trips",))
    target = check_number(value["trips"], f"{where}.trips")
    if target <= 0:
        raise ValueError(f"{where}: targets must be positive")
    others = [name for name, role in zip(settings.purposes, settings.usual_location, strict=True) if not role]
    purposes = value.get("purposes", others)
    if not isinstance(purposes, list) or not purposes or any(name not in others for name in purposes):
        raise ValueError(f"{where}.purposes: expected a list of purposes among {', '.join(others)}")
    mode, period = value.get("mode"), value.get("period")
    if mode is not None and mode not in settings._mode_table.names:
        raise ValueError(f"{where}.mode: expected one of {', '.join(settings._mode_table.names)}")
    periods = [p.name for p in settings.periods]
    if period is not None and period not in periods:
        raise ValueError(f"{where}.period: expected one of {', '.join(periods)}")
    index = landuse.index(np.array([zone]))[0]
    entries = [ctx.coefficients.tour_destination[name] for name in purposes]
    if not any(np.isfinite(size_utility(landuse, entry, entry["size"])[index]) for entry in entries):
        raise ValueError(f"{where}: the zone's size is 0 for {', '.join(purposes)}, so no constant brings tours there")
    counted = (
        purposes,
        None if mode is None else settings._mode_table.names.index(mode),
        None if period is None else periods.index(period),
    )
    return "+".join(purposes) if "purposes" in value else "all", target, counted


# Trips arriving at a zone for one of the purposes: at the primary destination of a tour or at a stop
def _arrivals(ctx: ModelContext, zone: int, purposes: list[str], mode: int | None, period: int | None) -> int:
    found = ctx.trips.destination == ctx.landuse.index(np.array([zone]))[0]
    found &= np.isin(ctx.trips.dest_purpose, [ctx.settings.purposes.index(name) for name in purposes])
    if mode is not None:
        found &= ctx.trips.mode == mode
    if period is not None:
        found &= ctx.trips.period == period
    return int(np.count_nonzero(found))


# The expected tours of a table of ModelContext.expected_departure times their trips: a leg is one trip, and one more
# for each of its stops (through a lot or station too, as surveys count it), and the trips of a purpose and mode or hour
# are those of the tours simulated in it
def _expected_trips(ctx: ModelContext, name: str, table: np.ndarray, rows: np.ndarray | slice) -> np.ndarray:
    tours = ctx.tours
    out, ret = tours.stop_count(0)[rows], tours.stop_count(1)[rows]
    if name == "mode":
        column, legs, stops_made = tours.mode, 2, out + ret
    elif name == "out_hour":
        column, legs, stops_made = tours.out_hour, 1, out
    else:
        column, legs, stops_made = tours.ret_hour, 1, ret
    cell = tours.purpose[rows].astype(np.intp) * table.shape[1] + column[rows]
    mean = np.bincount(cell, stops_made, table.size) / np.maximum(np.bincount(cell, minlength=table.size), 1)
    return table * (legs + mean.reshape(table.shape))


# The road km of the trips of every tour, and their number: a leg is one trip, and one more for each of its stops
def _trip_km(ctx: ModelContext, road_km: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    tours = ctx.tours
    km, count = np.zeros(len(tours)), np.full(len(tours), 2)
    for leg, (start, end) in enumerate(((tours.origin, tours.destination), (tours.destination, tours.origin))):
        length = np.zeros(len(tours), road_km.dtype)
        for _, stop in tours.stops(leg):
            made = stop >= 0
            length = np.where(made, length + road_km[start, stop], length)
            start = np.where(made, stop, start)
            count += made
        km += length + road_km[start, end]
    return km, count


def _measure(
    ctx: ModelContext,
    targets: pd.DataFrame,
    zones: dict[int, tuple],
    groups: dict[int, Group],
    expected: dict[tuple, dict],
    home_trips: str,
    home_based: set[str],
) -> np.ndarray:
    if zones:
        trips.build(ctx)
    settings, population, tours, cars = ctx.settings, ctx.population, ctx.tours, ctx.cars
    road_km = ctx.skims._road[settings._reference_index, terms.ROAD_FIELDS.index("distance")]
    distance = road_km[tours.origin, tours.destination]
    own = ctx.out_of_home
    own_km = np.zeros(0)  # anchor to destination
    if {"trip_distances", "mode_trip_distances", "out_of_home_distances"} & set(targets["measure"]):
        km, n_trips = _trip_km(ctx, road_km)
        anchor = tours.destination[own.anchor_index]
        own_km = road_km[anchor, own.destination]
        own_trips_km = own_km + road_km[own.destination, anchor]  # of both trips
    if DEST_PURPOSES in set(targets["measure"]):
        dest_trips = _dest_purpose_trips(ctx, home_trips, DEST_PURPOSES in home_based).sum(axis=0)
    tables = {}  # of the expected measures, by purpose, of every chooser and of groups
    if "stops_per_leg" in set(targets["measure"]):
        stop_counts = np.stack([tours.stop_count(0), tours.stop_count(1)])  # (leg, tour)
    # The purposes whose stops per leg are shares of all legs, those with a target of none; else of the legs with stops
    of_all_legs = set(targets["purpose"][(targets["measure"] == "stops_per_leg") & (targets["category"] == 0)])
    values = []
    for i, (measure, purpose, category, _) in enumerate(targets.itertuples(index=False)):
        group = groups.get(i)
        if group:
            purpose = group.purpose
        if measure == "zone_arrivals":
            values.append(_arrivals(ctx, category, *zones[category]))
            continue
        if measure == "car_ownership":
            of = cars if group is None else cars[_members(ctx, group, households=True)]
            values.append(np.count_nonzero(of == category) / max(len(of), 1))
            continue
        if measure in OUT_OF_HOME:
            values.append(_out_of_home_value(ctx, measure, purpose, category, own_km))
            continue
        if measure == "mode_trip_distances":
            m = settings._mode_table.names.index(category)
            of_mode, others = tours.mode == m, (own.mode == m) & (measure not in home_based)
            count = n_trips[of_mode].sum() + 2 * np.count_nonzero(others)
            total = km[of_mode].sum() + own_trips_km[others].sum() if count else 0.0
            values.append(total / max(count, 1))
            continue
        if measure == "work_from_home":
            tiers = wfh_tiers(ctx.coefficients.work_location["work_from_home"])
            workers = population.worker > 0
            if group:
                workers &= _members(ctx, group)
            tier = ctx.wfh_tier[workers]
            found = 0.0
            for code, (name, section) in enumerate(tiers.items(), 1):
                if category == name:
                    found = np.count_nonzero(tier == code)
                elif category == "worked_at_home":
                    # A hybrid tier's workers are at home on the days they don't commute, full-time ones on every day
                    found += np.count_nonzero(tier == code) * (1 - section.get("commute_probability", 0.0))
            values.append(found / max(tier.size, 1))
            continue
        if measure == DEST_PURPOSES:
            of = dest_trips.sum(axis=0) if purpose == "all" else dest_trips[settings.purposes.index(purpose)]
            values.append(of[settings.purposes.index(category)] / max(of.sum(), 1))
            continue
        if measure in MODE_HOURS:
            r, m = _purpose_and_mode(settings, purpose)
            sums = ctx.expected_departure[EXPECTED[measure][0]][r, m]
            hour = (category - settings.day_start) % terms.HOURS
            values.append(sums[hour] / sums.sum() if sums.any() else 0.0)
            continue
        if measure in EXPECTED:
            slot = (measure, group and (group.by, group.label))
            if slot not in tables:
                sums = ctx.expected_departure if group is None else expected[group.by, group.label]
                if measure in OF_TOURS:
                    rows = slice(None) if group is None else _members(ctx, group)[tours.person_index]
                    parts = [_expected_trips(ctx, n, sums[n], rows) for n in EXPECTED[measure]]
                    others = slice(None)
                    if group is not None:
                        others = _members(ctx, group)[tours.person_index[own.anchor_index]]
                    if measure not in home_based:
                        parts += [_out_of_home_trips(ctx, n, sums[n].shape, others) for n in EXPECTED[measure]]
                else:
                    parts = [sums[n] for n in EXPECTED[measure]]
                tables[slot] = sum(parts[1:], parts[0])
            table = tables[slot]
            sums = table.sum(axis=0) if purpose == "all" else table[settings.purposes.index(purpose)]
            if measure in MODE_SHARES:
                column = settings._mode_table.names.index(category)
            elif measure == "tour_durations":
                column = category
            else:  # a clock hour, counted from day_start in the table
                column = (category - settings.day_start) % terms.HOURS
            values.append(sums[column] / sums.sum() if sums.any() else 0.0)
            continue
        if measure == "stops_per_leg":
            rows = slice(None) if purpose == "all" else tours.purpose == settings.purposes.index(purpose)
            number = stop_counts[:, rows]
            legs = int(number.size if purpose in of_all_legs else np.count_nonzero(number))
            values.append(np.count_nonzero(number == category) / max(legs, 1))
            continue
        r = settings.purposes.index(purpose)
        of_purpose = tours.purpose == r
        if group and measure != "tour_rates":
            of_purpose &= _members(ctx, group)[tours.person_index]
        if measure == "tour_rates":
            persons = _persons(ctx, category, group)
            made = np.count_nonzero(of_purpose & persons[tours.person_index])
            values.append(made / max(int(persons.sum()), 1))
            continue
        if measure == "trip_distances":
            others = (own.purpose == r) & (measure not in home_based)
            if group:
                others &= _members(ctx, group)[tours.person_index[own.anchor_index]]
            count = n_trips[of_purpose].sum() + 2 * np.count_nonzero(others)
            total = km[of_purpose].sum() + own_trips_km[others].sum() if count else 0.0
            values.append(total / max(count, 1))
            continue
        if measure == "tour_distances":
            found = distance[of_purpose]
        elif measure == "same_district_shares":
            district = destination.zone_districts(ctx)
            found = district[tours.origin[of_purpose]] == district[tours.destination[of_purpose]]
        elif measure == PAIRS:
            district, (a, b) = destination.zone_districts(ctx), _pair(category)
            found = district[tours.destination[of_purpose & (district[tours.origin] == a)]] == b
        else:
            stop = tours.stop_out_zone if category == "outbound" else tours.stop_ret_zone
            found = stop[of_purpose] >= 0
        values.append(found.mean() if found.size else 0.0)
    return np.array(values, np.float64)


# The trips of the out-of-home tours of `rows` in a table of ModelContext.expected_departure of `shape`: two a tour by
# mode, or the one that leaves in each hour
def _out_of_home_trips(ctx: ModelContext, name: str, shape: tuple, rows: np.ndarray | slice) -> np.ndarray:
    own = ctx.out_of_home
    column = {"mode": own.mode, "out_hour": own.out_hour, "ret_hour": own.ret_hour}[name]
    cell = own.purpose[rows].astype(np.intp) * shape[1] + column[rows]
    return np.bincount(cell, minlength=shape[0] * shape[1]).reshape(shape) * (2 if name == "mode" else 1)


# A measure of the out-of-home tours, of those of a purpose of its anchor tours (OF_ANCHOR) or of their own
def _out_of_home_value(ctx: ModelContext, measure: str, purpose: str, category: Any, km: np.ndarray) -> float:
    settings, own, tours = ctx.settings, ctx.out_of_home, ctx.tours
    rows: np.ndarray | slice = slice(None)
    if purpose != "all":
        r = settings.purposes.index(purpose)
        rows = (tours.purpose[own.anchor_index] if measure in OF_ANCHOR else own.purpose) == r
    if measure == "out_of_home_rates":
        return int(np.count_nonzero(rows)) / max(int(np.count_nonzero(tours.purpose == r)), 1)
    if measure == "out_of_home_purposes":
        found = own.purpose[rows] == settings.purposes.index(category)
    elif measure == "out_of_home_mode_shares":
        found = own.mode[rows] == settings._mode_table.names.index(category)
    elif measure == "out_of_home_hours":
        found = own.out_hour[rows] == (category - settings.day_start) % terms.HOURS
    else:
        found = km[rows]
    return float(found.mean()) if found.size else 0.0


# Move what a target of the out-of-home tours moves by `shift`, the log of the change of its share, rate or mean; a mean
# distance by a slope per km, shortened by `step`
def _adjust_out_of_home(
    ctx: ModelContext, measure: str, purpose: str, category: Any, shift: float, step: float
) -> None:
    settings, own = ctx.settings, ctx.coefficients.out_of_home
    anchors, shift = own["anchors"] if purpose == "all" else (purpose,), float(shift)
    if measure == "out_of_home_rates":
        section = own["number"][purpose]
        section["constant"] = [constant + shift for constant in section["constant"]]
    elif measure == "out_of_home_purposes":
        for anchor in anchors:
            weights = own["purpose"][anchor]
            if category in weights:
                weights = weights | {category: weights[category] * math.exp(shift)}
                own["purpose"][anchor] = _normalised(weights)
    elif measure == "out_of_home_hours":
        for anchor in anchors:
            hours = own["departure"][anchor]
            hours[category] = np.clip(hours[category] + shift, -MAX_CONSTANT, MAX_CONSTANT)
    elif measure == "out_of_home_mode_shares":
        rows = slice(None) if purpose == "all" else settings.purposes.index(purpose)
        at = rows, settings._mode_table.names.index(category)
        own["constant"][at] = np.clip(own["constant"][at] + shift, -MAX_CONSTANT, MAX_CONSTANT)
    else:
        of, tours = ctx.out_of_home, ctx.tours
        rows = slice(None) if purpose == "all" else of.purpose == settings.purposes.index(purpose)
        road_km = ctx.skims._road[settings._reference_index, terms.ROAD_FIELDS.index("distance")]
        km = road_km[tours.destination[of.anchor_index[rows]], of.destination[rows]].astype(np.float64)
        if not km.size or not km.var():
            return
        slope = float(step * shift * km.mean() / km.var())
        slope = min(max(slope, -MAX_STEP / km.mean()), MAX_STEP / km.mean())
        for name in settings.purposes if purpose == "all" else (purpose,):
            _add_slope(own["destination"][name]["distance"], slope, km)


# The trips of every tour by tour purpose and the purpose of their destination, (2, purposes, purposes): those that
# stop purposes don't change, of a primary destination, and those that they do, of a stop. A trip home is left out, or
# has the purpose of the place left, the last stop of the return leg or else the primary destination
def _dest_purpose_trips(ctx: ModelContext, home_trips: str, home_based: bool = False) -> np.ndarray:
    tours, n = ctx.tours, len(ctx.settings.purposes)
    purpose = tours.purpose.astype(np.intp)

    def count(rows: np.ndarray | slice, dest: np.ndarray) -> np.ndarray:
        return np.bincount(purpose[rows] * n + dest[rows], minlength=n * n).reshape(n, n)

    primary = count(slice(None), tours.purpose)
    own = ctx.out_of_home  # out to their own purpose and back to the anchor's, which stop purposes don't change
    if not home_based:
        for dest in (own.purpose, tours.purpose[own.anchor_index]):
            primary += np.bincount(own.purpose.astype(np.intp) * n + dest, minlength=n * n).reshape(n, n)
    stops = sum(count(dest >= 0, dest) for leg in (0, 1) for dest, _ in tours.stops(leg))
    if home_trips == "place_left":
        last = tours.stop_ret_purpose
        for dest, _ in tours.stops(1)[1:]:
            last = np.where(dest >= 0, dest, last)
        primary += count(last < 0, tours.purpose)
        stops += count(last >= 0, last)
    return np.stack([primary, stops])


# The positions of a `purpose.mode` of the targets of MODE_HOURS
def _purpose_and_mode(settings: Settings, name: str) -> tuple[int, int]:
    purpose, _, mode = name.rpartition(".")
    return settings.purposes.index(purpose), settings._mode_table.names.index(mode)


# The targets, except where the alternatives without one have no share (none is available): the shares of the others
# can't then add up to less than 1, so their targets are rescaled to do so
def _goals(targets: pd.DataFrame, model: np.ndarray) -> np.ndarray:
    groups = [targets["measure"], targets["purpose"]]
    used = model > 0
    modelled = pd.Series(model).groupby(groups).transform("sum")
    wanted = targets["target"].where(used, 0.0).groupby(groups).transform("sum")
    full = used & targets["measure"].isin(SHARES) & (modelled > 1 - 1e-9)
    return np.where(full, targets["target"] / wanted, targets["target"])


# The goals, with those of out-of-home tours by hour and mode within what the stays and allowed modes permit, and of
# each of those targets the share of the tours that can take none of the targeted hours or modes of its purpose. A
# target of more than the share of the tours that can take it is skipped, with nan there. The others of a purpose are
# rescaled together where the tours that can take only targeted ones, or none, leave them no other total, or where they
# leave others less from the tours that can take both than REST_FLOOR, or than those had at `start` if less: more might
# be out of reach, and every constant would then fall
def _reachable(
    ctx: ModelContext, targets: pd.DataFrame, goal: np.ndarray, start: np.ndarray, warned: set[int], file: str
) -> tuple[np.ndarray, np.ndarray]:
    settings = ctx.settings
    goal, floor = goal.copy(), np.zeros(len(targets))
    of_open = targets[targets["measure"].isin(ctx.out_of_home_open)]
    for (measure, purpose), own in of_open.groupby(["measure", "purpose"]):
        of_purpose, opened = ctx.out_of_home_open[measure]  # opened: (tours, hours from day_start or modes)
        if purpose != "all":
            opened = opened[of_purpose == settings.purposes.index(purpose)]
        by_mode = measure == "out_of_home_mode_shares"
        columns = np.array(
            [
                settings._mode_table.names.index(c) if by_mode else (c - settings.day_start) % terms.HOURS
                for c in own["category"]
            ]
        )
        rows, wanted = own.index.to_numpy(), own["target"].to_numpy()
        most = opened[:, columns].sum(axis=0) / max(len(opened), 1)
        skipped = wanted > most
        for i, category, target, share in zip(rows, own["category"], wanted, most, strict=True):
            if target > share and i not in warned:
                warned.add(i)
                of = f"go by {category}" if by_mode else f"leave in hour {category}"
                where = f"{file}: {measure}.{purpose}.{category}"
                found = f"only {share:.4f} of the out-of-home tours can {of}"
                logger.warning("%s: the target of %g is skipped, as %s", where, target, found)
        floor[rows[skipped]] = np.nan
        rows, wanted, columns = rows[~skipped], wanted[~skipped], columns[~skipped]
        if not rows.size:
            continue
        least = np.mean(~opened[:, columns].any(axis=1))
        hold = min(REST_FLOOR, max(1 - least - start[rows].sum(), 0))
        rest = min(max(1 - wanted.sum(), least + hold), np.mean(np.delete(opened, columns, axis=1).any(axis=1)))
        goal[rows] = wanted * ((1 - rest) / wanted.sum())
        floor[rows] = least
    return goal, floor


def _adjust(
    ctx: ModelContext,
    targets: pd.DataFrame,
    zones: dict[int, tuple],
    goal: np.ndarray,
    model: np.ndarray,
    exponent: np.ndarray,
    groups: dict[int, Group],
    home_trips: str = HOME_TRIPS[0],
    home_based: set[str] | frozenset[str] = frozenset(),
    floor: np.ndarray | None = None,  # of _reachable
) -> None:
    settings, coefficients = ctx.settings, ctx.coefficients
    departure, table = coefficients.departure_mode, settings._mode_table
    # Share of each group's tours or households in the alternatives without a target; district pairs by home district
    origins = targets["category"].where(targets["measure"] == PAIRS, "").astype(str).str.partition("->")[0]
    exclusive = [targets["measure"], targets["purpose"], origins]
    floor = np.zeros(len(targets)) if floor is None else floor
    skipped = np.isnan(floor)
    # Less the tours that can take no targeted alternative, which no constant moves out of the rest
    rest_goal = 1 - floor - pd.Series(np.where(skipped, 0, goal)).groupby(exclusive).transform("sum").to_numpy()
    rest_model = 1 - floor - pd.Series(np.where(skipped, 0, model)).groupby(exclusive).transform("sum").to_numpy()
    everyone = {}  # shift of each purpose's frequency constants, which its person types get too
    car_shift = np.zeros(N_CARS)
    car_targets = set()  # the numbers of cars that targets of every household name
    moved: dict[tuple, float] = {}  # by quantity, purpose and category, the shift of the targets of every chooser
    # The shifts of the groups, by (measure, purpose, by, district), category (None: of one number) and code
    of_groups: dict[tuple, dict] = {}
    of_modes: dict[tuple, dict] = {}  # the shifts of the hours of modes, by (purpose, table), mode and clock hour
    rated: dict[str, set] = {}  # by purpose, the tour rate targets of all persons ("all") and of person types
    rows = list(targets.itertuples(index=False))
    # District pairs last, as their step counts that of same_district
    for i in np.argsort(targets["measure"] == PAIRS, kind="stable").tolist():
        measure, purpose, category, _ = rows[i]
        value, target = float(model[i]), float(goal[i])
        group = groups.get(i)
        if group:
            purpose = group.purpose
        # An expected share of zero: no tour can take the alternative. A distance of zero: no tours
        distances = (*DISTANCES, "mode_trip_distances", "out_of_home_distances")
        if skipped[i] or measure == DEST_PURPOSES or (value <= 0 and (measure in EXPECTED or measure in distances)):
            continue
        value = max(value, MIN_VALUE)
        shift = math.log(target / value)
        if measure in SHARES or measure == PAIRS:
            # The logit update relative to the alternatives without a target, which don't move
            rest = rest_model[i]
            if measure == PAIRS and (stay := moved.get(("same_district", purpose, None))):
                # Staying in the home district is in the rest, and its utility moves too
                rest += _staying(ctx, purpose, _pair(category)[0]) * math.expm1(stay)
            shift -= math.log(max(rest_goal[i], MIN_REST) / max(rest, MIN_REST))
        elif measure == "tour_rates":
            # A Newton step: near saturation the rate barely responds to ln(target / model)
            shift /= max(_sensitivity(ctx, purpose, _persons(ctx, category, group)), MIN_SENSITIVITY)
        elif measure == "out_of_home_rates":
            # Likewise: the rate responds to its constants by the share of anchor tours without any
            of_purpose = np.flatnonzero(ctx.tours.purpose == settings.purposes.index(purpose))
            none = 1 - int(np.isin(of_purpose, ctx.out_of_home.anchor_index).sum()) / max(len(of_purpose), 1)
            shift /= max(none, MIN_SENSITIVITY)
        elif measure in ("stop_rates", "same_district_shares"):
            shift -= math.log((1 - target) / max(1 - value, MIN_REST))  # the change of the log-odds
        if measure == "stops_per_leg" and category == 0:  # against every number of stops, targeted or not
            shift = math.log(target / value) - math.log(max(1 - target, MIN_REST) / max(1 - value, MIN_REST))
        shift = min(max(shift, -MAX_STEP), MAX_STEP)
        # District terms move one another, and the out-of-home constants overshoot: halved as distance steps are
        if measure in (PAIRS, "same_district_shares", "out_of_home_hours", "out_of_home_mode_shares"):
            shift *= float(exponent[i]) / 2
        if measure in OUT_OF_HOME:
            _adjust_out_of_home(ctx, measure, purpose, category, shift, float(exponent[i]) / 2)
            continue
        if measure in DISTANCES:
            shift = -float(exponent[i]) * shift  # the log of the factor, (model / target) ** exponent
        if group:
            key = (measure, purpose, group.by, group.district)
            of_category = of_groups.setdefault(key, {}).setdefault(None if measure in SINGLE else category, {})
            of_category[group.label] = shift
            continue
        if measure == "mode_trip_distances":
            # exponent is at most 2: a full step, halved when the mean crosses its target
            _adjust_mode_distance(ctx, category, float(exponent[i]) / 2 * shift)
            continue
        if measure == "car_ownership":
            car_shift[category] = shift
            car_targets.add(category)
            continue
        if measure == "work_from_home":
            moved["work_from_home", purpose, category] = shift
            tiers = wfh_tiers(coefficients.work_location["work_from_home"])
            # The same shift keeps the odds of the tiers against each other, which worked_at_home can't tell apart
            for name in tiers if category == "worked_at_home" else [category]:
                tiers[name]["constant"] += shift
            continue
        if measure == "stops_per_leg":
            for name in settings.purposes if purpose == "all" else (purpose,):
                if category:  # of the legs with stops
                    coefficients.stops["number"][name]["constant"][category - 1] += shift
                else:  # fewer legs with stops, as the share of none rises
                    constant = coefficients.stops["frequency"][name]["constant"]
                    for alternatives in STOP_ALTERNATIVES.values():
                        for alternative in alternatives:
                            constant[alternative] -= shift
            continue
        if measure == "zone_arrivals":
            for name in zones[category][0]:
                constants = coefficients.tour_destination[name]["zone_constants"]
                constants[category] = constants.get(category, 0.0) + shift
            continue
        if measure in MODE_SHARES:
            # The same step for trips: a constant that multiplies a mode's tours multiplies its trips alike
            m = table.names.index(category)
            if shift > 0 and _lots_full(ctx, m):
                continue  # its lots hold its tours: a higher constant would only lower their prices by as much
            moved["mode", purpose, category] = shift
            nest = table.nest[m]
            for r, name in enumerate(settings.purposes):
                if purpose in ("all", name):
                    # A mode constant enters the choice as asc / the scale of its nest, which is 1 under the root
                    departure.asc[r, :, m] += shift * (departure.nest_scale[r, nest] if nest >= 0 else 1.0)
            continue
        if measure in MODE_HOURS:
            r, m = _purpose_and_mode(settings, purpose)
            of_modes.setdefault((r, EXPECTED[measure][0]), {}).setdefault(m, {})[category] = shift
            continue
        r = settings.purposes.index(purpose)
        if measure == PAIRS:
            for entry in _location_entries(coefficients, settings.usual_location[r], purpose):
                _move_pair(entry, _pair(category), shift)
        elif measure == "same_district_shares":
            moved["same_district", purpose, None] = shift
            for values in _location_values(coefficients, settings.usual_location[r], purpose):
                if "same_district" in values:
                    values["same_district"] = _capped(values["same_district"] + shift)
        elif measure in DISTANCES:
            moved["distance", purpose, None] = shift
            for term in _distance_terms(coefficients, settings.usual_location[r], purpose):
                _forms.scale(term, math.exp(shift))
        elif measure == "tour_rates":
            section = coefficients.tour_frequency[purpose]
            rated.setdefault(purpose, set()).add(category)
            if category == "all":
                everyone[purpose] = shift
                section["constant"] = [constant + shift for constant in section["constant"]]
            else:
                section["person_type"][category] += shift - everyone.get(purpose, 0.0)
        elif measure == "stop_rates":
            constant = coefficients.stops["frequency"][purpose]["constant"]
            for alternative in STOP_ALTERNATIVES[category]:
                constant[alternative] += shift
        else:
            moved.update({(name, purpose, category): shift for name in EXPECTED[measure]})
            # Hour terms enter as term / time_scale, so time_scale * ln(target / model) is the Newton step
            shift *= departure.time_scale[r]
            h = category if measure == "tour_durations" else (category - settings.day_start) % terms.HOURS
            for name in EXPECTED[measure]:  # both legs for the hours of trips
                getattr(departure, name)[r, h] += shift
                getattr(departure, f"{name}_pt")[r, :, h] += shift
    if DEST_PURPOSES in set(targets["measure"]):
        _adjust_stop_purposes(ctx, targets, goal, exponent / 2, home_trips, DEST_PURPOSES in home_based)
    # same_district first: it gives the entries their `segments`, which distances of the same `by` then share
    for key, categories in sorted(of_groups.items(), key=lambda item: item[0][0] != "same_district_shares"):
        measure, purpose, by, district = key
        if measure == "car_ownership":
            _adjust_car_codes(ctx, by, district, categories, car_shift, car_targets)
        else:
            _adjust_group(ctx, *key, categories, moved, rated, everyone)
    for (r, name), modes in of_modes.items():
        _adjust_mode_hours(ctx, r, name, modes, moved)
    # Relative to the base alternative, no car
    constant = coefficients.car_ownership["terms"]["constant"]
    constant[:] = (np.array(constant) + car_shift - car_shift[0]).tolist()


# Move what the modes of a purpose alone have of the hours of a table, `out_hour_mode` or `ret_hour_mode`, towards their
# shifts by mode and clock hour. As a code of car ownership, a mode moves the hours that it has targets for against its
# others: by its shift less the level, what the purpose's targets have moved that hour against those others. But where
# every mode with tours has a target for an hour and the purpose too, they move by their shifts so netted less the mean
# one over tours.
def _adjust_mode_hours(ctx: ModelContext, r: int, name: str, modes: dict[int, dict], moved: dict[tuple, float]) -> None:
    settings, departure = ctx.settings, ctx.coefficients.departure_mode
    table = ctx.expected_departure[name][r]  # expected tours by mode and hour from day_start
    tours = table.sum(axis=1)
    keys = [
        (name.removesuffix("_mode"), settings.purposes[r], (settings.day_start + h) % terms.HOURS)
        for h in range(terms.HOURS)
    ]
    of_purpose = np.array([moved.get(key, 0.0) for key in keys])
    netted: dict[int, dict] = {}  # by hour of the table and mode
    for m, shifts in modes.items():
        own = {(hour - settings.day_start) % terms.HOURS: shift for hour, shift in shifts.items()}
        others = np.array([h not in own for h in range(terms.HOURS)])
        rest = 0.0  # what the purpose's targets have moved the mode's other hours together
        if others.any():
            rest = math.log(np.average(np.exp(of_purpose[others]), weights=table[m, others] + MIN_VALUE))
        for h, shift in own.items():
            netted.setdefault(h, {})[m] = shift + rest
    for h, shifts in netted.items():
        level = of_purpose[h]
        if keys[h] in moved and set(np.flatnonzero(tours)) <= shifts.keys():
            level = np.average(list(shifts.values()), weights=tours[list(shifts)])
        for m, shift in shifts.items():  # as of the purpose's hour terms
            getattr(departure, name)[r, m, h] += (shift - level) * departure.time_scale[r]


# Move the stop purpose weights of each tour purpose with targets of destination purposes, or of all of them, by the
# logit update of the stops of each purpose: from those made to those that its share of the trips needs beyond the trips
# of primary destinations, against the stops of the purposes without a target. Each target's step is shortened by
# `step`, which halves when its share crosses the target, as that of a distance does
def _adjust_stop_purposes(
    ctx: ModelContext, targets: pd.DataFrame, goal: np.ndarray, step: np.ndarray, home_trips: str, home_based: bool
) -> None:
    names = ctx.settings.purposes
    table = ctx.coefficients.stops["purpose"]
    primary, stops = _dest_purpose_trips(ctx, home_trips, home_based)
    own = targets["measure"] == DEST_PURPOSES
    for purpose, found in targets[own].groupby("purpose"):
        tours = slice(None) if purpose == "all" else [names.index(purpose)]
        made, fixed = stops[tours].sum(axis=0), primary[tours].sum(axis=0)
        total = made.sum() + fixed.sum()
        columns = [names.index(category) for category in found["category"]]
        wanted = np.maximum(goal[found.index] * total - fixed[columns], MIN_VALUE)
        shift = np.log(wanted / np.maximum(made[columns], MIN_VALUE))
        others = made.sum() - made[columns].sum()
        if others:
            rest = max((made.sum() - wanted.sum()) / made.sum(), MIN_REST)
            shift -= math.log(rest / max(others / made.sum(), MIN_REST))
        shift = step[found.index] * np.clip(shift, -MAX_STEP, MAX_STEP)
        factors = dict(zip(found["category"], np.exp(shift).tolist(), strict=True))
        for tour in names if purpose == "all" else [purpose]:
            for leg, weights in table[tour].items():
                table[tour][leg] = _normalised({p: w * factors.get(p, 1.0) for p, w in weights.items()})


# Weights whose exactly rounded sum is 1, so that the loader, which divides them by that sum, reads them back as they
# are. Not sum(): before Python 3.12 it adds floats without compensation, and may never reach exactly 1
def _normalised(weights: dict) -> dict:
    total = math.fsum(weights.values()) or 1.0  # 0: the leg has no stops
    weights = {p: w / total for p, w in weights.items()}
    for _ in range(10):
        if not any(weights.values()) or not (off := 1.0 - math.fsum(weights.values())):
            break
        weights[max(weights, key=lambda p: weights[p])] += off
    return weights


# Add a slope per road km to a mode's distance term, so that the log of the mean distance of its trips moves by about
# `shift`, and take from its constants what the slope adds at the mean distance of the tours of each purpose, which
# keeps its share about as it was. A slope b adds b * d to the utility of each leg, which moves the mean distance d of
# the mode's tours by about 2 b var(d) / the scale of the mode's nest
def _adjust_mode_distance(ctx: ModelContext, mode: str, shift: float) -> None:
    departure, table, tours = ctx.coefficients.departure_mode, ctx.settings._mode_table, ctx.tours
    m = table.names.index(mode)
    of_mode = tours.mode == m
    road_km = ctx.skims._road[ctx.settings._reference_index, terms.ROAD_FIELDS.index("distance")]
    km = road_km[tours.origin[of_mode], tours.destination[of_mode]].astype(np.float64)
    near = km < UNREACHABLE_KM  # not where there is no road path
    purpose, km = tours.purpose[of_mode][near], km[near]
    if not km.size or not km.var():
        return
    nest = table.nest[m]
    scale = departure.nest_scale[purpose, nest].mean() if nest >= 0 else 1.0
    slope = float(shift * scale * km.mean() / (2 * km.var()))
    slope = min(max(slope, -MAX_STEP / km.mean()), MAX_STEP / km.mean())
    term = departure.distance.setdefault(mode, {"form": "linear", "value": 0.0})
    added = _add_slope(term, slope, km)  # to each leg of the tours of `km`
    for r in range(len(ctx.settings.purposes)):
        departure.asc[r, :, m] -= 2 * (added[purpose == r] if (purpose == r).any() else added).mean()


# Add `slope` per km to a distance term, linear, linear_log, spline or bands, and return what that adds at `km`
def _add_slope(term: dict, slope: float, km: np.ndarray) -> np.ndarray:
    added = slope * km
    if term["form"] == "linear":
        term["value"] += slope
    elif term["form"] == "linear_log":
        term["linear"] += slope
    elif term["form"] == "spline":  # every slope between its knots
        term["values"] = [value + slope for value in term["values"]]
    else:  # bands: the slope at the middle of each, the last one as wide as the one before it
        bounds = [0.0, *term["edges"]]
        middles = [(a + b) / 2 for a, b in zip(bounds, bounds[1:], strict=False)]
        middles.append(bounds[-1] + (bounds[-1] - bounds[-2]) / 2)
        term["values"] = [value + slope * middle for value, middle in zip(term["values"], middles, strict=True)]
        added = slope * np.array(middles)[np.searchsorted(term["edges"], km, side="right")]
    return added


# Move what the codes of car ownership alone have, towards their shifts by number of cars and code. A code moves the
# numbers that it has targets for, against its others: by its shift less the level, what the targets of every household
# have moved that number against those others. But where the codes with targets for a number hold every household and
# such a target is of it too, they move by their shifts less the mean one over households.
def _adjust_car_codes(
    ctx: ModelContext,
    by: str,
    district: bool,
    categories: dict,
    car_shift: np.ndarray,
    car_targets: set,
) -> None:
    labels = dict.fromkeys(label for shifts in categories.values() for label in shifts)
    members = {label: _members(ctx, Group("all", by, label, district), households=True) for label in labels}
    sizes = {label: int(np.count_nonzero(of)) for label, of in members.items()}
    mean = {}
    for n, shifts in categories.items():
        if n in car_targets and sum(sizes[label] for label in shifts) == len(ctx.population.household_id):
            mean[n] = sum(sizes[label] * shift for label, shift in shifts.items()) / len(ctx.population.household_id)
    for label, of in members.items():
        own = np.array([label in categories.get(n, {}) for n in range(N_CARS)])
        shift = np.array([categories.get(n, {}).get(label, 0.0) for n in range(N_CARS)])
        rest = 0.0  # what the targets of every household have moved the code's other numbers together
        if not own.all():
            shares = np.bincount(ctx.cars[of], minlength=N_CARS)[~own] + MIN_VALUE
            rest = math.log(np.average(np.exp(car_shift[~own]), weights=shares))
        level = np.array([mean.get(n, car_shift[n] - rest) for n in range(N_CARS)])
        step = np.where(own, shift - level, 0.0)
        for columns, _ in _columns(ctx, "car_ownership", Group("all", by, label, district), None):
            # Relative to the base alternative, no car
            _add_code(ctx.settings, columns, by, label, (step - step[0]).tolist(), [0.0] * N_CARS)


# The choosers of a group, or all, in each part of what a category counts: the purposes of the tours of a mode, or the
# tiers of worked_at_home
def _in_parts(ctx: ModelContext, measure: str, group: Group | None = None) -> np.ndarray:
    population = ctx.population
    of = np.ones(len(population.person_id), bool) if group is None else _members(ctx, group)
    if measure == "work_from_home":
        tiers = wfh_tiers(ctx.coefficients.work_location["work_from_home"]).values()
        tier = ctx.wfh_tier[of & (population.worker > 0)]
        at_home = [1 - section.get("commute_probability", 0.0) for section in tiers]
        return np.bincount(tier, minlength=len(at_home) + 1)[1:] * np.array(at_home)
    return np.bincount(ctx.tours.purpose[of[ctx.tours.person_index]], minlength=len(ctx.settings.purposes))


# Move what the groups of a measure, purpose and `by` alone have, towards their shifts by category. A group moves by its
# own shift less the level: what the targets of every chooser have moved. But where the groups with targets hold every
# chooser and such a target is of the same quantity, which sets the level, they move by their shifts less the mean one
# over the choosers. Where the targets of every chooser are of its parts (mode shares by purpose for codes under `all`,
# tiers for worked_at_home), a group's level is their moves weighted by its choosers in each, and they set the level of
# the whole where every part with choosers has one.
def _adjust_group(
    ctx: ModelContext,
    measure: str,
    purpose: str,
    by: str,
    district: bool,
    categories: dict,
    moved: dict[tuple, float],
    rated: dict[str, set],
    everyone: dict,
) -> None:
    settings, coefficients = ctx.settings, ctx.coefficients
    departure, table = coefficients.departure_mode, settings._mode_table
    # the quantities of `moved` that each measure moves: both legs for the hours of trips
    quantities = {**EXPECTED, "same_district_shares": ("same_district",)} | dict.fromkeys(DISTANCES, ("distance",))
    for category, shifts in categories.items():
        sizes = {label: _choosers(ctx, measure, purpose, Group(purpose, by, label, district)) for label in shifts}
        covering = sum(sizes.values()) == _choosers(ctx, measure, purpose)
        mean = sum(sizes[label] * shift for label, shift in shifts.items()) / max(sum(sizes.values()), 1)
        for quantity in quantities.get(measure, (measure,)):
            parts = []  # of the plain targets that are of parts of the category
            if measure == "tour_rates":
                kinds = rated.get(purpose, set())
                levelled = "all" in kinds or kinds >= set(settings.person_types)
                level = mean if covering and levelled else everyone.get(purpose, 0.0)
            else:
                # Those under `all` move every purpose, and worked_at_home every tier
                found = moved.get((quantity, "all", category), moved.get((quantity, purpose, category)))
                if found is None and measure == "work_from_home":
                    found = moved.get((quantity, purpose, "worked_at_home"))
                level = 0.0 if found is None else mean if covering else found
                if found is None and category == "worked_at_home":
                    tiers = wfh_tiers(coefficients.work_location["work_from_home"])
                    parts = [(quantity, "all", name) for name in tiers]
                elif found is None and purpose == "all" and measure in MODE_SHARES:
                    parts = [(quantity, name, category) for name in settings.purposes]
            levels = dict.fromkeys(shifts, level)
            if parts:
                moves = np.array([moved.get(part, np.nan) for part in parts])
                used = moves[_in_parts(ctx, measure) > 0]
                whole = covering and not np.isnan(moves).all() and not np.isnan(used).any()
                for label in shifts:
                    of = _in_parts(ctx, measure, Group(purpose, by, label, district))
                    levels[label] = mean if whole else float(np.nan_to_num(moves) @ of / max(of.sum(), 1))
            for label, shift in shifts.items():
                if not sizes[label]:  # a group without choosers has nothing to move towards
                    continue
                group, level = Group(purpose, by, label, district), levels[label]
                if measure in (*DISTANCES, "same_district_shares"):
                    usual = settings.usual_location[settings.purposes.index(purpose)]
                    for entry in _location_entries(coefficients, usual, purpose):
                        if measure == "same_district_shares":
                            entry["segments"]["by"] = by
                            values = entry["segments"]["values"].setdefault(label, {})
                            values["same_district"] = values.get("same_district", entry["same_district"])
                            values["same_district"] = _capped(values["same_district"] + shift - level)
                        else:
                            for term in _segment_terms(settings, entry, by, label):
                                _forms.scale(term, math.exp(shift - level))
                elif measure in SEGMENTED:
                    r = settings.purposes.index(purpose)
                    h = category if quantity == "duration" else (category - settings.day_start) % terms.HOURS
                    s = 1 + departure.segment_values.index(label)
                    getattr(departure, f"{quantity}_seg")[r, s, h] += (shift - level) * departure.time_scale[r]
                elif measure in MODE_SHARES:
                    m = table.names.index(category)
                    if shift > 0 and _lots_full(ctx, m):
                        continue
                    nest = table.nest[m]
                    scale = departure.nest_scale[:, nest] if nest >= 0 else np.ones(len(settings.purposes))
                    if by == "car_sufficiency":  # that of the constants
                        for r, name in enumerate(settings.purposes):
                            if purpose in ("all", name):
                                departure.asc[r, label, m] += (shift - level) * scale[r]
                    else:  # one term for every purpose: the scale of the mean tour
                        scale = float(scale[ctx.tours.purpose].mean())
                        for columns, _ in _columns(ctx, measure, group, category):
                            _add_code(settings, columns, by, label, shift * scale, level * scale)
                else:
                    for columns, _ in _columns(ctx, measure, group, category):
                        _add_code(settings, columns, by, label, shift, level)


# The choosers of a measure, those of a group or all: persons, households, workers, or tours of the purpose
def _choosers(ctx: ModelContext, measure: str, purpose: str, group: Group | None = None) -> int:
    if measure == "car_ownership":
        of = np.ones(len(ctx.population.household_id), bool)
        if group:
            of &= _members(ctx, group, households=True)
        return int(np.count_nonzero(of))
    of = ctx.population.worker > 0 if measure == "work_from_home" else np.ones(len(ctx.population.person_id), bool)
    if group:
        of &= _members(ctx, group)
    if measure in ("tour_rates", "work_from_home"):
        return int(np.count_nonzero(of))
    tours = ctx.tours
    of = of[tours.person_index]
    if purpose != "all":
        of &= tours.purpose == ctx.settings.purposes.index(purpose)
    return int(np.count_nonzero(of))


# Add shift - level, numbers or lists of one per alternative, to the term of a code on the column of `by`, or on that of
# the income for an income band, which is created where the mapping has none
def _add_code(settings: Settings, columns: dict, by: str, label: int, shift, level) -> None:
    def zero() -> float | list[float]:
        return [0.0] * len(shift) if isinstance(shift, list) else 0.0

    def plus(value):
        if isinstance(shift, list):
            return [v + s - t for v, s, t in zip(value, shift, level, strict=True)]
        return value + shift - level

    if by == "income_band":
        bands = settings.income_bands
        new = {"form": "bands", "edges": list(bands), "values": [zero() for _ in range(len(bands) + 1)]}
        values = columns.setdefault("income", new)["values"]
        values[label - 1] = plus(values[label - 1])
    else:
        values = columns.setdefault(by, {"form": "categories", "values": {}})["values"]
        values[float(label)] = plus(values.get(float(label), zero()))


# Whether a mode parks at lots with a capacity, every open one of which that some zone has as a candidate has a price
def _lots_full(ctx: ModelContext, m: int) -> bool:
    table, stations = ctx.settings._mode_table, ctx.stations
    if not (table.parked[m] and table.capacity[m]):
        return False
    a = np.flatnonzero(table.parked).tolist().index(m)  # its row of the lots
    capacity, price = np.atleast_2d(stations.capacity)[a], np.atleast_2d(stations.shadow_price)[a]
    used = np.isin(np.arange(len(capacity)), stations.candidates[table.names[m]])
    return bool((price[(capacity > 0) & used] < 0).all())


# The share of a purpose's tours from a home district that stay in it
def _staying(ctx: ModelContext, purpose: str, origin: int) -> float:
    district, tours = destination.zone_districts(ctx), ctx.tours
    of = (tours.purpose == ctx.settings.purposes.index(purpose)) & (district[tours.origin] == origin)
    return float(np.mean(district[tours.destination[of]] == origin)) if of.any() else 0.0


# Add `shift` to the value of a pair in a location entry's `district_pairs`, which is added where there is none
def _move_pair(entry: dict, pair: tuple[int, int], shift: float) -> None:
    values: dict[tuple, float] = {}
    for a, b, value in entry["district_pairs"]:
        values[a, b] = values.get((a, b), 0.0) + value
    values[pair] = _capped(values.get(pair, 0.0) + shift)
    entry["district_pairs"] = tuple((*key, value) for key, value in values.items())


# Put back the value that a pair moved by `_move_pair` had in the `district_pairs` `before`, or none
def _restore_pair(entry: dict, pair: tuple[int, int], before: tuple) -> None:
    given = [value for a, b, value in before if (a, b) == pair]
    entry["district_pairs"] = tuple(
        (a, b, sum(given) if (a, b) == pair else value)
        for a, b, value in entry["district_pairs"]
        if given or (a, b) != pair
    )


def _capped(value: float) -> float:
    return min(max(value, -MAX_CONSTANT), MAX_CONSTANT)


# A purpose's location entries, those of its usual location if it has one
def _location_entries(coefficients: Coefficients, usual: str | None, purpose: str) -> list[dict]:
    if usual == "work":
        return [coefficients.work_location["commute"]]
    if usual == "school":
        return list(coefficients.school_location["levels"].values())
    return [coefficients.tour_destination[purpose]]


# Those, each with the values of its segments
def _location_values(coefficients: Coefficients, usual: str | None, purpose: str) -> list[dict]:
    entries = _location_entries(coefficients, usual, purpose)
    return [values for entry in entries for values in (entry, *entry["segments"]["values"].values())]


# Whether the distance and time terms of a code of `by` go into the `segments` of a location entry, not into `by` terms:
# where its segments are by it, or it has none and no `by` term of it either
def _moves_segments(entry: dict, by: str) -> bool:
    segments = entry["segments"]["by"]
    return segments == by if segments else not any(entry[name].get("by") == by for name in IMPEDANCES)


# The distance and time terms of the choosers of a code of `by` alone in a location entry, which are created from those
# that they have where there are none: in its `segments`, or else in every term as that of the code of a `by`
def _segment_terms(settings: Settings, entry: dict, by: str, label: Any) -> list[dict]:
    code = settings.person_types.index(label) if by == "person_type" else label - (by == "income_band")
    segments, found = entry["segments"], []
    if _moves_segments(entry, by):
        segments["by"] = by
        own = segments["values"].setdefault(label, {})
        for name in IMPEDANCES:
            if name not in own:
                term = entry[name]
                if term.get("by") == by:
                    term = dict(_forms.parts(term)).get(code, term["term"])
                if _forms.is_zero(term):
                    continue
                own[name] = copy.deepcopy(term)
            found.append(own[name])
        return found
    for own in (entry, *segments["values"].values()):
        for name in IMPEDANCES:
            if name not in own or _forms.is_zero(term := own[name]):
                continue
            if term["form"] != "by":
                new: dict[str, Any] = {"form": "by", "by": by, "codes": [], "term": term, "values": {}}
                term = own[name] = new
            if code not in term["codes"]:
                term["codes"].append(code)
                term["values"][label] = copy.deepcopy(term["term"])
            found.append(dict(_forms.parts(term))[code])
    return found


# The distance and time terms that move a purpose's mean tour distance
def _distance_terms(coefficients: Coefficients, usual: str | None, purpose: str) -> list[dict]:
    own = _location_values(coefficients, usual, purpose)
    return [values[name] for values in own for name in IMPEDANCES if name in values]


# d ln(tour rate) / d constant of a purpose's chain of binary logits (of the persons `of`), from the share q of persons
# taking each link: the mean over the tours of the sum of 1 - q up to the tour's instance
def _sensitivity(ctx: ModelContext, purpose: str, of: np.ndarray) -> float:
    settings, population, tours = ctx.settings, ctx.population, ctx.tours
    r = settings.purposes.index(purpose)
    usual = settings.usual_location[r]
    eligible = frequency.usual_zone(ctx, usual) >= 0 if usual else np.ones(len(population.person_id), bool)
    eligible &= of
    of_purpose = (tours.purpose == r) & eligible[tours.person_index]
    counts = np.bincount(tours.instance[of_purpose])[1:]  # tours of each instance
    taking = counts / np.maximum(np.concatenate([[np.count_nonzero(eligible)], counts[:-1]]), 1)
    return float(np.sum(counts * np.cumsum(1 - taking)) / max(counts.sum(), 1))
