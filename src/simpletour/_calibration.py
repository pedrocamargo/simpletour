"""Calibration of a base year on fixed skims, behind `DemandModel.calibrate` and `DemandModel.write_coefficients`.

Shares of mode, departure hour, return hour and tour duration are expected values, from the tours' probabilities; those
of trips by mode and departure hour are the expected tours times the mean trips of the simulated ones. The other
measures are simulated; the keyed errors make them deterministic, so they serve as their own expectations.
"""

from __future__ import annotations

import logging
import math
import shutil
from pathlib import Path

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
    Settings,
    _read_yaml,
    check_mapping,
    check_number,
    load_coefficients,
    wfh_tiers,
)
from simpletour._engine import _rng
from simpletour._steps import departure_mode, destination, frequency, long_term, stops, tours
from simpletour._steps.cars import N_CARS
from simpletour._steps.common import size_utility

MEASURES = (
    "tour_rates",
    "mode_shares",
    "tour_distances",
    "departure_hours",
    "return_hours",
    "tour_durations",
    "stop_rates",
    "car_ownership",
    "work_from_home",
    "zone_arrivals",
    "trip_mode_shares",
    "trip_distances",
    "trip_departure_hours",
    "same_district_shares",
    "mode_departure_hours",
    "mode_return_hours",
)
# Those of the hours of a purpose's tours of one mode, which move that mode's shifts
MODE_HOURS = ("mode_departure_hours", "mode_return_hours")
# Of alternatives that exclude each other
SHARES = ("mode_shares", "departure_hours", "return_hours", "tour_durations", "car_ownership", "work_from_home")
SHARES += ("trip_mode_shares", "trip_departure_hours", *MODE_HOURS)
MODE_SHARES = ("mode_shares", "trip_mode_shares")
DISTANCES = ("tour_distances", "trip_distances")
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
MIN_SENSITIVITY = 0.05  # of a tour rate to its constants
# Sections by purpose that a file may leave out, and that then need an entry for every purpose or `all`
OPTIONAL_PURPOSE_SECTIONS = {("departure_mode.yml", "departure"), ("stops.yml", "frequency")}
MAX_STEP = 2.0  # largest step of one adjustment, in logs of the share, rate or odds
MIN_VALUE = 1e-6  # taken for a model value of zero, so that it can recover

logger = logging.getLogger(__name__)


def calibrate(ctx: ModelContext, targets_path: str | Path, max_iterations: int, tolerance: float) -> pd.DataFrame:
    """`DemandModel.calibrate` on a context with skims and station candidates, whose coefficients it changes"""
    targets, zones = _read_targets(Path(targets_path), ctx)
    if ctx.fixed_long_term and (names := _long_term_targets(targets, ctx.settings)):
        where = f"{Path(targets_path).name}: {', '.join(names)}"
        raise ValueError(f"{where}: the long-term decisions are fixed, so these targets can't be calibrated")
    simulated = not ctx.fixed_long_term
    _rng.set_num_threads(ctx.settings.threads)
    history = []  # model values with the coefficients of each iteration
    homes: dict = {}  # of each person, the values at the home zone of the columns of district targets
    exponent, side = np.full(len(targets), 2.0), np.zeros(len(targets))  # of distance steps; side of each target
    while True:
        # The logsums of each iteration are of its coefficients: tours.run drops them, and these compute them anew
        if simulated:
            long_term.run(ctx)
        tours.run(ctx)
        departure_mode.run(ctx, expected=True, by_mode=bool(set(targets["measure"]) & set(MODE_HOURS)))
        stops.run(ctx)
        history.append(_measure(ctx, targets, zones, homes))
        goal = _goals(targets, history[-1])
        errors = np.abs(history[-1] / goal - 1)
        error, median = errors.max(), np.median(errors)
        logger.info(
            "calibration iteration %d: largest relative error %.4f, median %.4f", len(history) - 1, error, median
        )
        if error <= tolerance or len(history) > max_iterations:
            report = targets.assign(initial=history[0], final=history[-1])
            report.attrs["history"] = pd.DataFrame(np.column_stack(history), index=report.index).rename_axis(
                columns="iteration"
            )
            return report
        before, side = side, np.sign(history[-1] - goal)
        exponent = np.where(side * before < 0, exponent / 2, np.minimum(2 * exponent, 2.0))
        _adjust(ctx, targets, zones, goal, history[-1], exponent, homes)


# The targets that the long-term decisions make: of car ownership, work from home and where work and school are
def _long_term_targets(targets: pd.DataFrame, settings: Settings) -> list[str]:
    usual = {name for name, role in zip(settings.purposes, settings.usual_location, strict=True) if role}
    names = []
    for measure, purpose in zip(targets["measure"], targets["purpose"], strict=True):
        if measure in ("car_ownership", "work_from_home"):
            names.append(measure)
        elif measure in (*DISTANCES, "same_district_shares") and purpose in usual:
            names.append(f"{measure}.{purpose}")
    return list(dict.fromkeys(names))


def coefficient_files(ctx: ModelContext) -> dict[str, dict]:
    """`DemandModel.coefficients` of a context"""
    return _current_files(ctx)[0]


def write_coefficients(ctx: ModelContext, folder: str | Path) -> None:
    """`DemandModel.write_coefficients` of a context"""
    files, changed, shifts = _current_files(ctx)
    folder = Path(folder)
    if not folder.exists() or not folder.samefile(ctx.settings.coefficients_folder):
        shutil.copytree(ctx.settings.coefficients_folder, folder, dirs_exist_ok=True)
    for name in changed:
        text = yaml.safe_dump(files[name], sort_keys=False, default_flow_style=None, width=120)
        (folder / f"{name}.yml").write_text(text, encoding="utf-8")
    if shifts is not None:
        shifts.to_csv(folder / files["departure_mode"]["mode_departure"].replace("\\", "/"), index=False)


def mode_shift_table(settings: Settings, shifts: DepartureModeCoefficients, name: str | None) -> pd.DataFrame:
    """The table of `mode_departure` with the modes' shifts of `shifts`, and the rows of the file `name` of the
    coefficients folder of purposes that the settings leave out"""
    rows = []
    for term in DEPARTURE_TERMS:
        values = getattr(shifts, f"{term}_mode")
        for r, m, h in zip(*np.nonzero(values), strict=True):
            purpose, mode = settings.purposes[r], settings._mode_table.names[m]
            rows.append((purpose, mode, term, int(h), float(values[r, m, h])))
    table = pd.DataFrame(rows, columns=["purpose", "mode", "term", "hour", "value"])
    if name:
        given = pd.read_csv(settings.coefficients_folder / name.replace("\\", "/"))
        table = pd.concat([table, given[~given["purpose"].isin(settings.purposes)]])
    return table


def _current_files(ctx: ModelContext) -> tuple[dict[str, dict], set[str], pd.DataFrame | None]:
    """The coefficient files by name as YAML data with the current values, the names of the changed ones, and the
    table of `mode_departure` where its shifts have changed"""
    settings, new = ctx.settings, ctx.coefficients
    old = load_coefficients(settings, ctx.landuse, population=False)  # checked when the model loaded
    changes = []  # (file, keys down to the value, value)

    def compare(file: str, keys: tuple, value: object, before: object) -> None:
        if value != before:
            changes.append((file, keys, value))

    def compare_impedances(file: str, keys: tuple, entry: dict, before: dict) -> None:
        for name in IMPEDANCES:
            compare(file, (*keys, name), _forms.plain(entry[name]), _forms.plain(before[name]))
        compare(file, (*keys, "same_district"), entry["same_district"], before["same_district"])
        # As a whole, since a purpose's `segments` replaces the values of the `all` entry's
        compare(file, (*keys, "segments"), _plain_segments(entry["segments"]), _plain_segments(before["segments"]))

    for r, purpose in enumerate(settings.purposes):
        section, before = new.tour_frequency[purpose], old.tour_frequency[purpose]
        compare("tour_frequency.yml", (purpose, "constant"), section["constant"], before["constant"])
        for name, value in section["person_type"].items():
            compare("tour_frequency.yml", (purpose, "person_type", name), value, before["person_type"][name])
        for name, term in section["zone_columns"].items():
            loaded = before["zone_columns"].get(name)
            keys = (purpose, "zone_columns", name)
            compare("tour_frequency.yml", keys, _forms.plain(term), loaded and _forms.plain(loaded))
        if purpose in new.tour_destination:
            entry, loaded = new.tour_destination[purpose], old.tour_destination[purpose]
            compare_impedances("tour_destination.yml", (purpose,), entry, loaded)
            compare(
                "tour_destination.yml", (purpose, "zone_constants"), entry["zone_constants"], loaded["zone_constants"]
            )
        stops, before = new.stops["frequency"][purpose], old.stops["frequency"][purpose]
        compare("stops.yml", ("frequency", purpose, "constant"), stops["constant"], before["constant"])
        for m, mode in enumerate(settings._mode_table.names):
            asc, before = new.departure_mode.asc[r, :, m], old.departure_mode.asc[r, :, m]
            compare("departure_mode.yml", ("constants", purpose, mode), asc.tolist(), before.tolist())
        for term in DEPARTURE_TERMS:
            hours, before = getattr(new.departure_mode, term)[r], getattr(old.departure_mode, term)[r]
            compare("departure_mode.yml", ("departure", purpose, term), hours.tolist(), before.tolist())
    compare_impedances("work_location.yml", ("commute",), new.work_location["commute"], old.work_location["commute"])
    section, before = new.work_location["work_from_home"], old.work_location["work_from_home"]
    for name, tier in wfh_tiers(section).items():
        prefix = ("work_from_home",) if name == "home" else ("work_from_home", "hybrid", name)
        compare("work_location.yml", (*prefix, "constant"), tier["constant"], wfh_tiers(before)[name]["constant"])
    for level, values in new.school_location["levels"].items():
        compare_impedances("school_location.yml", ("levels", level), values, old.school_location["levels"][level])
    constant, before = new.car_ownership["terms"]["constant"], old.car_ownership["terms"]["constant"]
    compare("car_ownership.yml", ("terms", "constant"), constant, before)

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
        node[path[-1]] = value
    changed, shifts = {file.removesuffix(".yml") for file, _, _ in changes}, None
    terms_of_modes = [f"{term}_mode" for term in DEPARTURE_TERMS]
    if any((getattr(new.departure_mode, t) != getattr(old.departure_mode, t)).any() for t in terms_of_modes):
        name = files["departure_mode"].get("mode_departure")
        shifts = mode_shift_table(settings, new.departure_mode, name)
        if not name:
            files["departure_mode"]["mode_departure"] = "mode_departure.csv"
            changed.add("departure_mode")
    return files, changed, shifts


# The `segments` of a location entry as a coefficient file writes them
def _plain_segments(segments: dict) -> dict:
    values = {
        segment: {name: _forms.plain(term) if isinstance(term, dict) else term for name, term in own.items()}
        for segment, own in segments["values"].items()
    }
    return {"by": segments["by"], "values": values}


# The targets, and by zone id the purposes, mode column and period index (None: any) that each zone target counts
def _read_targets(path: Path, ctx: ModelContext) -> tuple[pd.DataFrame, dict[int, tuple]]:
    settings, file = ctx.settings, path.name
    raw = check_mapping(_read_yaml(path), file, MEASURES, what="section")
    rows, zones = [], {}
    for measure, section in raw.items():
        if not section:
            raise ValueError(f"{file}: {measure}: no targets")
        if measure == "zone_arrivals":
            where = f"{file}: {measure}"
            for zone, value in check_mapping(section, where).items():
                label, trips_wanted, zones[zone] = _read_zone(zone, value, f"{where}.{zone}", ctx)
                rows.append((measure, label, zone, trips_wanted))
            continue
        if measure in ("car_ownership", "work_from_home"):  # of households or workers, not by purpose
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
        else:
            # Mode shares also of the tours or trips of every purpose together, under `all`
            allowed = (*settings.purposes, "all") if measure in MODE_SHARES else settings.purposes
            section = check_mapping(section, f"{file}: {measure}", allowed, what="purpose")
        for purpose, value in section.items():
            where = f"{file}: {measure}.{purpose}"
            if measure == "tour_rates":
                value = dict(value) if isinstance(value, dict) else {"all": value}
                districts = value.pop("districts", None)
                entries = check_mapping(value, where, ("all", *settings.person_types), what="person type")
                entries = dict(sorted(entries.items(), key=lambda entry: entry[0] != "all"))  # as _adjust reads them
                if districts is not None:
                    entries |= _read_districts(districts, f"{where}.districts", purpose, ctx)
            elif measure in MODE_SHARES:
                entries = check_mapping(value, where, settings._mode_table.names, what="mode")
            elif measure in (*DISTANCES, "same_district_shares"):
                entries = {"all": value}
            elif measure == "work_from_home":
                tiers = (*wfh_tiers(ctx.coefficients.work_location["work_from_home"]), "worked_at_home")
                entries = check_mapping(value, where, tiers, what="tier")
                if "worked_at_home" in entries and len(entries) > 1:
                    raise ValueError(f"{where}: worked_at_home is of every tier, so no tier can have a target too")
            elif measure == "stop_rates":
                entries = check_mapping(value, where, tuple(STOP_ALTERNATIVES), what="leg")
            else:  # by clock hour, hours of duration or number of cars
                allowed, what = range(terms.HOURS), "clock hour"
                if measure == "tour_durations":
                    what = "number of hours"
                elif measure == "car_ownership":
                    allowed, what = range(N_CARS), "number of cars"
                entries = check_mapping(value, where)
                for key in entries:
                    if key not in allowed:
                        raise ValueError(f"{where}: unknown {what} {key!r}; expected 0..{allowed[-1]}")
            entries = {category: check_number(entry, f"{where}.{category}") for category, entry in entries.items()}
            if not entries:
                raise ValueError(f"{where}: no targets")
            if not all(target > 0 for target in entries.values()):
                raise ValueError(f"{where}: targets must be positive")
            if measure in SHARES and sum(entries.values()) > 1.001:
                raise ValueError(f"{where}: the shares add up to more than 1")
            if measure == "stop_rates" and any(target >= 1 for target in entries.values()):
                raise ValueError(f"{where}: a leg has at most one stop, so its rate is below 1")
            if measure == "same_district_shares":
                if settings.districts is None:
                    raise ValueError(f"{where}: needs districts in {settings.file}")
                if entries["all"] >= 1:
                    raise ValueError(f"{where}: a share is below 1")
            rows += [(measure, purpose, category, target) for category, target in entries.items()]
    if not rows:
        raise ValueError(f"{file}: no targets")
    for of_trips, others in OF_TOURS.items():
        for measure in others:
            if both := [purpose for purpose in raw.get(of_trips, {}) if purpose in raw.get(measure, {})]:
                where = f"{file}: {of_trips}.{both[0]} and {measure}.{both[0]}"
                raise ValueError(f"{where}: of the same quantity, by trips and by tours, which would fight each other")
    shares = [(p, mode) for name in MODE_SHARES for p, entries in raw.get(name, {}).items() for mode in entries]
    by_purpose = {mode for purpose, mode in shares if purpose != "all"}
    if both := [mode for purpose, mode in shares if purpose == "all" and mode in by_purpose]:
        where = f"{file}: mode shares: {', '.join(both)}"
        raise ValueError(f"{where}: under `all` and under a purpose, which would fight each other")
    return pd.DataFrame(rows, columns=["measure", "purpose", "category", "target"]), zones


# The targets of a tour rate by home district, by the report's category `column=district`
def _read_districts(value: object, where: str, purpose: str, ctx: ModelContext) -> dict:
    value = check_mapping(value, where, ("column", "rates"), ("column", "rates"))
    column = value["column"]
    if column not in ctx.landuse.columns:
        raise ValueError(f"{where}.column: land use has no numeric column {column!r}")
    term = ctx.coefficients.tour_frequency[purpose]["zone_columns"].get(column)
    if term and term["form"] != "categories":
        here = f"tour_frequency.yml: {purpose}.zone_columns.{column}"
        raise ValueError(f"{where}.column: {here} has the form {term['form']}; district rates need categories")
    homes = ctx.landuse.column(column)[ctx.population.home_zone]
    rates = check_mapping(value["rates"], f"{where}.rates")
    for district in rates:
        if district not in homes:
            raise ValueError(f"{where}.rates: no household lives in a zone with {column} {district!r}")
    return {f"{column}={district}": rate for district, rate in rates.items()}


# The persons of a `tour_rates` category: all, those of a person type, or those living in a district, `column=district`,
# whose column of each person `homes` keeps
def _persons(ctx: ModelContext, category: str, homes: dict) -> np.ndarray:
    settings, population = ctx.settings, ctx.population
    if category == "all":
        return np.ones(len(population.person_id), bool)
    if category in settings.person_types:
        return population.person_type == settings.person_types.index(category)
    column, _, district = category.rpartition("=")
    if column not in homes:
        homes[column] = ctx.landuse.column(column)[population.home_zone[population.household_index]]
    return homes[column] == float(district)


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


# The expected tours of a table of ModelContext.expected_departure times their trips: a leg is one trip, or two with a
# stop (through a lot or station too, as surveys count it), and the trips of a purpose and mode or hour are those of the
# tours simulated in it
def _expected_trips(ctx: ModelContext, name: str) -> np.ndarray:
    tours, table = ctx.tours, ctx.expected_departure[name]
    out, ret = tours.stop_out_zone >= 0, tours.stop_ret_zone >= 0
    if name == "mode":
        column, legs, stops_made = tours.mode, 2, out.astype(np.int8) + ret
    elif name == "out_hour":
        column, legs, stops_made = tours.out_hour, 1, out
    else:
        column, legs, stops_made = tours.ret_hour, 1, ret
    cell = tours.purpose.astype(np.intp) * table.shape[1] + column
    mean = np.bincount(cell, stops_made, table.size) / np.maximum(np.bincount(cell, minlength=table.size), 1)
    return table * (legs + mean.reshape(table.shape))


# The road km of the trips of every tour, and their number: a leg through its stop is two trips, any other one
def _trip_km(ctx: ModelContext, road_km: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    tours = ctx.tours
    km, count = np.zeros(len(tours)), np.full(len(tours), 2)
    for start, stop, end in (
        (tours.origin, tours.stop_out_zone, tours.destination),
        (tours.destination, tours.stop_ret_zone, tours.origin),
    ):
        km += np.where(stop >= 0, road_km[start, stop] + road_km[stop, end], road_km[start, end])
        count += stop >= 0
    return km, count


def _measure(ctx: ModelContext, targets: pd.DataFrame, zones: dict[int, tuple], homes: dict) -> np.ndarray:
    if zones:
        trips.build(ctx)
    settings, population, tours, cars = ctx.settings, ctx.population, ctx.tours, ctx.cars
    road_km = ctx.skims._road[settings._reference_index, terms.ROAD_FIELDS.index("distance")]
    distance = road_km[tours.origin, tours.destination]
    if "trip_distances" in set(targets["measure"]):
        km, n_trips = _trip_km(ctx, road_km)
    tables = {}  # of the expected measures, by purpose
    values = []
    for measure, purpose, category, _ in targets.itertuples(index=False):
        if measure == "zone_arrivals":
            values.append(_arrivals(ctx, category, *zones[category]))
            continue
        if measure == "car_ownership":
            values.append(np.count_nonzero(cars == category) / len(cars))
            continue
        if measure == "work_from_home":
            tiers = wfh_tiers(ctx.coefficients.work_location["work_from_home"])
            tier = ctx.wfh_tier[population.worker > 0]
            found = 0.0
            for code, (name, section) in enumerate(tiers.items(), 1):
                if category == name:
                    found = np.count_nonzero(tier == code)
                elif category == "worked_at_home":
                    # A hybrid tier's workers are at home on the days they don't commute, full-time ones on every day
                    found += np.count_nonzero(tier == code) * (1 - section.get("commute_probability", 0.0))
            values.append(found / max(tier.size, 1))
            continue
        if measure in MODE_HOURS:
            r, m = _purpose_and_mode(settings, purpose)
            sums = ctx.expected_departure[EXPECTED[measure][0]][r, m]
            hour = (category - settings.day_start) % terms.HOURS
            values.append(sums[hour] / sums.sum() if sums.any() else 0.0)
            continue
        if measure in EXPECTED:
            if measure not in tables:
                of_trips = measure in OF_TOURS
                parts = [_expected_trips(ctx, n) if of_trips else ctx.expected_departure[n] for n in EXPECTED[measure]]
                tables[measure] = sum(parts[1:], parts[0])
            table = tables[measure]
            sums = table.sum(axis=0) if purpose == "all" else table[settings.purposes.index(purpose)]
            if measure in MODE_SHARES:
                column = settings._mode_table.names.index(category)
            elif measure == "tour_durations":
                column = category
            else:  # a clock hour, counted from day_start in the table
                column = (category - settings.day_start) % terms.HOURS
            values.append(sums[column] / sums.sum() if sums.any() else 0.0)
            continue
        r = settings.purposes.index(purpose)
        of_purpose = tours.purpose == r
        if measure == "tour_rates":
            persons = _persons(ctx, category, homes)
            made = np.count_nonzero(of_purpose & persons[tours.person_index])
            values.append(made / max(int(persons.sum()), 1))
            continue
        if measure == "trip_distances":
            values.append(km[of_purpose].sum() / n_trips[of_purpose].sum() if of_purpose.any() else 0.0)
            continue
        if measure == "tour_distances":
            found = distance[of_purpose]
        elif measure == "same_district_shares":
            district = destination.zone_districts(ctx)
            found = district[tours.origin[of_purpose]] == district[tours.destination[of_purpose]]
        else:
            stop = tours.stop_out_zone if category == "outbound" else tours.stop_ret_zone
            found = stop[of_purpose] >= 0
        values.append(found.mean() if found.size else 0.0)
    return np.array(values, np.float64)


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


def _adjust(
    ctx: ModelContext,
    targets: pd.DataFrame,
    zones: dict[int, tuple],
    goal: np.ndarray,
    model: np.ndarray,
    exponent: np.ndarray,
    homes: dict,
) -> None:
    settings, coefficients = ctx.settings, ctx.coefficients
    departure, table = coefficients.departure_mode, settings._mode_table
    # Share of each group's tours or households in the alternatives without a target
    groups = [targets["measure"], targets["purpose"]]
    rest_goal = 1 - pd.Series(goal).groupby(groups).transform("sum").to_numpy()
    rest_model = 1 - pd.Series(model).groupby(groups).transform("sum").to_numpy()
    everyone = {}  # shift of each purpose's frequency constants, which its person types get too
    car_shift = np.zeros(N_CARS)
    district_shifts: dict[tuple, dict] = {}  # by purpose and column, the shift of each district
    rated: dict[str, set] = {}  # by purpose, the tour rate targets of all persons ("all") and of person types
    for i, (measure, purpose, category, _) in enumerate(targets.itertuples(index=False)):
        value, target = float(model[i]), float(goal[i])
        # An expected share of zero: no tour can take the alternative. A distance of zero: no tours
        if value <= 0 and (measure in EXPECTED or measure in DISTANCES):
            continue
        value = max(value, MIN_VALUE)
        shift = math.log(target / value)
        if measure in SHARES:
            # The logit update relative to the alternatives without a target, which don't move
            shift -= math.log(max(rest_goal[i], MIN_REST) / max(rest_model[i], MIN_REST))
        elif measure == "tour_rates":
            # A Newton step: near saturation the rate barely responds to ln(target / model)
            shift /= max(_sensitivity(ctx, purpose, category, homes), MIN_SENSITIVITY)
        elif measure in ("stop_rates", "same_district_shares"):
            shift -= math.log((1 - target) / max(1 - value, MIN_REST))  # the change of the log-odds
        shift = min(max(shift, -MAX_STEP), MAX_STEP)
        if measure == "car_ownership":
            car_shift[category] = shift
            continue
        if measure == "work_from_home":
            tiers = wfh_tiers(coefficients.work_location["work_from_home"])
            # The same shift keeps the odds of the tiers against each other, which worked_at_home can't tell apart
            for name in tiers if category == "worked_at_home" else [category]:
                tiers[name]["constant"] += shift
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
            nest = table.nest[m]
            for r, name in enumerate(settings.purposes):
                if purpose in ("all", name):
                    # A mode constant enters the choice as asc / the scale of its nest, which is 1 under the root
                    departure.asc[r, :, m] += shift * (departure.nest_scale[r, nest] if nest >= 0 else 1.0)
            continue
        if measure in MODE_HOURS:
            r, m = _purpose_and_mode(settings, purpose)
            h = (category - settings.day_start) % terms.HOURS
            # as of the purpose's hour terms
            getattr(departure, EXPECTED[measure][0])[r, m, h] += shift * departure.time_scale[r]
            continue
        r = settings.purposes.index(purpose)
        if measure == "same_district_shares":
            for values in _location_values(coefficients, settings.usual_location[r], purpose):
                if "same_district" in values:
                    values["same_district"] += shift
        elif measure in DISTANCES:
            for term in _distance_terms(coefficients, settings.usual_location[r], purpose):
                _forms.scale(term, math.exp(-exponent[i] * shift))  # (model / target) ** exponent
        elif measure == "tour_rates":
            section = coefficients.tour_frequency[purpose]
            if category != "all" and category not in settings.person_types:
                column, _, district = category.rpartition("=")
                district_shifts.setdefault((purpose, column), {})[float(district)] = shift
                continue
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
            # Hour terms enter as term / time_scale, so time_scale * ln(target / model) is the Newton step
            shift *= departure.time_scale[r]
            h = category if measure == "tour_durations" else (category - settings.day_start) % terms.HOURS
            for name in EXPECTED[measure]:  # both legs for the hours of trips
                getattr(departure, name)[r, h] += shift
                getattr(departure, f"{name}_pt")[r, :, h] += shift
    _adjust_districts(ctx, district_shifts, rated, everyone, homes)
    # Relative to the base alternative, no car
    constant = coefficients.car_ownership["terms"]["constant"]
    constant[:] = (np.array(constant) + car_shift - car_shift[0]).tolist()


# Move the district constants of each purpose. A district's rate is moved by its own shift, so less what the
# constant has moved. But where every person lives in a district with a target, and `all` or every person type has one
# too, which sets the level, the districts move by their shifts less the mean one over persons.
def _adjust_districts(
    ctx: ModelContext, shifts: dict[tuple, dict], rated: dict[str, set], everyone: dict, homes: dict
) -> None:
    for (purpose, column), own in shifts.items():
        persons = {d: int(np.count_nonzero(_persons(ctx, f"{column}={d}", homes))) for d in own}
        kinds = rated.get(purpose, set())
        levelled = "all" in kinds or kinds >= set(ctx.settings.person_types)
        if levelled and sum(persons.values()) == len(ctx.population.person_id):
            level = sum(persons[d] * shift for d, shift in own.items()) / sum(persons.values())
        else:
            level = everyone.get(purpose, 0.0)
        columns = ctx.coefficients.tour_frequency[purpose]["zone_columns"]
        values = columns.setdefault(column, {"form": "categories", "values": {}})["values"]
        for district, shift in own.items():
            values[district] = values.get(district, 0.0) + shift - level


# Whether a mode parks at lots with a capacity, every open one of which that some zone has as a candidate has a price
def _lots_full(ctx: ModelContext, m: int) -> bool:
    table, stations = ctx.settings._mode_table, ctx.stations
    if not (table.parked[m] and table.capacity[m]):
        return False
    a = np.flatnonzero(table.parked).tolist().index(m)  # its row of the lots
    capacity, price = np.atleast_2d(stations.capacity)[a], np.atleast_2d(stations.shadow_price)[a]
    used = np.isin(np.arange(len(capacity)), stations.candidates[table.names[m]])
    return bool((price[(capacity > 0) & used] < 0).all())


# A purpose's location entries, those of its usual location if it has one, each with the values of its segments
def _location_values(coefficients: Coefficients, usual: str | None, purpose: str) -> list[dict]:
    if usual == "work":
        entries = [coefficients.work_location["commute"]]
    elif usual == "school":
        entries = list(coefficients.school_location["levels"].values())
    else:
        entries = [coefficients.tour_destination[purpose]]
    return [values for entry in entries for values in (entry, *entry["segments"]["values"].values())]


# The distance and time terms that move a purpose's mean tour distance
def _distance_terms(coefficients: Coefficients, usual: str | None, purpose: str) -> list[dict]:
    own = _location_values(coefficients, usual, purpose)
    return [values[name] for values in own for name in IMPEDANCES if name in values]


# d ln(tour rate) / d constant of a purpose's chain of binary logits (of the persons of a category), from the
# share q of persons taking each link: the mean over the tours of the sum of 1 - q up to the tour's instance. The
# category is that of a `tour_rates` target
def _sensitivity(ctx: ModelContext, purpose: str, category: str, homes: dict) -> float:
    settings, population, tours = ctx.settings, ctx.population, ctx.tours
    r = settings.purposes.index(purpose)
    usual = settings.usual_location[r]
    eligible = frequency.usual_zone(ctx, usual) >= 0 if usual else np.ones(len(population.person_id), bool)
    eligible &= _persons(ctx, category, homes)
    of_purpose = (tours.purpose == r) & eligible[tours.person_index]
    counts = np.bincount(tours.instance[of_purpose])[1:]  # tours of each instance
    taking = counts / np.maximum(np.concatenate([[np.count_nonzero(eligible)], counts[:-1]]), 1)
    return float(np.sum(counts * np.cumsum(1 - taking)) / max(counts.sum(), 1))
