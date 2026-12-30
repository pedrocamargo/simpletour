"""Warnings on implausible parameters: values that load, but that a demand model should hardly have.

A wrongly specified file is an error of the loaders. The scales of the nested logit are among their checks.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd

from simpletour import _forms
from simpletour import _terms as terms
from simpletour._data.centroids import Stations, read_centroids
from simpletour._data.landuse import LandUse
from simpletour._data.settings import Coefficients, Settings, load_zone_fares, wfh_tiers
from simpletour._steps.common import size_utility
from simpletour._views import _read

WAIT_WALK_RATIOS = (1.0, 4.0)  # a minute waiting or walking is valued above a minute riding, but not many times over
MAX_BOARDING_MINUTES = 30.0  # a boarding worth half an hour of riding would all but rule out transfers
SHARES = (0.0, 1.0)  # a tour or a car passenger pays from none to all of a cost
MAX_CONSTANT = 10.0  # a constant of 10 multiplies the odds of a mode by 22,000
MAX_SHIFT = 4.0  # a shift of 4 multiplies or divides the odds of a tour by 55
MAX_DISTANCE_KM = 50.0  # beyond nearly all tours of a small or medium city
MAX_TIME_MINUTES = 90.0  # of road travel, likewise
MAX_SAME_DISTRICT = 3.0  # it multiplies the odds of the home district's zones by 20
MAX_LOGSUM = 1.0  # above it, a destination choice is not consistent with utility maximisation
MIN_SCALE = 0.1  # below it, the single precision of the destination logsums loses accuracy
ELASTICITIES = (0.0, 1.0)  # of cost with respect to income and distance

TRANSIT_KINDS = ("transit", "park_and_ride", "kiss_and_ride", "bike_and_ride")  # with transit legs
DRIVER_KINDS = ("car_driver", "park_and_ride")  # need a car and a driver
# The kinds of mode that each time term of `utility` enters
TIME_TERM_KINDS = {
    "car_time": ("car_driver",),
    "car_passenger_time": ("car_passenger",),
    "transit_ivt": TRANSIT_KINDS,
    "transit_wait": TRANSIT_KINDS,
    "transit_walk": TRANSIT_KINDS,
    "access_car_time": ("park_and_ride", "kiss_and_ride"),
    "walk_time": ("walk",),
    "bike_time": ("bike", "bike_and_ride"),
}
# The kinds of mode of the stops that each impedance coefficient of `stops.yml` places; station access makes none
STOP_KINDS = {
    "car": ("car_driver", "car_passenger"),
    "transit": ("transit",),
    "walk": ("walk",),
    "bike": ("bike",),
}
# What the stations of each kind of station access are called
STATIONS = {
    "park_and_ride": "park-and-ride lot",
    "kiss_and_ride": "kiss-and-ride station",
    "bike_and_ride": "bike-and-ride lot",
}
SEGMENTS = ("without a car", "with fewer cars than adults", "with a car per adult")
# The terms of the location choices in what their zones are away: the farthest value checked, its name and unit
IMPEDANCES = {"distance": (MAX_DISTANCE_KM, "distance", "km"), "time": (MAX_TIME_MINUTES, "road time", "min")}

Row = tuple[str, str, object, str]  # file, key, value, message


def check_model(settings_path: str | Path, *, population: bool = True) -> pd.DataFrame:
    """Warnings on parameters of a model that load but are implausible

    Reads the settings file, its land use, centroids and coefficient files. A wrongly specified file raises a ValueError
    that names the file and the key, as does a station-access mode without stations. The Checking a model page of the
    documentation lists what is warned of.

    Parameters
    ----------
    settings_path : str or Path
        The model's settings file.
    population : bool, default True
        Also check that the household and person columns that the coefficient files name are complete numbers, which
        reads those tables. Without it, only the model's own files are read.

    Returns
    -------
    pandas.DataFrame
        One row per warning, none for a model without any: `file`; `key`, the key path in the file, such as
        `utility.work.cost`; `value`; and `message`, what the value implies. Values are checked as each purpose applies
        them, so one set for `all` purposes gives a row for every purpose.
    """
    from simpletour.visitors import _files, _model  # which import this module

    if _files.is_visitor_settings(path := Path(settings_path).resolve()):
        settings = _files.load_visitor_settings(path)
        landuse = LandUse.read(settings.landuse_sources)
        coefficients = _model.VisitorModel._read(settings, landuse)[1]
    else:
        settings, landuse, coefficients = _read(settings_path, population)
    _, stations = read_centroids(settings.centroids_path, landuse.zone_ids, settings._mode_table, settings.file)
    load_zone_fares(settings, landuse, stations)  # for its errors
    return _warnings(Path(settings_path).name, settings, landuse, stations, coefficients)


def _warnings(
    settings_file: str, settings: Settings, landuse: LandUse, stations: Stations, coefficients: Coefficients
) -> pd.DataFrame:
    """`check_model` of a loaded model, whose `stations` serve each station-access mode of its mode table"""
    rows = [
        *_scales(settings, coefficients),
        *_utility(settings, coefficients),
        *_constants(settings, coefficients),
        *_destinations(settings, landuse, coefficients),
        *_work_from_home(settings, coefficients),
        *_frequency(settings, coefficients),
        *_stops(settings, coefficients),
        *_stations(settings_file, settings, stations),
        *_transit_groups(settings_file, settings),
        *_parking(settings_file, settings, landuse, coefficients),
    ]
    # object: `value` stays as the file gives it, an integer as an integer
    return pd.DataFrame(rows, columns=["file", "key", "value", "message"], dtype=object)


def _modes(settings: Settings) -> dict[str, str]:
    """The kind of each mode of the model, by name in table order"""
    table = settings._mode_table
    return {name: terms.KINDS[kind] for name, kind in zip(table.names, table.kind, strict=True)}


# The scales of the period pairs and, with station access, of the choice of lot or station
def _scales(settings: Settings, coefficients: Coefficients) -> Iterator[Row]:
    scales = {"time_scale": coefficients.departure_mode.time_scale}
    if any(settings._mode_table.stations):
        scales["lot_scale"] = coefficients.departure_mode.lot_scale
    for name, values in scales.items():
        for purpose, value in zip(settings.purposes, values.tolist(), strict=True):
            if value < MIN_SCALE:
                message = f"below {MIN_SCALE:g}, the destination logsums, computed in single precision, lose accuracy"
                yield "departure_mode.yml", f"nesting.{purpose}.{name}", value, message


# The level of service coefficients of departure time and mode, and the values of time that they imply
def _utility(settings: Settings, coefficients: Coefficients) -> Iterator[Row]:
    modes = _modes(settings)
    values = coefficients.departure_mode.mode_terms.tolist()
    costs = coefficients.departure_mode.cost_by_band.tolist()
    for purpose, row, by_band in zip(settings.purposes, values, costs, strict=True):
        utility = dict(zip(terms.MODE_TERMS, row, strict=True))
        for term, message in _terms_of_utility(modes, utility):
            yield "departure_mode.yml", f"utility.{purpose}.{term}", utility[term], message
        if _priced(modes) and (found := _money(by_band, utility["log_cost"])):
            yield "departure_mode.yml", f"utility.{purpose}.cost", *found


def _priced(modes: dict[str, str]) -> bool:
    return bool(set(modes.values()) - {"walk", "bike"})


# The first cost, of the income bands of a purpose, whose marginal utility of money is not below 0 at every payment, and
# what it implies: it is cost + log_cost / (1 + payment), so from cost + log_cost at 0 to cost
def _money(by_band: list[float], log_cost: float) -> tuple[float, str] | None:
    wrong = [band for band, cost in enumerate(by_band) if cost > 0 or cost + log_cost >= 0]
    if not wrong:
        return None
    cost = by_band[wrong[0]]
    message = "a higher cost makes a mode more attractive" if cost or log_cost else "cost doesn't affect choices"
    if len(wrong) < len(by_band):
        message += f" in income band {', '.join(str(band + 1) for band in wrong)}"
    return cost, message


# The implausible terms of one purpose, with what each implies, for the kinds of the modes by name
def _terms_of_utility(modes: dict[str, str], utility: dict[str, float]) -> Iterator[tuple[str, str]]:
    kinds = set(modes.values())
    transit = kinds.intersection(TRANSIT_KINDS)
    for term, of_term in TIME_TERM_KINDS.items():
        used = ", ".join(mode for mode, kind in modes.items() if kind in of_term)
        if used and utility[term] > 0:
            yield term, f"more time makes the mode more attractive: {used}"
        elif used and utility[term] == 0:
            yield term, f"time doesn't affect the choice of {used}"
    priced = _priced(modes)
    if priced and utility["log_cost"] > 0:
        yield "log_cost", "a higher cost makes a mode more attractive"
    low, high = ELASTICITIES
    if priced and not low <= (elasticity := utility["cost_income_elasticity"]) <= high:
        message = f"not in [{low:g}, {high:g}]: the value of time goes as income to the power of {elasticity:g}"
        yield "cost_income_elasticity", message
    if priced and not low <= (elasticity := utility["cost_distance_elasticity"]) < high:
        message = f"not in [{low:g}, {high:g}): the value of time goes as distance to the power of {elasticity:g}"
        yield "cost_distance_elasticity", message
    if transit and utility["transit_boarding"] > 0:
        yield "transit_boarding", "more boardings make transit more attractive"
    low, high = SHARES
    if "car_driver" in kinds and not low <= utility["parking_share"] <= high:
        yield "parking_share", f"a car driver pays {utility['parking_share']:g} times the parking cost"
    if "car_passenger" in kinds and not low <= utility["passenger_cost_share"] <= high:
        share = utility["passenger_cost_share"]
        yield "passenger_cost_share", f"a car passenger pays {share:g} times the operating cost and tolls"

    ivt = utility["transit_ivt"]
    if not transit or ivt >= 0:
        return
    low, high = WAIT_WALK_RATIOS
    for term, activity in (("transit_wait", "waiting"), ("transit_walk", "walking")):
        ratio = utility[term] / ivt
        if utility[term] < 0 and not low <= ratio <= high:
            yield term, f"a minute {activity} counts as {ratio:.2g} minutes in vehicle, outside {low:g} to {high:g}"
    minutes = utility["transit_boarding"] / ivt
    if minutes > MAX_BOARDING_MINUTES:
        yield "transit_boarding", f"a boarding counts as {minutes:.0f} minutes in vehicle"


def _constants(settings: Settings, coefficients: Coefficients) -> Iterator[Row]:
    modes = _modes(settings)
    asc = coefficients.departure_mode.asc  # purpose, segment, mode in table order
    for purpose, by_segment in zip(settings.purposes, asc.tolist(), strict=True):
        for segment, (households, constants) in enumerate(zip(SEGMENTS, by_segment, strict=True)):
            for (mode, kind), value in zip(modes.items(), constants, strict=True):
                if segment == 0 and kind in DRIVER_KINDS:  # not available without a car
                    continue
                if abs(value) > MAX_CONSTANT:
                    effect = "forces" if value > 0 else "removes"
                    message = f"all but {effect} {mode} for households {households}"
                    yield "departure_mode.yml", f"constants.{purpose}.{mode}", value, message


# Work, school and tour destinations: distance and time terms, logsum coefficients and size terms
def _destinations(settings: Settings, landuse: LandUse, coefficients: Coefficients) -> Iterator[Row]:
    # (file, key of the choice, its coefficients, {key of a size term: (weights, column a zone needs to be open)})
    choices = []
    if "work" in settings.usual_location:
        commute = coefficients.work_location["commute"]
        sizes = {f"commute.sector_size.{s}": (commute["sector_size"][s], f"emp_{s}") for s in settings.sectors}
        choices.append(("work_location.yml", "commute", commute, sizes))
    if "school" in settings.usual_location:
        for level in settings.school_levels:
            entry = coefficients.school_location["levels"][level]
            sizes = {f"levels.{level}.size": (entry["size"], f"enrol_{level}")}
            choices.append(("school_location.yml", f"levels.{level}", entry, sizes))
    for purpose, entry in coefficients.tour_destination.items():
        choices.append(("tour_destination.yml", purpose, entry, {f"{purpose}.size": (entry["size"], None)}))

    for file, key, entry, sizes in choices:
        yield from _impedances(file, key, entry)
        logsum = entry["logsum"]
        if not 0 < logsum <= MAX_LOGSUM:
            if logsum > 0:
                message = f"above {MAX_LOGSUM:g}, the choice is not consistent with utility maximisation"
            elif logsum < 0:
                message = "destinations that are easier to reach are less attractive"
            else:
                message = "the travel times and costs of the modes don't affect the destination"
            yield file, f"{key}.logsum", logsum, message
        if (scale := entry["size_scale"]) > 1:
            message = "above 1, the choice is not consistent with utility maximisation"
            yield file, f"{key}.size_scale", scale, message
        for size_key, (weights, column) in sizes.items():
            sized = np.isfinite(size_utility(landuse, entry, weights))
            for name, value in weights.items():
                if value < 0:  # size_form separate
                    yield file, f"{size_key}.{name}", value, f"zones with more {name} are less attractive"
            if not sized.any():
                yield file, size_key, weights, "no zone can be chosen: its land-use columns total 0"
            elif column and not sized[landuse.column(column) > 0].any():
                yield file, size_key, weights, f"no zone can be chosen: none with a size has {column} above 0"


# The distance and road time terms of a location choice, and those of its segments, which replace them
def _impedances(file: str, key: str, entry: dict) -> Iterator[Row]:
    segments = entry["segments"]["values"].items()
    for path, own in [(key, entry), *((f"{key}.segments.values.{name}", values) for name, values in segments)]:
        applied = {name: own.get(name, entry[name]) for name in IMPEDANCES}
        if all(_forms.is_zero(term) for term in applied.values()):
            message = "no distance term: distance acts only through the logsum"
            yield file, f"{path}.distance", _forms.plain(applied["distance"]), message
        for name, checked in IMPEDANCES.items():
            if name not in own:
                continue
            labels = [None, *own[name]["values"]] if own[name]["form"] == "by" else [None]
            for label, (_, term) in zip(labels, _forms.parts(own[name]), strict=True):
                if message := _farther_preferred(term, *checked):
                    of_code = "" if label is None else f".values.{label}"
                    yield file, f"{path}.{name}{of_code}", _forms.plain(term), message
        if abs(value := own.get("same_district", 0.0)) > MAX_SAME_DISTRICT:
            message = f"multiplies the odds of the zones of the home district by {math.exp(value):.3g}"
            yield file, f"{path}.same_district", value, message
    for a, b, value in entry["district_pairs"]:
        if abs(value) > MAX_SAME_DISTRICT:
            message = f"multiplies the odds of the zones of district {b} from district {a} by {math.exp(value):.3g}"
            yield file, f"{key}.district_pairs", value, message


# What a term implies when its utility rises somewhere from 0 to `most`, and `subject` is what grows with it
def _farther_preferred(term: dict, most: float, variable: str, unit: str, subject="farther zones") -> str | None:
    x = np.linspace(0, most, round(10 * most) + 1)
    with np.errstate(divide="ignore"):  # a log of 0, with a shift of 0
        rises = np.diff(_forms.evaluate(term, x, check=False)) > 1e-12
    ends = x[np.flatnonzero(np.diff(np.concatenate([[False], rises, [False]])))].tolist()
    ranges = []
    for low, high in zip(ends[::2], ends[1::2], strict=True):
        if low == 0 and high == most:
            return f"{subject} are more attractive at every {variable} up to {most:g} {unit}"
        if low == 0:
            ranges.append(f"up to {high:.3g} {unit}")
        elif high == most:
            ranges.append(f"beyond {low:.3g} {unit}")
        else:
            ranges.append(f"from {low:.3g} to {high:.3g} {unit}")
    return f"{subject} are more attractive {' and '.join(ranges)}" if ranges else None


# The changes of a term of a logsum, of the forms linear, spline and bands, between its knots or edges and one beyond
# each end, which give its shape
def _logsum_steps(term: dict) -> np.ndarray:
    points = term.get("knots") or term.get("edges") or [0.0]
    return np.diff(_forms.evaluate(term, np.array([points[0] - 1, *points, points[-1] + 1])))


def _work_from_home(settings: Settings, coefficients: Coefficients) -> Iterator[Row]:
    for name, tier in wfh_tiers(coefficients.work_location["work_from_home"]).items():
        key = "work_from_home" if name == "home" else f"work_from_home.hybrid.{name}"
        term = tier["commute_logsum"]
        rises = any((_logsum_steps(part) > 1e-12).any() for _, part in _forms.parts(term))
        if "work" in settings.usual_location and rises:
            message = "the easier the commute, the more workers work from home"
            yield "work_location.yml", f"{key}.commute_logsum", _forms.plain(term), message


def _frequency(settings: Settings, coefficients: Coefficients) -> Iterator[Row]:
    file = "tour_frequency.yml"
    so_far = np.arange(settings._max_tours.sum() + 1)  # the tours of the earlier purposes
    for purpose, section in coefficients.tour_frequency.items():
        for person_type, shift in section["person_type"].items():
            if abs(shift) >= MAX_SHIFT:
                message = f"multiplies the odds of a tour by {math.exp(shift):.3g}"
                yield file, f"{purpose}.person_type.{person_type}", shift, message
        for _, term in _forms.parts(section["tours_so_far"]):
            with np.errstate(divide="ignore"):  # a log of 0, with a shift of 0
                rise = np.diff(_forms.evaluate(term, so_far)).max(initial=0.0)
            if rise > 1e-12:
                message = f"a tour of an earlier purpose multiplies the odds of a tour by up to {math.exp(rise):.3g}"
                yield file, f"{purpose}.tours_so_far", _forms.plain(term), message
        for _, term in _forms.parts(section["accessibility"]):
            if (_logsum_steps(term) < -1e-12).any():
                message = "the more accessible the home zone, the fewer the tours"
                yield file, f"{purpose}.accessibility", _forms.plain(term), message


def _stops(settings: Settings, coefficients: Coefficients) -> Iterator[Row]:
    kinds = set(_modes(settings).values())
    for group, term in coefficients.stops["location"]["impedance"].items():
        if not kinds.intersection(STOP_KINDS[group]):
            continue
        most, _, unit = IMPEDANCES["distance" if group in ("walk", "bike") else "time"]
        if _forms.is_zero(term):
            message = f"the length of the detour doesn't affect where {group} tours stop"
            yield "stops.yml", f"location.impedance.{group}", 0.0, message
        elif message := _farther_preferred(term, most, "detour", unit, f"longer detours of {group} tours"):
            yield "stops.yml", f"location.impedance.{group}", _forms.plain(term), message


def _stations(settings_file: str, settings: Settings, stations: Stations) -> Iterator[Row]:
    table = settings._mode_table
    for m in np.flatnonzero(table.candidates):  # the station-access modes
        mode, kind, candidates = table.names[m], terms.KINDS[table.kind[m]], int(table.candidates[m])
        count = int(stations.serves[mode].sum())
        if candidates > count:
            message = f"more than the {count} {STATIONS[kind]}s, so every zone has them all as candidates"
            yield settings_file, f"modes.{mode}.candidates", candidates, message


# The transit groups of `transit_groups` whose skims no mode takes; one group may be that of a model without transit
def _transit_groups(settings_file: str, settings: Settings) -> Iterator[Row]:
    table = settings._mode_table
    for g, group in enumerate(table.transit_groups):
        if len(table.transit_groups) > 1 and g not in table.transit:
            yield settings_file, "transit_groups", group, "no mode takes its skims, which the model holds all the same"


# The hourly charge and the free share of skims, where the settings give them
def _parking(settings_file: str, settings: Settings, landuse: LandUse, coefficients: Coefficients) -> Iterator[Row]:
    rate_column, column = settings.parking_rate_column, settings.parking_cap_column
    if rate_column and column:
        rate, cap = landuse.column(rate_column), landuse.column(column)
        low = landuse.zone_ids[(cap > 0) & (cap <= rate)]
        if low.size:
            message = f"the cap is at most one hour's rate, so all tours pay it, at {low.size} zones: zone_id {low[0]}"
            yield settings_file, "skims.parking_cap_column", column, message
    if not (column := settings.free_parking_column):
        return
    if "work" not in settings.usual_location:
        message = "no purpose's usual location is work, so nobody parks free"
        yield settings_file, "skims.free_parking_column", column, message
        return
    p = settings.usual_location.index("work")
    share = coefficients.departure_mode.mode_terms[p, terms.MODE_TERMS.index("parking_share")]
    if share < 1:
        message = f"utility.{settings.purposes[p]}.parking_share is below 1: the employer's part is counted twice"
        yield settings_file, "skims.free_parking_column", column, message
