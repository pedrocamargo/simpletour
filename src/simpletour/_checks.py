"""Warnings on implausible parameters: values that load, but that a demand model should hardly have.

A wrongly specified file is an error of the loaders. The scales of the nested logit are among their checks.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from pathlib import Path

import pandas as pd

from simpletour import _terms as terms
from simpletour._data.centroids import Stations, read_centroids
from simpletour._data.landuse import LandUse
from simpletour._data.settings import Coefficients, Settings, load_zone_fares, wfh_tiers
from simpletour._views import _read

WAIT_WALK_RATIOS = (1.0, 4.0)  # a minute waiting or walking is valued above a minute riding, but not many times over
MAX_BOARDING_MINUTES = 30.0  # a boarding worth half an hour of riding would all but rule out transfers
SHARES = (0.0, 1.0)  # a tour or a car passenger pays from none to all of a cost
MAX_CONSTANT = 10.0  # a constant of 10 multiplies the odds of a mode by 22,000
MAX_SHIFT = 4.0  # a shift of 4 multiplies or divides the odds of a tour by 55
MAX_DISTANCE_KM = 50.0  # beyond nearly all tours of a small or medium city
MAX_LOGSUM = 1.0  # above it, a destination choice is not consistent with utility maximisation
MIN_SCALE = 0.1  # below it, the single precision of the destination logsums loses accuracy

# The modes that each time term of `utility` enters
TIME_TERM_MODES = {
    "car_time": ("car_driver",),
    "car_passenger_time": ("car_passenger",),
    "transit_ivt": terms.TRANSIT_MODES,
    "transit_wait": terms.TRANSIT_MODES,
    "transit_walk": terms.TRANSIT_MODES,
    "access_car_time": ("pnr", "knr"),
    "walk_time": ("walk",),
    "bike_time": ("bike",),
}
# The modes of the stops that each impedance coefficient of `detours.yml` places
STOP_MODES = {
    "car": ("car_driver", "car_passenger"),
    "transit": ("walk_transit",),
    "walk": ("walk",),
    "bike": ("bike",),
}
SEGMENTS = ("without a car", "with fewer cars than adults", "with a car per adult")

Row = tuple[str, str, object, str]  # file, key, value, message


def check_model(settings_path: str | Path, population: bool = True) -> pd.DataFrame:
    """Warnings on parameters of a model that load but are implausible

    Reads the settings file, its land use, centroids and coefficient files. A wrongly specified file raises a ValueError
    that names the file and the key. The Checking a model page of the documentation lists what is warned of.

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
    settings, landuse, coefficients = _read(settings_path, population)
    _, stations = read_centroids(settings.centroids_path, landuse.zone_ids)
    load_zone_fares(settings, landuse, stations)  # for its errors
    return _warnings(Path(settings_path).name, settings, landuse, stations, coefficients)


def _warnings(
    settings_file: str, settings: Settings, landuse: LandUse, stations: Stations, coefficients: Coefficients
) -> pd.DataFrame:
    """`check_model` of a loaded model"""
    rows = [
        *_scales(settings, coefficients),
        *_utility(settings, coefficients),
        *_constants(settings, coefficients),
        *_destinations(settings, landuse, coefficients),
        *_work_from_home(settings, coefficients),
        *_frequency(coefficients),
        *_stops(settings, coefficients),
        *_stations(settings_file, settings, stations),
    ]
    # object: `value` stays as the file gives it, an integer as an integer
    return pd.DataFrame(rows, columns=["file", "key", "value", "message"], dtype=object)


# The scales of the period pairs and, with park-and-ride or kiss-and-ride, of the choice of lot or station
def _scales(settings: Settings, coefficients: Coefficients) -> Iterator[Row]:
    scales = {"time_scale": coefficients.departure_mode.time_scale}
    if {"pnr", "knr"}.intersection(settings.modes):
        scales["lot_scale"] = coefficients.departure_mode.lot_scale
    for name, values in scales.items():
        for purpose, value in zip(settings.purposes, values.tolist(), strict=True):
            if value < MIN_SCALE:
                message = f"below {MIN_SCALE:g}, the destination logsums, computed in single precision, lose accuracy"
                yield "departure_mode.yml", f"nesting.{purpose}.{name}", value, message


# The level of service coefficients of departure time and mode, and the values of time that they imply
def _utility(settings: Settings, coefficients: Coefficients) -> Iterator[Row]:
    values = coefficients.departure_mode.mode_terms.tolist()
    for purpose, row in zip(settings.purposes, values, strict=True):
        utility = dict(zip(terms.MODE_TERMS, row, strict=True))
        for term, message in _terms_of_utility(set(settings.modes), utility):
            yield "departure_mode.yml", f"utility.{purpose}.{term}", utility[term], message


# The implausible terms of one purpose, with what each implies
def _terms_of_utility(enabled: set[str], utility: dict[str, float]) -> Iterator[tuple[str, str]]:
    transit = enabled.intersection(terms.TRANSIT_MODES)
    for term, modes in TIME_TERM_MODES.items():
        used = ", ".join(mode for mode in modes if mode in enabled)
        if used and utility[term] > 0:
            yield term, f"more time makes the mode more attractive: {used}"
        elif used and utility[term] == 0:
            yield term, f"time doesn't affect the choice of {used}"
    if enabled - {"walk", "bike"} and utility["cost"] >= 0:
        yield "cost", "a higher cost makes a mode more attractive" if utility["cost"] else "cost doesn't affect choices"
    if transit and utility["transit_boarding"] > 0:
        yield "transit_boarding", "more boardings make transit more attractive"
    low, high = SHARES
    if "car_driver" in enabled and not low <= utility["parking_share"] <= high:
        yield "parking_share", f"a car driver pays {utility['parking_share']:g} times the parking cost"
    if "car_passenger" in enabled and not low <= utility["passenger_cost_share"] <= high:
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
    for purpose, by_segment in zip(settings.purposes, coefficients.departure_mode.asc.tolist(), strict=True):
        for segment, (households, constants) in enumerate(zip(SEGMENTS, by_segment, strict=True)):
            for mode in settings.modes:
                value = constants[terms.MODES.index(mode)]
                if segment == 0 and mode in ("car_driver", "pnr"):  # not available without a car
                    continue
                if abs(value) > MAX_CONSTANT:
                    effect = "forces" if value > 0 else "removes"
                    message = f"all but {effect} {mode} for households {households}"
                    yield "departure_mode.yml", f"constants.{purpose}.{mode}", value, message


# Work, school and tour destinations: distance terms, logsum coefficients and size terms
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
        if message := _distance_effect(**entry["distance"]):
            yield file, f"{key}.distance", entry["distance"], message
        logsum = entry["logsum"]
        if not 0 < logsum <= MAX_LOGSUM:
            if logsum > 0:
                message = f"above {MAX_LOGSUM:g}, the choice is not consistent with utility maximisation"
            elif logsum < 0:
                message = "destinations that are easier to reach are less attractive"
            else:
                message = "the travel times and costs of the modes don't affect the destination"
            yield file, f"{key}.logsum", logsum, message
        for size_key, (weights, column) in sizes.items():
            sized = landuse.size(weights) > 0
            if not sized.any():
                yield file, size_key, weights, "no zone can be chosen: its land-use columns total 0"
            elif column and not sized[landuse.column(column) > 0].any():
                yield file, size_key, weights, f"no zone can be chosen: none with a size has {column} above 0"


# What distance terms imply when utility doesn't fall with distance everywhere up to MAX_DISTANCE_KM
def _distance_effect(linear: float, log: float) -> str | None:
    if linear == 0 and log == 0:
        return "no distance term: distance acts only through the logsum"
    # The slope, linear + log / (1 + d), is monotonic in the distance d
    near, far = linear + log > 0, linear + log / (1 + MAX_DISTANCE_KM) > 0
    if near and far:
        return f"farther zones are more attractive at every distance up to {MAX_DISTANCE_KM:g} km"
    if near or far:
        side = "up to" if near else "beyond"
        return f"farther zones are more attractive {side} {-log / linear - 1:.2g} km"
    return None


def _work_from_home(settings: Settings, coefficients: Coefficients) -> Iterator[Row]:
    for name, tier in wfh_tiers(coefficients.work_location["work_from_home"]).items():
        key = "work_from_home" if name == "home" else f"work_from_home.hybrid.{name}"
        if "work" in settings.usual_location and tier["commute_logsum"] > 0:
            message = "the easier the commute, the more workers work from home"
            yield "work_location.yml", f"{key}.commute_logsum", tier["commute_logsum"], message


def _frequency(coefficients: Coefficients) -> Iterator[Row]:
    file = "tour_frequency.yml"
    for purpose, section in coefficients.tour_frequency.items():
        for person_type, shift in section["person_type"].items():
            if abs(shift) >= MAX_SHIFT:
                message = f"multiplies the odds of a tour by {math.exp(shift):.3g}"
                yield file, f"{purpose}.person_type.{person_type}", shift, message
        if (value := section["tours_so_far"]) > 0:
            message = f"each tour of an earlier purpose multiplies the odds of a tour by {math.exp(value):.3g}"
            yield file, f"{purpose}.tours_so_far", value, message
        if (value := section["accessibility"]) < 0:
            yield file, f"{purpose}.accessibility", value, "the more accessible the home zone, the fewer the tours"


def _stops(settings: Settings, coefficients: Coefficients) -> Iterator[Row]:
    for group, value in coefficients.detours["location"]["impedance"].items():
        if value == 0 and set(STOP_MODES[group]).intersection(settings.modes):  # positive ones don't load
            message = f"the length of the detour doesn't affect where {group} tours stop"
            yield "detours.yml", f"location.impedance.{group}", value, message


def _stations(settings_file: str, settings: Settings, stations: Stations) -> Iterator[Row]:
    for mode, serves, candidates, station in (
        ("pnr", stations.pnr, settings.pnr_candidates, "park-and-ride lot"),
        ("knr", stations.knr, settings.knr_candidates, "kiss-and-ride station"),
    ):
        count = int(serves.sum())
        if mode in settings.modes and not count:
            message = f"no {station} (a centroid with {mode} = 1), so DemandModel won't load the model"
            yield settings_file, "modes", mode, message
        elif mode in settings.modes and candidates > count:
            message = f"more than the {count} {station}s, so every zone has them all as candidates"
            yield settings_file, f"transit_access.{mode}_candidates", candidates, message
