"""The summary of a run, the comparison of a scenario with its base, and the elasticities of the model."""

from __future__ import annotations

import dataclasses
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from simpletour import _terms as terms
from simpletour._steps import parking

if TYPE_CHECKING:
    from simpletour._context import ModelContext
    from simpletour._model import DemandModel

KEYS = ("purpose", "mode", "period")  # what a summary is by, and compare groups by
MEASURES = ("tours", "trips", "person_km", "vehicle_km", "parking_paid")
TESTS = ("car_time", "car_cost", "toll", "parking_cost", "transit_fare", "transit_time", "transit_wait")
# The tests that change one field of the skims, between zones and to and from stations
SKIM_TESTS = {
    "car_time": ("road", terms.ROAD_FIELDS.index("time")),
    "toll": ("road", terms.ROAD_FIELDS.index("toll")),
    "transit_time": ("transit", terms.TRANSIT_FIELDS.index("ivt")),
    "transit_wait": ("transit", terms.TRANSIT_FIELDS.index("wait")),
}
# What the steps replace in the context, which elasticities puts back
CHOICES = (
    "work_zone",
    "school_zone",
    "wfh_tier",
    "cars",
    "segment",
    "fixed_long_term",
    "current_shadow_prices",
    "tours",
    "trips",
    "expected_departure",
)


def summary(ctx: ModelContext) -> pd.DataFrame:
    """The table of `DemandModel.summary`, from one pass over the tours and trips"""
    table, tours, trips = ctx.settings.mode_table, ctx.tours, ctx.trips
    names = (ctx.settings.purposes, table.names, [period.name for period in ctx.settings.periods])
    shape = tuple(map(len, names))

    def total(purpose, mode, period, weights=None) -> np.ndarray:
        cell = np.ravel_multi_index((purpose, mode, period), shape)
        return np.bincount(cell, weights, np.prod(shape))

    km = _trip_km(ctx)
    by_trip = trips.purpose, trips.mode, trips.period
    frame = pd.MultiIndex.from_product(names, names=KEYS).to_frame(index=False)
    frame["tours"] = total(tours.purpose, tours.mode, tours.out_period)
    frame["trips"] = total(*by_trip)
    frame["person_km"] = total(*by_trip, km)
    frame["vehicle_km"] = total(*by_trip, _vehicle_km(ctx, km))
    frame["parking_paid"] = total(tours.purpose, tours.mode, tours.out_period, parking.paid(ctx, tours))
    return frame


def compare(
    base: DemandModel | pd.DataFrame | str | Path,
    scenario: DemandModel | pd.DataFrame | str | Path,
    by: Sequence[str] = ("mode",),
) -> pd.DataFrame:
    """Tours, trips, distances and parking payments of a scenario against its base, by groups

    A scenario that loads the base's long-term decisions and shares its seed differs from it only where utilities
    changed, so the changes are the scenario's effect and not the difference of two samples.

    Parameters
    ----------
    base, scenario : DemandModel, pandas.DataFrame, str or Path
        A model, whose `summary` this takes, a summary table, or a summary file of `write_outputs`.
    by : sequence of str
        Any of `purpose`, `mode` and `period`; none for one row.

    Returns
    -------
    pandas.DataFrame
        One row per group of `by`: the groups, then `<measure>_base`, `<measure>_scenario` and `<measure>_change` for
        `tours`, `trips`, `person_km`, `vehicle_km` and `parking_paid`. A group that one run doesn't have counts 0
        there.
    """
    if unknown := [key for key in by if key not in KEYS]:
        raise ValueError(f"by: unknown {unknown[0]!r}; expected any of {', '.join(KEYS)}")
    keys, parts = list(by), []
    for side, run in (("base", base), ("scenario", scenario)):
        if isinstance(run, str | Path):
            table = pd.read_parquet(run)
        else:
            table = run if isinstance(run, pd.DataFrame) else run.summary()
        parts.append(table[keys].assign(**{f"{measure}_{side}": table[measure] for measure in MEASURES}))
    both = pd.concat(parts, ignore_index=True)  # NaN in the columns of the other side, which sum to 0
    groups = both.groupby(keys or np.zeros(len(both), np.int8), sort=False).sum().reset_index(drop=not keys)
    for measure in MEASURES:
        groups[f"{measure}_change"] = groups[f"{measure}_scenario"] - groups[f"{measure}_base"]
    return groups[keys + [f"{measure}_{side}" for measure in MEASURES for side in ("base", "scenario", "change")]]


def elasticities(
    model: DemandModel, tests: Sequence[str] | None = None, change: float = 0.1, long_term: bool = False
) -> pd.DataFrame:
    """The arc elasticities of the model's choices to its level of service and prices, on fixed skims

    Each test changes one input by the factor `1 + change`, runs the short-term steps and takes the summary. The base
    is the same steps on the unchanged inputs, and every run starts from the same lot prices and long-term decisions,
    so that only the changed input differs. Where lot prices still move, the base is therefore not exactly the summary
    of the run before. The skims are fixed: these are the demand model's own responses, without the change of
    congestion, so a test with feedback is a scenario run and [](`~simpletour.compare`). The model ends as it began:
    its skims, settings, land use, long-term decisions, shadow and lot prices, tours and trips.

    Parameters
    ----------
    model : DemandModel
        A model that has run.
    tests : list of str, optional
        Any of the following, all by default. A test of something that the model doesn't have is skipped.

        - `car_time`: road times, between zones and to and from stations.
        - `car_cost`: `operating_cost_per_km`.
        - `toll`: road tolls.
        - `parking_cost`: the land use's parking cost column, and its hourly rate and cap.
        - `transit_fare`: every fare, those between fare zones included.
        - `transit_time`: transit in-vehicle time.
        - `transit_wait`: transit waiting time, the effect of headways.
    change : float
        The relative change of each input.
    long_term : bool
        False holds the usual locations, the tiers of work from home and the cars: a short-run elasticity. True makes
        the long-term decisions again under each change.

    Returns
    -------
    pandas.DataFrame
        One row per test, measure (`tours`, `trips`, `person_km`, `vehicle_km` and, where anything is paid,
        `parking_paid`) and mode, with `all` for the modes together: `test`, `measure`, `mode`, `base`, `scenario` and
        `elasticity = ln(scenario / base) / ln(1 + change)`, NaN where the base is 0.
    """
    tests = TESTS if tests is None else tuple(tests)
    if unknown := [test for test in tests if test not in TESTS]:
        raise ValueError(f"tests: unknown {unknown[0]!r}; expected any of {', '.join(TESTS)}")
    model._ready()  # the candidate stations and their lot prices exist before they are saved
    ctx = model._context
    choices = {name: getattr(ctx, name) for name in CHOICES}
    shadow_prices = {name: price.copy() for name, price in ctx.shadow_prices.items()}  # which the steps move in place
    lot_prices = ctx.stations.shadow_price.copy()

    def restore() -> None:
        for name, value in choices.items():
            setattr(ctx, name, value)
        ctx.shadow_prices = {name: price.copy() for name, price in shadow_prices.items()}
        ctx.stations.shadow_price[...] = lot_prices

    def run() -> pd.DataFrame:  # the measures by mode, and of all modes
        restore()
        if long_term:
            model.long_term_decisions()
        model.short_term_decisions()
        by_mode = model.summary().groupby("mode", sort=False)[list(MEASURES)].sum()
        by_mode.loc["all"] = by_mode.sum()
        return by_mode

    records = []
    try:
        base = run()
        # A model without parking charges has no payments to respond
        measures = [measure for measure in MEASURES if measure != "parking_paid" or base.loc["all", measure]]
        for test in tests:
            if not _applies(ctx, test):
                continue
            with _changed(ctx, test, 1.0 + change):
                scenario = run()
            for measure in measures:
                rows = zip(base.index, base[measure], scenario[measure], strict=True)
                records += [(test, measure, *row) for row in rows]
    finally:
        restore()
    result = pd.DataFrame(records, columns=["test", "measure", "mode", "base", "scenario"])
    result = result.astype({"base": np.float64, "scenario": np.float64})
    with np.errstate(divide="ignore", invalid="ignore"):
        elasticity = np.log(result["scenario"] / result["base"]) / np.log1p(change)
    result["elasticity"] = elasticity.where(result["base"] > 0)
    return result


def _trip_km(ctx: ModelContext) -> np.ndarray:
    """The distance of every trip: by road in its period, or the walk or bike distance for a walk or bike mode"""
    trips = ctx.trips
    origin, destination = trips.origin, trips.destination
    km = _road_km(ctx, trips.period, origin, destination)
    kind = ctx.settings.mode_table.kind[trips.mode]
    for name in ("walk", "bike"):  # whose trips are all between zones
        at = kind == terms.KINDS.index(name)
        km[at] = ctx.skims.active[terms.ACTIVE_FIELDS.index(f"{name}_distance"), origin[at], destination[at]]
    return km


def _vehicle_km(ctx: ModelContext, km: np.ndarray) -> np.ndarray:
    """The vehicle distance of every trip, of its distance `km`, as the trip matrices hold the trips

    That of the trips in an assignment class that a car_driver mode feeds. A kiss-and-ride trip between home and the
    station has that of its driver instead, there and back, where the mode's access class is such a class.
    """
    table, trips = ctx.settings.mode_table, ctx.trips
    driven = table.assignment[table.kind == terms.KINDS.index("car_driver")]
    driven = driven[driven > 0]
    vehicle_km = np.where(np.isin(trips.assign_class, driven), km, 0.0)
    access = np.where(table.kind == terms.KINDS.index("kiss_and_ride"), table.access_assignment, 0)
    # Towards the station (a centroid after the zones) on the way out, from it on the way back
    at_home_end = (trips.leg == 0) == (trips.destination >= len(ctx.landuse.zone_ids))
    at = np.isin(access[trips.mode], driven) & at_home_end
    vehicle_km[at] = km[at] + _road_km(ctx, trips.period[at], trips.destination[at], trips.origin[at])
    return vehicle_km


def _road_km(ctx: ModelContext, period: np.ndarray, origin: np.ndarray, destination: np.ndarray) -> np.ndarray:
    """The road distance between centroids, each zone to zone, zone to station or station to zone"""
    skims = ctx.skims
    zones = len(ctx.landuse.zone_ids)
    station = np.zeros(len(ctx.centroid_ids), np.int32)  # the station of each centroid that is one
    station[ctx.stations.index] = np.arange(len(ctx.stations.index))
    to_station, from_station = destination >= zones, origin >= zones
    field = terms.ROAD_FIELDS.index("distance")
    km = np.empty(len(origin))
    at = ~(to_station | from_station)
    km[at] = skims.road[period[at], field, origin[at], destination[at]]
    at = to_station
    km[at] = skims.road_zs[period[at], field, origin[at], station[destination[at]]]
    at = from_station
    km[at] = skims.road_sz[period[at], field, station[origin[at]], destination[at]]
    return km


def _applies(ctx: ModelContext, test: str) -> bool:
    """Whether the model has what a test changes"""
    if test.startswith("transit_"):
        return bool((ctx.settings.mode_table.transit >= 0).any())
    if test == "parking_cost":
        cost = ctx.landuse.column(ctx.settings.parking_cost_column)
        return bool(cost.any()) or parking.zones(ctx) is not None
    if test == "toll":
        tolls = (array[:, field] for array, field in _fields(ctx, test))
        return any(((toll != 0) & np.isfinite(toll)).any() for toll in tolls)
    return True


def _fields(ctx: ModelContext, test: str) -> list[tuple[np.ndarray, int]]:
    """The skim arrays and the field of them that a test changes; none for a test of something else"""
    if test not in SKIM_TESTS:
        return []
    name, field = SKIM_TESTS[test]
    return [(getattr(ctx.skims, name + block), field) for block in ("", "_zs", "_sz")]


@contextmanager
def _changed(ctx: ModelContext, test: str, factor: float) -> Generator[None]:
    """The input of a test times `factor`, and then as it was, from copies

    The version of the skims goes up both times, so that the logsums follow.
    """
    settings, zone_fares, columns = ctx.settings, ctx.zone_fares, ctx.landuse.columns
    priced = settings.parking_cost_column, settings.parking_rate_column, settings.parking_cap_column
    prices = {name: columns[name] for name in priced if name is not None}
    fields = _fields(ctx, test)
    copies = [array[:, field].copy() for array, field in fields]
    try:
        for array, field in fields:
            array[:, field] *= factor
        if test == "car_cost":
            los = settings.los_params.copy()
            los[terms.LOS_PARAMS.index("operating_cost_per_km")] *= factor
            ctx.settings = dataclasses.replace(settings, los_params=los)
        elif test == "parking_cost":
            columns.update({name: price * factor for name, price in prices.items()})
        elif test == "transit_fare":
            ctx.settings = dataclasses.replace(settings, fares=settings.fares * factor)
            if zone_fares is not None:
                ctx.zone_fares = dataclasses.replace(zone_fares, fare=zone_fares.fare * factor)
        ctx.skims.version += 1
        yield
    finally:
        for (array, field), copy in zip(fields, copies, strict=True):
            array[:, field] = copy
        ctx.settings, ctx.zone_fares = settings, zone_fares
        columns.update(prices)
        ctx.skims.version += 1
