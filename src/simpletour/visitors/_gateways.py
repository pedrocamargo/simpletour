"""Arrivals and departures: the trips between a gateway and the lodging zone, and their mode.

The mode is that of the departure-time and mode choice of a tour from the lodging zone to the gateway, with the utility
of `gateway_purpose`, the constants and modes of the gateway and no parking; the trip is its leg from the gateway
(arrival) or to it (departure). Where the gateway has hours, both legs leave at the party's, so that the mode is that of
the level of service then.

A party of a `gateway_car` segment with a car picked it up at its gateway, and returns it there: it takes a car_driver
mode where the gateway has one. The others can't be car drivers there, unless the gateway has no other mode.
"""

from __future__ import annotations

import copy
import dataclasses
from typing import TYPE_CHECKING

import numpy as np

from simpletour import _terms as terms
from simpletour import _trips
from simpletour._data.containers import Tours, Trips
from simpletour._steps import cars, departure_mode, logsums
from simpletour.visitors._files import LEGS

if TYPE_CHECKING:
    from collections.abc import Sequence

    import pandas as pd

    from simpletour._context import ModelContext
    from simpletour.visitors._files import Visitors


def _drives(ctx: ModelContext) -> np.ndarray:
    """bool by party: whether it drives to and from a gateway, in the car that it picked up there"""
    return (ctx.population.hh_columns["gateway_car"] != 0) & (ctx.segment > 0)


def _context(
    ctx: ModelContext, visitors: Visitors, g: int, leg: int, persons: np.ndarray, hour: int, drive: bool
) -> ModelContext:
    """`ctx` with the coefficients of one gateway and direction, and a tour of each of `persons` to the gateway; both
    legs of the tours leave at `hour`, from day_start, unless it is -1; with `drive`, they are car drivers"""
    settings, coefficients = ctx.settings, ctx.coefficients.departure_mode
    gateway = list(visitors.gateways.values())[g]
    r = settings.purposes.index(visitors.gateway_purpose)
    asc, mode_terms = coefficients.asc.copy(), coefficients.mode_terms.copy()
    asc[r] = -np.inf  # a mode that the gateway doesn't have
    for mode, constant in gateway["modes"].items():
        asc[r, :, settings._mode_table.names.index(mode)] = constant
    drivers = settings._mode_table.kind == terms.KINDS.index("car_driver")
    found = drivers[[settings._mode_table.names.index(mode) for mode in gateway["modes"]]]
    if found.any() and (drive or not found.all()):  # where all are car driver, every party chooses among them
        asc[r][:, drivers != drive] = -np.inf
    mode_terms[r, terms.MODE_TERMS.index("parking_share")] = 0.0

    out = copy.copy(ctx)
    hours = {}
    if hour >= 0:
        closed = np.where(np.arange(terms.HOURS) == hour, 0.0, -np.inf)
        for name in ("out_hour", "out_hour_pt", "ret_hour", "ret_hour_pt"):
            hours[name] = getattr(coefficients, name).copy()
            hours[name][r] += closed
    own = dataclasses.replace(coefficients, asc=asc, mode_terms=mode_terms, **hours)
    out.coefficients = dataclasses.replace(ctx.coefficients, departure_mode=own)
    # Draws apart from those of the tours, by gateway and direction
    seed = (settings.seed + (2 * g + leg + 1) * 0x9E3779B97F4A7C15) % 2**64
    out.settings = dataclasses.replace(settings, seed=seed)

    population = ctx.population
    tours = Tours.empty(len(persons))
    tours.person_index[:] = persons
    tours.household_index[:] = population.household_index[persons]
    tours.purpose[:] = r
    tours.instance[:] = 1
    tours.origin[:] = population.home_zone[tours.household_index]
    tours.destination[:] = ctx.landuse.index(np.array([gateway["zone"]]))[0]
    tours.tour_id[:] = population.person_id[persons] * 100 + leg + 1
    out.tours = tours
    return out


def choose(ctx: ModelContext, visitors: Visitors, parties: pd.DataFrame) -> Trips:
    """The gateway trips of the parties that arrive or leave

    Their `tour_index` is the party's index, `leg` 0 for an arrival and 1 for a departure, and `purpose` and
    `dest_purpose` follow the model's purposes: arrival and departure, and the lodging and the gateway.
    """
    settings = ctx.settings
    classes, n = _trips._mode_classes(settings._mode_table), len(settings.purposes)
    chunks = [Trips.empty(0)]
    drives = _drives(ctx)
    for g, name in enumerate(visitors.gateways):
        for leg, direction in enumerate(LEGS):
            persons = np.flatnonzero(parties[f"{direction}_gateway"] == name)
            given = parties[f"{direction}_hour"].to_numpy()[persons]
            own_drive = drives[persons]
            # -1: the choice draws the hour
            for at, drive in np.unique(np.column_stack([given, own_drive]), axis=0).tolist():
                own = _context(ctx, visitors, g, leg, persons[(given == at) & (own_drive == drive)], at, bool(drive))
                departure_mode.run(own)
                tours = own.tours
                hour = tours.ret_hour if leg == 0 else tours.out_hour
                ends = tours.origin, tours.destination
                fixed = np.full(len(tours), n + leg, np.int8)
                chunks.append(
                    Trips(
                        trip_id=ctx.population.person_id[tours.person_index] * 1000 + leg + 1,
                        tour_index=tours.person_index,
                        leg=np.full(len(tours), leg, np.int8),
                        origin=ends[1 - leg],
                        destination=ends[leg],
                        period=settings._hour_period[hour],
                        hour=hour,
                        mode=tours.mode,
                        purpose=fixed,
                        dest_purpose=fixed,
                        assignment_class=classes[tours.mode, 1],
                    )
                )
    out = Trips(*(np.concatenate([getattr(c, f.name) for c in chunks]) for f in dataclasses.fields(Trips)))
    return out.take(np.argsort(out.trip_id, kind="stable"))


def travelling(ctx: ModelContext, leg: int) -> ModelContext:
    """`ctx` as if every party arrived (leg 0) or left (1) on the day, with the cars that each then has"""
    if (purpose := ctx.settings._accessibility_purpose) >= 0:  # which car ownership reads, whoever travels
        logsums.accessibility(ctx, purpose)
    population, name = ctx.population, ("arriving", "departing")[leg]
    columns = population.hh_columns | {name: np.ones(len(population.household_id))}
    out = copy.copy(ctx)
    out.population = dataclasses.replace(population, hh_columns=columns)
    cars.run(out)
    return out


def expected(ctx: ModelContext, visitors: Visitors, g: int, leg: int, groups: Sequence[np.ndarray]) -> np.ndarray:
    """float64 (groups, modes): the expected parties of each group that would take each mode, were all to travel"""
    persons = np.flatnonzero(np.any(groups, axis=0))
    weights = list(visitors.gateways.values())[g][f"{LEGS[leg]}_hours"]
    hours = {-1: 1.0} if weights is None else {h: w / weights.sum() for h, w in enumerate(weights.tolist()) if w}
    r = ctx.settings.purposes.index(visitors.gateway_purpose)
    drives = _drives(ctx)[persons]
    found = []
    for drive in np.unique(drives).tolist():
        for hour, share in hours.items():
            own = _context(ctx, visitors, g, leg, persons[drives == drive], hour, drive)
            sums = departure_mode.run(own, expected=True, persons=groups)
            found.append(share * np.stack([group["mode"][r] for group in sums]))
    return np.sum(found, axis=0)
