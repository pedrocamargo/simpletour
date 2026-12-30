"""Destination logsums of the departure-time and mode choice, and what the steps keep from them.

The steps ask for a purpose's logsums when they reach it (`need`), which holds those of a group of purposes at a time:
as many as fit in the settings' `logsum_memory`, in the order that the steps need them, so that each purpose is computed
once per run. What later steps read is kept until the tours have their destinations: the accessibility of each purpose
without a usual location, and the logsums at the usual work and school zones when their purpose's logsums go before
car ownership and tour frequency have read them.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

import numpy as np

from simpletour import _terms as terms
from simpletour._engine import _departure_mode
from simpletour._steps import destination, parking
from simpletour._steps.departure_mode import (
    band_income_factors,
    distance_terms,
    station_candidates,
    zone_terms,
    zone_terms_by_segment,
)

if TYPE_CHECKING:
    from simpletour._context import ModelContext


def plan(ctx: ModelContext) -> list[tuple[int, ...]]:
    """The groups of purposes whose logsums are computed together, in the order that the steps need them

    Where the long-term decisions are loaded, the purposes come in the order of the settings, that of the tours.
    Otherwise the purposes with a usual location come first, then the others, each in the order of the settings, and
    the accessibility purpose and the purposes without a usual location before it are one unit: its logsums are read
    before car ownership and again when its tours choose their destinations, after the tour frequency of those before
    it. Consecutive units share a group while their arrays fit `logsum_memory`; a unit that doesn't fit is split, and a
    group holds at least one purpose. A model with no cars yet reads the accessibility purpose's logsums first, and
    those of the usual purposes then replace them unless they share a group: it then comes first by itself.
    """
    settings = ctx.settings
    usual = [[i] for i, role in enumerate(settings.usual_location) if role]
    others = [i for i, role in enumerate(settings.usual_location) if not role]
    access = settings._accessibility_purpose
    if ctx.fixed_long_term:
        units = [[i] for i in range(len(settings.usual_location))]
    elif access < 0:
        units = usual + [[i] for i in others]
    else:
        units = usual + [[i for i in others if i <= access]] + [[i] for i in others if i > access]
    zones = len(ctx.landuse.zone_ids)
    room = max(1, int(settings.logsum_memory * 2**30 // (zones * _segments(ctx) * zones * 4)))  # purposes
    groups: list[list[int]] = []
    for unit in units:
        if not groups or len(groups[-1]) + len(unit) > room:
            groups.append([])
        for purpose in unit:
            if len(groups[-1]) == room:  # of a unit that doesn't fit
                groups.append([])
            groups[-1].append(purpose)
    if access >= 0 and not ctx.fixed_long_term and not ctx.segment.size:
        held = next(group for group in groups if access in group)
        if not all(unit[0] in held for unit in usual):
            groups.insert(0, [access])
    return [tuple(group) for group in groups]


def need(ctx: ModelContext, purpose: int) -> int:
    """The position of a purpose in `ctx.logsums`, computing the logsums of its group of the `plan` unless they are held

    The groups share one buffer, of the size of the largest, which later groups and runs reuse. The logsums at the usual
    zones that later steps read (`ctx.usual_logsum` None) are kept before the group that holds them goes.
    """
    if purpose not in ctx.logsum_purposes:
        for usual, kept in list(ctx.usual_logsum.items()):
            if kept is None and ctx.settings.usual_location.index(usual) in ctx.logsum_purposes:
                keep_usual(ctx, usual)
        groups = plan(ctx)
        group = next(group for group in groups if purpose in group)
        zones, segments = len(ctx.landuse.zone_ids), _segments(ctx)
        size = zones * segments * zones
        ctx.logsum_purposes = ()
        if ctx.logsum_buffer.size < max(map(len, groups)) * size:
            ctx.logsums = ctx.logsum_buffer = np.empty(0, np.float32)  # the old buffer goes before the new one comes
            ctx.logsum_buffer = np.empty(max(map(len, groups)) * size, np.float32)
        ctx.logsums = ctx.logsum_buffer[: len(group) * size].reshape(zones, len(group), segments, zones)
        coefficients = ctx.coefficients.departure_mode
        rows = list(group)
        arrays = {name: value[rows] for name, value in vars(coefficients).items() if isinstance(value, np.ndarray)}
        zonal = zone_terms(ctx)  # the same for every purpose
        _departure_mode.destination_logsums(
            ctx.skims,
            dataclasses.replace(coefficients, **arrays),  # the kernel takes the purposes from the coefficients
            ctx.stations,
            station_candidates(ctx.stations, ctx.settings._mode_table),
            ctx.settings,
            ctx.landuse.column(ctx.settings.parking_cost_column),
            ctx.logsums,
            ctx.zone_fares,
            parking=parking.zones(ctx),
            free_share=parking.free_share(ctx, group),
            band_scale=band_income_factors(ctx, arrays["mode_terms"]),
            zone_terms=None if zonal is None else np.broadcast_to(zonal, (len(rows), *zonal.shape)),
            zone_segment_terms=zone_terms_by_segment(ctx),
            distance_terms=distance_terms(ctx),
        )
        ctx.logsum_purposes = group
    return ctx.logsum_purposes.index(purpose)


def reset(ctx: ModelContext) -> None:
    """Drop the logsums that are held and what was kept from them; their memory stays for the next ones"""
    ctx.logsum_purposes = ()
    ctx.usual_logsum.clear()
    ctx.accessibility.clear()
    ctx.term_accessibility.clear()


def accessibility(ctx: ModelContext, purpose: int) -> np.ndarray:
    """The accessibility of a purpose without a usual location (`destination.accessibility`), float64 [Z, segments]

    Computed from the purpose's logsums the first time, with that of each term segment other than of car sufficiency,
    and kept until the tours have their destinations.
    """
    if purpose not in ctx.accessibility:
        need(ctx, purpose)
        values = destination.accessibility(ctx, purpose, by_term_segment=True)
        ctx.accessibility[purpose] = values[0]
        if len(values) > 1:
            ctx.term_accessibility[purpose] = values
    return ctx.accessibility[purpose]


def chooser_accessibility(
    ctx: ModelContext,
    purpose: int,
    zone: np.ndarray,
    segment: np.ndarray,
    persons: np.ndarray | None = None,
    households: np.ndarray | None = None,
) -> np.ndarray:
    """The kept `accessibility` of a purpose from `zone` in logsum `segment`, float64, with the distance and time terms
    of the term segment of the `households` or `persons` (`destination.term_segment`)"""
    entry = ctx.coefficients.tour_destination[ctx.settings.purposes[purpose]]
    terms = destination.term_segment(ctx, entry, persons=persons, households=households)
    if isinstance(terms, int):
        return ctx.accessibility[purpose][zone, segment]
    return ctx.term_accessibility[purpose][terms, zone, segment]


def keep_usual(ctx: ModelContext, usual: str) -> None:
    """Keep the logsums at the usual zones of `usual`, "work" or "school", of the purpose whose tours go there

    `ctx.usual_logsum[usual]`, float32 (persons with such a zone, car sufficiencies): with the person's VoT band, fare
    class and age, for each car sufficiency that the household may have.
    """
    position = need(ctx, ctx.settings.usual_location.index(usual))
    zone = _zones(ctx, usual)
    persons = np.flatnonzero(zone >= 0)
    population, (zones, held, segments, _) = ctx.population, ctx.logsums.shape
    home, destination = population.home_zone[population.household_index[persons]], zone[persons]
    at = (home * held + position).astype(np.int64) * segments  # the first row of each person's block of segments
    with_car = ctx.person_segment(np.ones(len(population.household_id), np.int8), persons)  # of car sufficiency 1
    flat = ctx.logsums.reshape(-1)
    table = np.empty((persons.size, terms.N_SEGMENTS), np.float32)
    # car sufficiency 0 takes the first of the person's five segments, 2 the one after that of 1
    for sufficiency, segment in enumerate((with_car - with_car % terms.N_LOGSUM_SEGMENTS, with_car, with_car + 1)):
        table[:, sufficiency] = flat[(at + segment) * zones + destination]
    ctx.usual_logsum[usual] = table


def at_usual_zone(ctx: ModelContext, usual: str, segment: np.ndarray, persons: np.ndarray) -> np.ndarray:
    """The logsum at the usual zone of `usual` of each of `persons`, who have one, float32

    With the car sufficiency `segment` of every household; from the kept logsums (`keep_usual`), or else from those of
    the purpose, which must be held.
    """
    zone, kept = _zones(ctx, usual), ctx.usual_logsum.get(usual)
    household = ctx.population.household_index[persons]
    if kept is not None:
        return kept[(np.cumsum(zone >= 0) - 1)[persons], segment[household]]
    position = ctx.logsum_purposes.index(ctx.settings.usual_location.index(usual))
    home = ctx.population.home_zone[household]
    return ctx.logsums[home, position, ctx.person_segment(segment, persons), zone[persons]]


def _zones(ctx: ModelContext, usual: str) -> np.ndarray:
    return ctx.work_zone if usual == "work" else ctx.school_zone


def _segments(ctx: ModelContext) -> int:
    return ctx.bands * len(ctx.settings._fares) * terms.N_LOGSUM_SEGMENTS
