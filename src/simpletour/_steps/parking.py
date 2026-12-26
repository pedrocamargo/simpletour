"""Parking at the destination of a tour: the zones' hourly rate and cap, and the workers who park free."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

from simpletour import _keys as keys
from simpletour import _terms as terms
from simpletour._engine import _rng

if TYPE_CHECKING:
    from simpletour._context import ModelContext
    from simpletour._data.containers import Tours

# The land use is read at each call: the elasticities change its columns in place


def zones(ctx: ModelContext) -> tuple[np.ndarray, np.ndarray] | None:
    """The hourly rate of every zone and the most a tour pays of it, inf without a cap; None where no zone has a rate"""
    settings, landuse = ctx.settings, ctx.landuse
    if settings.parking_rate_column is None:
        return None
    rate = landuse.column(settings.parking_rate_column)
    if not rate.any():
        return None
    column = settings.parking_cap_column
    cap = landuse.column(column) if column else np.zeros_like(rate)
    return rate, np.where(cap > 0, cap, np.inf)


def free_share(ctx: ModelContext, purposes: Sequence[int]) -> np.ndarray | None:
    """The share of the car drivers of each of `purposes` who pay no parking at each zone, float64 (purposes, zones)

    The zones' share on the rows of the purpose whose tours go to work, 0 on the others; None where all are 0.
    """
    column = ctx.settings.free_parking_column
    if column is None:
        return None
    work = [ctx.settings.usual_location[purpose] == "work" for purpose in purposes]
    share = np.outer(work, ctx.landuse.column(column))
    return share if share.any() else None


def free(ctx: ModelContext) -> np.ndarray:
    """Who pays no parking at work, bool by person

    A keyed draw against the share of their work zone, the same in every run, so that a higher share only adds free
    parkers; a `free_parking` of 0 or 1 in the persons table takes its place. A worker with no zone and no answer pays.
    """
    population, column = ctx.population, ctx.settings.free_parking_column
    result = np.zeros(len(population.person_id), bool)
    if column is None:
        return result
    workers = np.flatnonzero(ctx.work_zone >= 0)
    chooser = _rng.chooser_keys(ctx.settings.seed, keys.FREE_PARKING, population.person_id[workers])
    draw = _rng.uniforms(chooser, _rng.alt_keys(np.zeros(1)))[:, 0]
    result[workers] = draw < ctx.landuse.column(column)[ctx.work_zone[workers]]
    if (given := population.person_columns.get("free_parking")) is not None:  # also for a worker without a zone
        stated = ((given == 0) | (given == 1)) & (population.worker > 0)
        result = np.where(stated, given == 1, result)
    return result


def free_tours(ctx: ModelContext, tours: Tours) -> np.ndarray | None:
    """The tours that pay no parking, the work tours of those who park free, bool by tour; None where there is none"""
    if ctx.settings.free_parking_column is None:
        return None
    work = np.array([role == "work" for role in ctx.settings.usual_location])
    of_tours = work[tours.purpose] & free(ctx)[tours.person_index]
    return of_tours if of_tours.any() else None


def paid(ctx: ModelContext, tours: Tours) -> np.ndarray:
    """What each tour pays for parking, in currency, float64

    A car driver pays `parking_share` of the zone's cost per tour and of its hourly charge for the hours between the
    departures, at least one, up to the cap; 0 for a tour that parks free and for the other modes.
    """
    settings = ctx.settings
    driven = (tours.mode >= 0) & (settings._mode_table.kind[tours.mode] == terms.KINDS.index("car_driver"))
    cost = ctx.landuse.column(settings.parking_cost_column)[tours.destination]
    if (priced := zones(ctx)) is not None:
        rate, cap = (values[tours.destination] for values in priced)
        cost = cost + np.minimum(rate * np.maximum(tours.ret_hour - tours.out_hour, 1), cap)
    if (parks_free := free_tours(ctx, tours)) is not None:
        driven &= ~parks_free
    share = ctx.coefficients.departure_mode.mode_terms[:, terms.MODE_TERMS.index("parking_share")]
    return np.where(driven, share[tours.purpose] * cost, 0.0)
