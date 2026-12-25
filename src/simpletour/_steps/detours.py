"""Step 7: stops on the way out and back, their number, purpose and zone."""

from __future__ import annotations

from itertools import pairwise

import numpy as np

from simpletour import _keys as keys
from simpletour import _terms as terms
from simpletour._context import ModelContext
from simpletour._data.containers import Tours
from simpletour._engine import _choice, _detour, _rng
from simpletour._steps.common import zone_constants

_LEGS = ("outbound", "return")
# Rows of the impedance factor stack, and the row of each tour mode (-1: park-and-ride and kiss-and-ride make no stops)
_CAR, _TRANSIT, _WALK, _BIKE = range(4)
_ROW_OF_MODE = np.array([_CAR, _CAR, _TRANSIT, -1, -1, _WALK, _BIKE], np.int8)
# Of each factor row, the class of the stop frequency terms: 0 car, 1 transit, 2 active
_CLASS_OF_ROW = np.array([0, 1, 2, 2], np.int8)


def run(ctx: ModelContext) -> None:
    """Choose the stops of every tour and write their purposes and zones to `ctx.tours`"""
    tours = ctx.tours
    tour, leg = _stop_legs(ctx, tours)
    purpose = _stop_purposes(ctx, tours, tour, leg)
    found = purpose >= 0  # not on a leg without stop purposes
    tour, leg, purpose = tour[found], leg[found], purpose[found]
    zone = _stop_zones(ctx, tours, tour, leg, purpose)
    fields = (
        (tours.stop_out_purpose, tours.stop_out_zone),
        (tours.stop_ret_purpose, tours.stop_ret_zone),
    )
    for code, (purposes, zones) in enumerate(fields):
        purposes[:] = -1
        zones[:] = -1
        chosen = (leg == code) & (zone >= 0)  # a stop without any available zone is dropped
        purposes[tour[chosen]] = purpose[chosen]
        zones[tour[chosen]] = zone[chosen]


def _keys(ctx: ModelContext, tours: Tours, rows: np.ndarray, step: int, leg: np.ndarray | None = None) -> np.ndarray:
    return _rng.chooser_keys(
        ctx.settings.seed,
        step,
        ctx.population.person_id[tours.person_index[rows]],
        ctx.settings.purpose_codes[tours.purpose[rows]],
        tours.instance[rows],
        None if leg is None else leg + 1,
    )


# Stop frequency choice -> tour row and leg (0 outbound, 1 return) of every stop
def _stop_legs(ctx: ModelContext, tours: Tours) -> tuple[np.ndarray, np.ndarray]:
    rows = np.flatnonzero(_ROW_OF_MODE[tours.mode] >= 0)
    frequency = ctx.coefficients.detours["frequency"]

    def term(name: str) -> np.ndarray:  # (purposes, 1, 1, [none, outbound, return, both])
        return np.array([frequency[p][name] for p in ctx.settings.purposes])[:, None, None]

    # Utilities by purpose, tour duration in hours and mode class: few distinct rows for millions of tours
    hours = np.arange(terms.HOURS)[:, None, None]
    mode_class = np.arange(3)[:, None]
    table = term("constant") + term("duration") * hours
    table = table + term("transit") * (mode_class == 1)
    table += term("active") * (mode_class == 2)
    V = table[
        tours.purpose[rows], tours.ret_hour[rows] - tours.out_hour[rows], _CLASS_OF_ROW[_ROW_OF_MODE[tours.mode[rows]]]
    ]
    chosen = _choice.mnl_choose(V, _keys(ctx, tours, rows, keys.STOP_FREQUENCY), _rng.alt_keys(np.arange(4)))
    out, ret = rows[chosen & 1 > 0], rows[chosen & 2 > 0]
    return np.concatenate([out, ret]), np.repeat(np.array([0, 1], np.int8), [len(out), len(ret)])


def _stop_purposes(ctx: ModelContext, tours: Tours, tour: np.ndarray, leg: np.ndarray) -> np.ndarray:
    purposes = ctx.settings.purposes
    table = ctx.coefficients.detours["purpose"]
    share = np.array([[[table[t][name].get(s, 0.0) for s in purposes] for name in _LEGS] for t in purposes])
    with np.errstate(divide="ignore"):
        V = np.log(share)[tours.purpose[tour], leg]
    chooser = _keys(ctx, tours, tour, keys.STOP_PURPOSE, leg)
    return _choice.mnl_choose(V, chooser, _rng.alt_keys(ctx.settings.purpose_codes))


# out = exp(beta * impedance) where available and 0 elsewhere, and its transpose; impedance may be out itself
def _fill(out: np.ndarray, out_t: np.ndarray, impedance: np.ndarray, beta: float, available: np.ndarray) -> None:
    with np.errstate(invalid="ignore"):  # 0 * inf
        np.multiply(impedance, beta, out=out)
    np.exp(out, out=out)
    out[~available] = 0
    _detour.transpose(out, out_t)


# Zone index of every stop, -1 when no zone is available
def _stop_zones(ctx: ModelContext, tours: Tours, tour: np.ndarray, leg: np.ndarray, purpose: np.ndarray) -> np.ndarray:
    settings, skims = ctx.settings, ctx.skims
    location = ctx.coefficients.detours["location"]
    beta = location["impedance"]
    n_zones = len(ctx.landuse.zone_ids)
    tour_destination = ctx.coefficients.tour_destination  # whose zone constants also apply to stops of the purpose
    size = np.array(
        [
            ctx.landuse.size(location["size"].get(name, {}))
            * np.exp(zone_constants(ctx.landuse, tour_destination.get(name)))
            for name in settings.purposes
        ]
    )

    outbound = leg == 0
    home, destination = tours.origin[tour], tours.destination[tour]
    origin = np.where(outbound, home, destination)
    end = np.where(outbound, destination, home)
    period = np.where(outbound, tours.out_period[tour], tours.ret_period[tour])
    row = _ROW_OF_MODE[tours.mode[tour]].astype(np.int32)
    chooser = _keys(ctx, tours, tour, keys.STOP_LOCATION, leg)
    alt = _rng.alt_keys(ctx.landuse.zone_ids)

    factors = np.empty((4, n_zones, n_zones), np.float32)
    factors_t = np.empty_like(factors)
    los = dict(zip(terms.LOS_PARAMS, settings.los_params.astype(np.float32), strict=True))
    for name, mode_row, distance in (("walk", _WALK, skims.active[0]), ("bike", _BIKE, skims.active[1])):
        within = distance <= los[f"max_{name}_km"]  # on each of the two legs, as for a tour
        _fill(factors[mode_row], factors_t[mode_row], distance, beta[name], within)

    # By period, then factor row and origin so that the kernel reads the factor rows in order
    order = np.argsort((period.astype(np.int64) * 4 + row) * n_zones + origin)
    bounds = np.searchsorted(period[order], np.arange(len(settings.periods) + 1))
    zone = np.empty(len(tour), np.int32)
    for p, (start, stop) in enumerate(pairwise(bounds)):
        if start == stop:
            continue
        time = skims.road[p, 0]
        _fill(factors[_CAR], factors_t[_CAR], time, beta["car"], np.isfinite(time))
        ivt, wait, walk, boardings = skims.transit[settings.transit_period_of[p]]
        total = np.add(ivt, wait, out=factors[_TRANSIT])
        total += walk
        _fill(factors[_TRANSIT], factors_t[_TRANSIT], total, beta["transit"], boardings > 0)
        # There is no intrazonal transit: a transit tour walks to a stop in its own origin or destination zone
        for matrix in (factors[_TRANSIT], factors_t[_TRANSIT]):
            np.fill_diagonal(matrix, np.diagonal(factors[_WALK]))
        now = order[start:stop]
        zone[now] = _detour.choose_stops(
            chooser[now], origin[now], end[now], row[now], purpose[now], factors, factors_t, size, alt
        )
    return zone
