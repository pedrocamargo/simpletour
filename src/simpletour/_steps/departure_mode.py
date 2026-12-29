"""Steps 5 and 6: departure time and tour mode, with park-and-ride and bike-and-ride lots and kiss-and-ride stations."""

from __future__ import annotations

import copy
import dataclasses
import itertools
import logging
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from simpletour import _forms
from simpletour import _terms as terms
from simpletour._data.containers import OutOfHomeTours
from simpletour._engine import _departure_mode
from simpletour._steps import parking
from simpletour._steps.common import (
    UNREACHABLE_KM,
    income_factor,
    road_matrix,
    term_codes,
    update_shadow_prices,
)

if TYPE_CHECKING:
    from simpletour._context import ModelContext
    from simpletour._data.centroids import Stations
    from simpletour._data.containers import Tours
    from simpletour._data.modes import ModeTable
    from simpletour._data.settings import DepartureModeCoefficients

logger = logging.getLogger(__name__)

_PARK_AND_RIDE = terms.KINDS.index("park_and_ride")
_PARKED = (_PARK_AND_RIDE, terms.KINDS.index("bike_and_ride"))  # the kinds that leave a vehicle at the station
_ESTIMATED = [terms.MODE_TERMS.index(term) for term in terms.ESTIMATED_TERMS]
_ELASTICITY = terms.MODE_TERMS.index("cost_income_elasticity")
_BLOCK_ROWS = 256  # of the matrix of a distance term, evaluated at once


def run(
    ctx: ModelContext, expected: bool = False, by_mode: bool = False, persons: Sequence[np.ndarray] = ()
) -> list[dict[str, np.ndarray]]:
    """Choose the mode, departure periods and hours, and stations of every tour, and price the full lots.

    Takes `ctx.tours` sorted by person, purpose and instance, the order in which a person's tours are scheduled, and
    drops those that have no available mode. Moves `ctx.stations.shadow_price`, from where it is, until the expected use
    of every lot of a parked mode with a capacity is within it; the choices are those at these prices, which the next
    run starts from.

    Parameters
    ----------
    ctx : ModelContext
    expected : bool, optional
        Also set `ctx.expected_departure`, which calibration compares with its targets.
    by_mode : bool, optional
        With `expected`, also its sums by mode and hour, `out_hour_mode` and `ret_hour_mode`.
    persons : sequence of np.ndarray, optional
        With `expected`, masks of the persons of the model whose tours to sum on their own too.

    Returns
    -------
    list of dict
        Of each mask of `persons`, its sums as `ctx.expected_departure`.
    """
    ctx.measures_current = False  # the lot prices move
    settings, tours = ctx.settings, ctx.tours
    candidates, parking_cost, of_tours, hourly_parking, parks_free, cost_scale = _kernel_inputs(ctx, tours)
    coefficients = _by_segment(ctx.coefficients.departure_mode)

    def simulate(rows: np.ndarray | slice) -> dict[str, np.ndarray]:
        return _departure_mode.simulate_tours(
            ctx.skims,
            coefficients,
            ctx.stations,
            candidates,
            settings,
            parking_cost,
            *(None if values is None else values[rows] for values in of_tours),
            expected,
            ctx.zone_fares,
            parking=hourly_parking,
            free_parking=None if parks_free is None else parks_free[rows],
            cost_scale=None if cost_scale is None else cost_scale[rows],
            by_mode=by_mode,
        )

    choices = _price_lots(ctx, simulate, expected, candidates)
    of_persons = []
    for mask in persons:  # the same probabilities, as all the tours of a person are summed or none
        sums = simulate(np.flatnonzero(mask[tours.person_index]))
        of_persons.append({n.removeprefix("expected_"): v for n, v in sums.items() if n.startswith("expected_")})
    ctx.expected_departure = {}
    if expected:
        del choices["expected_pair"]
        names = [name for name in choices if name.startswith("expected_")]
        ctx.expected_departure = {name.removeprefix("expected_"): choices.pop(name) for name in names}
    for name, values in choices.items():
        setattr(tours, name, values)
    found = tours.mode >= 0
    ctx.tours = tours if found.all() else tours.take(found)
    ctx.out_of_home = OutOfHomeTours.empty(0)  # of the earlier tours
    logger.info("Dropped %d of %d tours without an available mode", len(tours) - len(ctx.tours), len(tours))
    return of_persons


def observed(
    ctx: ModelContext, tours: Tours, rows: np.ndarray | slice = slice(None), must_drive: bool = True, paid: bool = False
) -> dict[str, np.ndarray]:
    """The estimation data of observed tours, as `_departure_mode.observed_tours` returns it.

    Parameters
    ----------
    ctx : ModelContext
    tours : Tours
        Sorted as `run` takes them, with the observed `destination`, `mode` (a row of the mode table), `out_hour` and
        `ret_hour`, each -1 where unknown.
    rows : numpy.ndarray or slice, optional
        The tours to return, whole persons: a person's earlier tours take hours from the later ones.
    must_drive : bool, optional
        Close the other modes to the tours that must be by car driver, as `run` does.
    paid : bool, optional
        Split the money terms by what is paid on the way out, back and once a tour.
    """
    tours = tours.take(rows)
    coefficients = _by_segment(ctx.coefficients.departure_mode)
    candidates, parking_cost, of_tours, hourly_parking, parks_free, cost_scale = _kernel_inputs(ctx, tours, must_drive)
    return _departure_mode.observed_tours(
        ctx.skims,
        coefficients,
        _probes(coefficients),
        ctx.stations,
        candidates,
        ctx.settings,
        parking_cost,
        *of_tours,
        tours.mode,
        tours.out_hour,
        tours.ret_hour,
        ctx.zone_fares,
        parking=hourly_parking,
        free_parking=parks_free,
        cost_scale=cost_scale,
        paid=paid,
    )


def departure_segment(ctx: ModelContext, tours: Tours) -> np.ndarray:
    """The row of each tour in the shifts of `segment_departure` (`out_hour_seg`), 0 where its segment has none"""
    coefficients = ctx.coefficients.departure_mode
    by = coefficients.segment_by
    if by is None:
        return np.zeros(len(tours), np.intp)
    if by == "income_band":
        code = ctx.population.income_band[tours.household_index] + 1
    elif by == "car_sufficiency":
        code = ctx.segment[tours.household_index]
    else:
        code = ctx.population.column(by, tours.person_index)
    return pd.Index(coefficients.segment_values, dtype=np.int64).get_indexer(code) + 1


# The coefficients of the tour kernels. With shifts by segment, a person type of theirs is a pair of person type and
# segment: person type * segments + segment (_kernel_inputs)
def _by_segment(coefficients: DepartureModeCoefficients) -> DepartureModeCoefficients:
    if coefficients.segment_by is None:
        return coefficients
    pairs = {}
    for term in ("out_hour", "ret_hour", "duration"):
        values = getattr(coefficients, f"{term}_pt")[:, :, None] + getattr(coefficients, f"{term}_seg")[:, None]
        pairs[f"{term}_pt"] = values.reshape(len(values), -1, terms.HOURS)
    return dataclasses.replace(coefficients, **pairs)


def band_income_factors(ctx: ModelContext, mode_terms: np.ndarray) -> np.ndarray | None:
    """float64 (purposes of `mode_terms`, VoT bands): the income factor of each band's cost coefficients, the mean of
    its households', for the destination logsums; None without `cost_income_elasticity`"""
    if not mode_terms[:, _ELASTICITY].any():
        return None
    income, band = ctx.population.income, ctx.band()
    band = np.zeros(len(income), np.int8) if band is None else band
    households = np.maximum(np.bincount(band, minlength=ctx.bands), 1)
    factors = (income_factor(mode_terms, r, income) for r in range(len(mode_terms)))
    return np.array([np.bincount(band, factor, ctx.bands) / households for factor in factors])


# What the tour kernels take about the tours: the candidate stations, the zones' parking cost, the arrays by tour, from
# person_id to person_terms, the zones' hourly parking, the tours that pay no parking and the income factor of each
# tour's cost coefficients
def _kernel_inputs(
    ctx: ModelContext, tours: Tours, must_drive: bool = True
) -> tuple[list, np.ndarray, tuple, tuple | None, np.ndarray | None, np.ndarray | None]:
    settings, population = ctx.settings, ctx.population
    person = tours.person_index
    person_type = population.person_type[person]
    if ctx.coefficients.departure_mode.segment_by is not None:
        segments = ctx.coefficients.departure_mode.out_hour_seg.shape[1]
        person_type = person_type * segments + departure_segment(ctx, tours)
    of_tours = (
        population.person_id[person],
        tours.purpose,
        tours.instance,
        tours.origin,
        tours.destination,
        person_type,
        ctx.segment[tours.household_index],
        population.age[person] >= settings.driving_age,
        ctx.band(tours.household_index),
        _person_terms(ctx, tours, must_drive),
    )
    parking_cost = ctx.landuse.column(settings.parking_cost_column)
    candidates = station_candidates(ctx.stations, settings._mode_table)
    mode_terms, cost_scale = ctx.coefficients.departure_mode.mode_terms, None
    if mode_terms[:, _ELASTICITY].any():
        cost_scale = income_factor(mode_terms, tours.purpose, population.income[tours.household_index])
    return candidates, parking_cost, of_tours, parking.zones(ctx), parking.free_tours(ctx, tours), cost_scale


# The coefficients that probe the legs (observed_tours): a purpose for every (purpose, estimated term), whose utility
# has that term alone, with the purpose's parking and passenger cost shares and fixed cost parameters
def _probes(coefficients: DepartureModeCoefficients) -> DepartureModeCoefficients:
    n_purposes = len(coefficients.mode_terms)
    of = np.repeat(np.arange(n_purposes), len(_ESTIMATED))  # the purpose of every row
    values = {f.name: getattr(coefficients, f.name) for f in dataclasses.fields(coefficients)}
    arrays = {name: value[of] for name, value in values.items() if isinstance(value, np.ndarray)}
    arrays["mode_terms"][:, _ESTIMATED] = np.tile(np.eye(len(_ESTIMATED)), (n_purposes, 1))
    arrays["cost_by_band"] = arrays["mode_terms"][:, [terms.MODE_TERMS.index("cost")]]
    return dataclasses.replace(coefficients, **arrays)


def station_candidates(stations: Stations, table: ModeTable) -> list[np.ndarray | None]:
    """The candidate stations of every mode of a mode table, as the kernels take them: int32 (zones, k) for a
    station-access mode, its own in `stations`, and None for the other modes"""
    return [stations.candidates.get(name) for name in table.names]


def zone_terms(ctx: ModelContext) -> np.ndarray | None:
    """float64 (modes of the table, zones): the utility that the land-use columns of the coefficient file add to each
    mode by destination, in tours and destination logsums; None when it names no column. Of a `by` term, its own term,
    to which `zone_terms_by_segment` adds"""
    modes, zone_columns = ctx.settings._mode_table.names, ctx.coefficients.departure_mode.zone_columns
    if not any(zone_columns.values()):
        return None
    utility = np.zeros((len(modes), len(ctx.landuse.zone_ids)))
    for mode, columns in zone_columns.items():
        m = modes.index(mode)
        for name, term in columns.items():
            utility[m] += _forms.evaluate(term, ctx.landuse.column(name))
    return utility


def zone_terms_by_segment(ctx: ModelContext) -> np.ndarray | None:
    """float64 (VoT bands, car sufficiencies, modes of the table, zones): what the `by` terms of the `zone_columns`,
    of income band or car sufficiency, add to `zone_terms` in the destination logsums of each; None without them"""
    modes, zone_columns = ctx.settings._mode_table.names, ctx.coefficients.departure_mode.zone_columns
    found = [
        (modes.index(mode), name, term)
        for mode, columns in zone_columns.items()
        for name, term in columns.items()
        if term["form"] == "by"
    ]
    if not found:
        return None
    codes = {
        "income_band": np.arange(ctx.bands)[:, None, None],
        "car_sufficiency": np.arange(terms.N_SEGMENTS)[None, :, None],
    }
    utility = np.zeros((ctx.bands, terms.N_SEGMENTS, len(modes), len(ctx.landuse.zone_ids)))
    for m, name, term in found:
        x = ctx.landuse.column(name)
        utility[:, :, m] += _forms.evaluate(term, x, codes[term["by"]]) - _forms.evaluate(term["term"], x)
    return utility


def distance_terms(ctx: ModelContext) -> dict[int, np.ndarray]:
    """By the row of each mode with a `distance` term: float32 [Z, Z], what it adds to a tour from zone to zone, the
    term at the road km of the leg there plus that of the leg back, 0 for a leg without a road path"""
    modes, distance, out = ctx.settings._mode_table.names, ctx.coefficients.departure_mode.distance, {}
    for mode in ctx.mode_distance.keys() - distance.keys():  # whose term is gone
        del ctx.mode_distance[mode]
    for mode, term in distance.items():
        held = ctx.mode_distance.get(mode)
        if held is None or held[0] != term:
            km = road_matrix(ctx, "distance")
            _forms.check_domain(term, km)
            leg = np.empty_like(km)
            for i in range(0, len(km), _BLOCK_ROWS):  # as a form holds several arrays of its input at once
                leg[i : i + _BLOCK_ROWS] = _forms.evaluate(term, km[i : i + _BLOCK_ROWS], check=False)
            leg[km >= UNREACHABLE_KM] = 0.0
            held = ctx.mode_distance[mode] = (copy.deepcopy(term), leg + leg.T)
        out[modes.index(mode)] = held[1]
    return out


# float64 [tours, modes of the table]: the utility that the person and household columns of the coefficient file, its
# `zone_terms` at the tour's destination and its `distance_terms` add to each mode, -inf for the other modes of a tour
# that must be by car driver; None when there is none of them
def _person_terms(ctx: ModelContext, tours: Tours, must_drive: bool) -> np.ndarray | None:
    population, modes, coefficients = ctx.population, ctx.settings._mode_table.names, ctx.coefficients.departure_mode
    zonal, distance = zone_terms(ctx), distance_terms(ctx)
    driving = must_drive & population.must_drive(tours.person_index) & (ctx.segment[tours.household_index] > 0)
    if zonal is None and not distance and not driving.any() and not any(coefficients.person_columns.values()):
        return None
    utility = np.zeros((len(tours), len(modes)))
    for mode, columns in coefficients.person_columns.items():
        m = modes.index(mode)
        for name, term in columns.items():
            codes = term_codes(ctx, term, tours.person_index)
            utility[:, m] += _forms.evaluate(term, population.column(name, tours.person_index), codes)
    if zonal is not None:
        utility += zonal[:, tours.destination].T  # with the own term of each `by`
    for mode, columns in coefficients.zone_columns.items():
        m = modes.index(mode)
        for name, term in columns.items():
            if term["form"] == "by":  # what the term of the tour's traveller adds to the own term
                x = ctx.landuse.column(name)[tours.destination]
                codes = term_codes(ctx, term, tours.person_index)
                utility[:, m] += _forms.evaluate(term, x, codes) - _forms.evaluate(term["term"], x)
    for m, values in distance.items():
        utility[:, m] += values[tours.origin, tours.destination]
    utility[np.ix_(driving, ctx.settings._mode_table.kind != terms.KINDS.index("car_driver"))] = -np.inf
    return utility


# The choices of every tour at lot prices that bring the expected use of each lot within its capacity, for each parked
# mode with a capacity. A price is one-sided, never above 0: it falls while the use exceeds the capacity and relaxes
# towards 0 while it doesn't, and the tours that can park then choose again. The step is scaled by the lot scale, as
# the lot choice responds to price / lot_scale, and is accelerated as that of the usual locations is, mode by mode.
def _price_lots(ctx: ModelContext, simulate: Callable, expected: bool, candidates: list) -> dict[str, np.ndarray]:
    stations, coefficients, table = ctx.stations, ctx.coefficients.departure_mode, ctx.settings._mode_table
    pricing, lot_scale = coefficients.shadow_pricing, coefficients.lot_scale.min()
    # The lots by parked mode, in table order (a row by station: those of the one parked mode)
    capacity, shadow_price = np.atleast_2d(stations.capacity), np.atleast_2d(stations.shadow_price)
    shadow_price[np.isinf(capacity)] = 0.0  # a lot without a limit has no price
    parked = np.flatnonzero(np.isin(table.kind, _PARKED)).tolist()
    priced = [a for a, m in enumerate(parked) if table.capacity[m]]  # the rows of the modes with a capacity
    lots = {a: capacity[a] > 0 for a in priced}  # the kernels close the others, which have no price to find
    room = {a: capacity[a][lots[a]] for a in priced}
    choices = simulate(slice(None))
    use = choices.pop("expected_lot_use")
    ratio = np.concatenate([np.empty(0), *(use[a][lots[a]] / room[a] for a in priced)])
    logger.debug(
        "lot pricing: %d of %d lots over capacity, the fullest by %.1f%%",
        np.count_nonzero(ratio > 1),
        ratio.size,
        100 * (ratio.max(initial=1.0) - 1),
    )
    rows, history = None, {a: [] for a in priced}
    for iteration in itertools.count(1):
        price, error = {}, 0.0
        for a in priced:
            price[a] = shadow_price[a][lots[a]]
            found = np.maximum(use[a][lots[a]], 1e-9)
            # A lot within capacity and without a price has nowhere to move: its own use is its target
            target = np.where((price[a] < 0) | (found > room[a]), room[a], found)
            error = max(error, update_shadow_prices(price[a][None], target[None], found[None], lot_scale, history[a]))
        if error <= pricing["tolerance"]:
            break
        for a in priced:
            shadow_price[a][lots[a]] = np.minimum(price[a], 0.0)
        if iteration >= pricing["max_iterations"]:
            break  # the choices stay those of the last pass, and the next run starts from the new prices
        if rows is None:  # every tour with `expected`, whose sums are over all of them
            by_mode = {parked[a]: lots[a] for a in priced}
            rows = slice(None) if expected else _tours_that_can_park(ctx, candidates, by_mode)
        again = simulate(rows)
        use = again.pop("expected_lot_use")
        for name, values in again.items():
            choices[name][rows] = values
    if iteration > 1:
        logger.info("lot prices: %d passes, last error %.2g", iteration, error)
    return choices


# The tours that can park at the open lots of the priced modes (`lots`, by the mode's index in the table): the lot
# prices move no other choices, and no other tours add to the use of these lots. Park-and-ride needs a car in the
# household and a person of driving age, bike-and-ride neither. All the tours of a person are among them or none, as
# their time windows depend on one another
def _tours_that_can_park(ctx: ModelContext, candidates: list, lots: dict[int, np.ndarray]) -> np.ndarray:
    tours, kind = ctx.tours, ctx.settings._mode_table.kind
    has_car = ctx.segment[tours.household_index] > 0
    drives = has_car & (ctx.population.age[tours.person_index] >= ctx.settings.driving_age)
    can_park = np.zeros(len(tours), bool)
    for m, lot_open in lots.items():
        near = np.append(lot_open, False)[candidates[m]].any(axis=1)[tours.origin]  # candidates are padded with -1
        can_park |= near & drives if kind[m] == _PARK_AND_RIDE else near
    return np.flatnonzero(can_park)
