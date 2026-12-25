"""Steps 5 and 6: departure time and tour mode, with park-and-ride lots and kiss-and-ride stations."""

from __future__ import annotations

import itertools
import logging
from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np

from simpletour import _terms as terms
from simpletour._engine import _departure_mode
from simpletour._steps.common import update_shadow_prices

if TYPE_CHECKING:
    from simpletour._context import ModelContext
    from simpletour._data.centroids import Stations
    from simpletour._data.containers import Tours
    from simpletour._data.modes import ModeTable

logger = logging.getLogger(__name__)

_PARK_AND_RIDE, _KISS_AND_RIDE = terms.KINDS.index("park_and_ride"), terms.KINDS.index("kiss_and_ride")


def run(ctx: ModelContext, expected: bool = False) -> None:
    """Choose the mode, departure periods and hours, and stations of every tour, and price the full lots.

    Takes `ctx.tours` sorted by person, purpose and instance, the order in which a person's tours are scheduled, and
    drops those that have no available mode. Moves `ctx.stations.shadow_price`, from where it is, until the expected use
    of every lot is within its capacity; the choices are those at these prices, which the next run starts from.

    Parameters
    ----------
    ctx : ModelContext
    expected : bool, optional
        Also set `ctx.expected_departure`, which calibration compares with its targets.
    """
    settings, population = ctx.settings, ctx.population
    tours = ctx.tours
    person = tours.person_index
    of_tours = (
        population.person_id[person],
        tours.purpose,
        tours.instance,
        tours.origin,
        tours.destination,
        population.person_type[person],
        ctx.segment[tours.household_index],
        population.age[person] >= settings.driving_age,
        _person_terms(ctx, tours),
    )
    parking_cost = ctx.landuse.column(settings.parking_cost_column)
    candidates = station_candidates(ctx.stations, settings.mode_table)

    def simulate(rows: np.ndarray | slice) -> dict[str, np.ndarray]:
        choices = _departure_mode.simulate_tours(
            ctx.skims,
            ctx.coefficients.departure_mode,
            ctx.stations,
            candidates,
            settings,
            parking_cost,
            *(None if values is None else values[rows] for values in of_tours),
            expected,
            ctx.zone_fares,
        )
        choices["expected_lot_use"] = choices["expected_lot_use"].sum(axis=0)  # the park-and-ride modes share the lots
        return choices

    choices = _price_lots(ctx, simulate, expected, candidates)
    ctx.expected_departure = {}
    if expected:
        del choices["expected_pair"]
        ctx.expected_departure = {name: choices.pop(f"expected_{name}") for name in ("mode", "out_hour", "ret_hour")}
    for name, values in choices.items():
        setattr(tours, name, values)
    found = tours.mode >= 0
    ctx.tours = tours if found.all() else tours.take(found)
    logger.info("Dropped %d of %d tours without an available mode", len(tours) - len(ctx.tours), len(tours))


def station_candidates(stations: Stations, table: ModeTable) -> list[np.ndarray | None]:
    """The candidate stations of every mode of a mode table, as the kernels take them

    int32 (zones, k) for a station-access mode, those of its kind in `stations`, and None for the other modes.
    """
    of_kind = {_PARK_AND_RIDE: stations.pnr_candidates, _KISS_AND_RIDE: stations.knr_candidates}
    return [of_kind.get(kind) for kind in table.kind.tolist()]


# float64 [tours, modes]: the utility that the person and household columns of the coefficient file add to each mode,
# None when it names no column
def _person_terms(ctx: ModelContext, tours: Tours) -> np.ndarray | None:
    population = ctx.population
    person_columns = ctx.coefficients.departure_mode.person_columns
    if not any(person_columns.values()):
        return None
    utility = np.zeros((len(tours), len(terms.MODES)))
    for mode, columns in person_columns.items():
        for name, coefficient in columns.items():
            utility[:, terms.MODES.index(mode)] += coefficient * population.column(name, tours.person_index)
    return utility


# The choices of every tour at lot prices that bring the expected use of each lot within its capacity. A price is
# one-sided, never above 0: it falls while the use exceeds the capacity and relaxes towards 0 while it doesn't, and the
# tours that can park then choose again. The step is scaled by the lot scale, as the lot choice responds to
# price / lot_scale, and is accelerated as that of the usual locations is.
def _price_lots(ctx: ModelContext, simulate: Callable, expected: bool, candidates: list) -> dict[str, np.ndarray]:
    stations, coefficients = ctx.stations, ctx.coefficients.departure_mode
    pricing, lot_scale = coefficients.shadow_pricing, coefficients.lot_scale.min()
    stations.shadow_price[np.isinf(stations.capacity)] = 0.0  # a lot without a limit has no price
    lots = stations.capacity > 0  # the kernels close the others, which have no price to find
    capacity = stations.capacity[lots]
    choices = simulate(slice(None))
    use = choices.pop("expected_lot_use")
    ratio = use[lots] / capacity
    logger.debug(
        "lot pricing: %d of %d lots over capacity, the fullest by %.1f%%",
        np.count_nonzero(ratio > 1),
        ratio.size,
        100 * (ratio.max(initial=1.0) - 1),
    )
    rows, history = None, []
    for iteration in itertools.count(1):
        price = stations.shadow_price[lots]
        found = np.maximum(use[lots], 1e-9)
        # A lot within capacity and without a price has nowhere to move: its own use is its target
        target = np.where((price < 0) | (found > capacity), capacity, found)
        error = update_shadow_prices(price[None], target[None], found[None], lot_scale, history)
        if error <= pricing["tolerance"]:
            break
        stations.shadow_price[lots] = np.minimum(price, 0.0)
        if iteration >= pricing["max_iterations"]:
            break  # the choices stay those of the last pass, and the next run starts from the new prices
        if rows is None:  # every tour with `expected`, whose sums are over all of them
            rows = slice(None) if expected else _tours_that_can_park(ctx, candidates)
        again = simulate(rows)
        use = again.pop("expected_lot_use")
        for name, values in again.items():
            choices[name][rows] = values
    if iteration > 1:
        logger.info("lot prices: %d passes, last error %.2g", iteration, error)
    return choices


# The tours that can park and ride: the lot prices move no other choices, and no other tours add to the use of the lots.
# All the tours of a person are among them or none, as their time windows depend on one another
def _tours_that_can_park(ctx: ModelContext, candidates: list) -> np.ndarray:
    tours, stations = ctx.tours, ctx.stations
    lot_open = np.append(stations.capacity > 0, False)  # candidates are padded with -1
    near_lot = np.zeros(len(ctx.landuse.zone_ids), bool)
    for kind, of_mode in zip(ctx.settings.mode_table.kind.tolist(), candidates, strict=True):
        if kind == _PARK_AND_RIDE:
            near_lot |= lot_open[of_mode].any(axis=1)
    has_car = ctx.segment[tours.household_index] > 0
    drives = ctx.population.age[tours.person_index] >= ctx.settings.driving_age
    return np.flatnonzero(near_lot[tours.origin] & has_car & drives)
