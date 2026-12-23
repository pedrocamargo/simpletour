"""Steps 5 and 6: departure time and tour mode, with park-and-ride lots and kiss-and-ride stations."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np

from simpletour import terms
from simpletour._engine import _departure_mode

if TYPE_CHECKING:
    from simpletour.context import ModelContext
    from simpletour.data.containers import Tours
    from simpletour.data.stations import Stations

logger = logging.getLogger(__name__)


def run(ctx: ModelContext, expected: bool = False) -> None:
    """Choose the mode, departure periods and hours, and stations of every tour, and price the full lots.

    Takes `ctx.tours` sorted by person, purpose and instance, the order in which a person's tours are scheduled, and
    drops those that have no available mode. Updates `ctx.stations.shadow_price`, which the choices of the next
    feedback iteration read, from the expected use of each lot.

    Parameters
    ----------
    ctx : ModelContext
    expected : bool, optional
        Also set `ctx.expected_departure`, which calibration compares with its targets.
    """
    settings, population = ctx.settings, ctx.population
    tours = ctx.tours
    person = tours.person_index
    choices = _departure_mode.simulate_tours(
        ctx.skims,
        ctx.coefficients.departure_mode,
        ctx.stations,
        settings,
        ctx.landuse.column(settings.parking_cost_column),
        population.person_id[person],
        tours.purpose,
        tours.instance,
        tours.origin,
        tours.destination,
        population.person_type[person],
        ctx.segment[tours.household_index],
        population.age[person] >= settings.driving_age,
        _person_terms(ctx, tours),
        expected,
    )
    lot_use = choices.pop("expected_lot_use")
    ctx.expected_departure = {}
    if expected:
        del choices["expected_pair"]
        ctx.expected_departure = {name: choices.pop(f"expected_{name}") for name in ("mode", "out_hour", "ret_hour")}
    for name, values in choices.items():
        setattr(tours, name, values)
    found = tours.mode >= 0
    ctx.tours = tours if found.all() else tours.take(found)
    logger.info("Dropped %d of %d tours without an available mode", len(tours) - len(ctx.tours), len(tours))
    _price_lots(ctx.stations, lot_use, ctx.coefficients.departure_mode.lot_scale.min())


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


# One-sided shadow price: it falls while a lot's expected use exceeds its capacity and relaxes towards 0 when it
# doesn't. The step is scaled by the lot scale, as the lot choice responds to price / lot_scale: a full step oscillates.
# The kernels close a lot without capacity, which has no price to find.
def _price_lots(stations: Stations, use: np.ndarray, lot_scale: float) -> None:
    lots = stations.capacity > 0
    ratio = use[lots] / stations.capacity[lots]
    logger.debug(
        "lot pricing: %d of %d lots over capacity, the fullest by %.1f%%",
        np.count_nonzero(ratio > 1),
        ratio.size,
        100 * (ratio.max(initial=1.0) - 1),
    )
    step = lot_scale * np.log(stations.capacity[lots] / np.maximum(use[lots], 1e-9))
    stations.shadow_price[lots] = np.minimum(stations.shadow_price[lots] + step, 0.0)
