"""Step 2, car ownership: a multinomial logit of each household over 0, 1, 2 and 3+ cars."""

from __future__ import annotations

import numpy as np

from simpletour import _keys as keys
from simpletour._context import ModelContext
from simpletour._engine import _choice, _rng

N_CARS = 4


def log_income(income: np.ndarray) -> np.ndarray:
    """ln(household income / 10,000), with income floored at 1,000"""
    return np.log(np.maximum(income, 1000.0) / 10_000.0)


def run(ctx: ModelContext) -> None:
    """Choose the cars of every household; sets `ctx.cars`, `ctx.segment` and `ctx.shopping_accessibility`"""
    from simpletour._steps import destination

    population, purposes = ctx.population, ctx.settings.purposes
    coefficients = ctx.coefficients.car_ownership
    term = coefficients["terms"]
    home = population.home_zone
    n = len(home)

    attributes = [
        (term["adults"], population.adults),
        (term["workers"], population.workers),
        (term["children"], population.children),
        (term["log_income"], log_income(population.income)),
    ]
    for name, coefficient in coefficients["household_columns"].items():
        attributes.append((coefficient, population.hh_columns[name]))
    for name, coefficient in coefficients["zone_columns"].items():
        attributes.append((coefficient, ctx.landuse.column(name)[home]))
    utility = np.tile(term["constant"], (n, 1))
    for coefficient, values in attributes:
        utility += values[:, None] * np.array(coefficient)

    # The accessibility terms depend on the car sufficiency that each alternative gives the household
    work = purposes.index("work") if "work" in purposes else None
    commuter = np.flatnonzero(ctx.work_zone >= 0)
    household = population.household_index[commuter]
    shopping = None
    if "shopping" in purposes:
        shopping = ctx.shopping_accessibility = destination.accessibility(ctx, purposes.index("shopping"))
    for cars in range(N_CARS):
        segment = population.car_sufficiency(np.full(n, cars, np.int8))
        access = []
        if work is not None:
            commute_segment = ctx.person_segment(segment, commuter)
            logsum = ctx.logsums[home[household], work, commute_segment, ctx.work_zone[commuter]]
            access.append((term["work_accessibility"][cars], np.bincount(household, logsum, minlength=n)))
        if shopping is not None:
            access.append((term["shopping_accessibility"][cars], shopping[home, segment]))
        for coefficient, values in access:
            if coefficient:  # an unreachable destination has a logsum of -inf, and 0 * -inf is nan
                utility[:, cars] += coefficient * values

    chooser = _rng.chooser_keys(ctx.settings.seed, keys.CAR_OWNERSHIP, population.household_id)
    ctx.cars = _choice.mnl_choose(utility, chooser, _rng.alt_keys(np.arange(N_CARS))).astype(np.int8)
    ctx.segment = population.car_sufficiency(ctx.cars)
