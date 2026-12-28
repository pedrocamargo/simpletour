"""Step 2, car ownership: a multinomial logit of each household over 0, 1, 2 and 3+ cars."""

from __future__ import annotations

import numpy as np

from simpletour import _keys as keys
from simpletour import _terms as terms
from simpletour._context import ModelContext
from simpletour._engine import _choice, _rng
from simpletour._steps import logsums

N_CARS = 4


def log_income(income: np.ndarray) -> np.ndarray:
    """ln(household income / 10,000), with income floored at 1,000"""
    return np.log(np.maximum(income, 1000.0) / 10_000.0)


def run(ctx: ModelContext) -> None:
    """Choose the cars of every household; sets `ctx.cars` and `ctx.segment`"""
    population = ctx.population
    chooser = _rng.chooser_keys(ctx.settings.seed, keys.CAR_OWNERSHIP, population.household_id)
    ctx.cars = _choice.mnl_choose(utility(ctx), chooser, _rng.alt_keys(np.arange(N_CARS))).astype(np.int8)
    ctx.segment = population.car_sufficiency(ctx.cars)


def utility(ctx: ModelContext) -> np.ndarray:
    """The utility of 0, 1, 2 and 3+ cars of every household, float64 (households, N_CARS)

    Reads the logsums at the work zones (`logsums.at_usual_zone`) and the kept accessibility of the accessibility
    purpose (`logsums.accessibility`).
    """
    population, settings = ctx.population, ctx.settings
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
    work = "work" in settings.usual_location
    commuter = np.flatnonzero(ctx.work_zone >= 0)
    household = population.household_index[commuter]
    shopping, households = settings._accessibility_purpose, np.arange(n)  # a household has no one person type
    band = ctx.band()  # the first segment of the household's VoT band, which the shopping accessibility reads
    first = 0 if band is None else band.astype(np.int32) * len(settings._fares) * terms.N_LOGSUM_SEGMENTS
    for cars in range(N_CARS):
        segment = population.car_sufficiency(np.full(n, cars, np.int8))
        access = []
        if work:
            logsum = logsums.at_usual_zone(ctx, "work", segment, commuter)
            access.append((term["work_accessibility"][cars], np.bincount(household, logsum, minlength=n)))
        if shopping >= 0:  # the general fare
            values = logsums.chooser_accessibility(ctx, shopping, home, first + segment, households=households)
            access.append((term["shopping_accessibility"][cars], values))
        for coefficient, values in access:
            if coefficient:  # an unreachable destination has a logsum of -inf, and 0 * -inf is nan
                utility[:, cars] += coefficient * values
    return utility
