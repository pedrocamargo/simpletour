"""Step 2, car ownership: a multinomial logit of each household over 0, 1, 2 and 3+ cars."""

from __future__ import annotations

import copy

import numpy as np

from simpletour import _forms
from simpletour import _keys as keys
from simpletour import _terms as terms
from simpletour._context import ModelContext
from simpletour._engine import _choice, _rng
from simpletour._steps import logsums, measures
from simpletour._steps.common import term_codes

N_CARS = 4


def log_income(income: np.ndarray) -> np.ndarray:
    """ln(household income / 10,000), with income floored at 1,000"""
    return np.log(np.maximum(income, 1000.0) / 10_000.0)


def logsum_utility(term: dict, logsum: np.ndarray, codes: np.ndarray | None = None) -> np.ndarray:
    """A nonzero term at logsums; under any form, -inf where no destination is reachable"""
    finite = np.isfinite(logsum)
    if term["form"] == "linear":
        return np.where(finite, term["value"] * logsum, -np.inf)
    value = _forms.evaluate(term, np.where(finite, logsum, 0).astype(np.float64), codes)
    return np.where(finite, value, -np.inf)


def run(ctx: ModelContext) -> None:
    """Choose the cars of every household; sets `ctx.cars` and `ctx.segment`"""
    population = ctx.population
    chooser = _rng.chooser_keys(ctx.settings.seed, keys.CAR_OWNERSHIP, population.household_id)
    ctx.cars = _choice.mnl_choose(utility(ctx), chooser, _rng.alt_keys(np.arange(N_CARS))).astype(np.int8)
    ctx.segment = population.car_sufficiency(ctx.cars)


def utility(ctx: ModelContext) -> np.ndarray:
    """The utility of 0, 1, 2 and 3+ cars of every household, float64 (households, N_CARS)

    A linear work accessibility term is of the sum of the logsums of the household's commuters; any other form is
    summed over them. Reads the logsums at the work zones (`logsums.at_usual_zone`) and the kept accessibility of the
    accessibility purpose (`logsums.accessibility`).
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
    if not _forms.is_zero(term["income"]):
        attributes.append((term["income"], np.maximum(population.income, 0.0)))
    for name, column_term in coefficients["household_columns"].items():
        attributes.append((column_term, population.hh_columns[name]))
    for name, column_term in coefficients["zone_columns"].items():
        attributes.append((column_term, measures.zone_column(ctx, name)[home]))
    utility = np.tile(term["constant"], (n, 1))
    for attribute, values in attributes:
        utility += _forms.evaluate(attribute, values, term_codes(ctx, attribute, households=np.arange(n)))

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
            access.append((term["work_accessibility"], logsum, household))
        if shopping >= 0:  # the general fare
            values = logsums.chooser_accessibility(ctx, shopping, home, first + segment, households=households)
            access.append((term["shopping_accessibility"], values, None))
        for attribute, values, of_commuter in access:
            own = copy.deepcopy(attribute)  # the term of this alternative alone
            for k, coefficient in enumerate(_forms.coefficients(attribute)):
                _forms.set_coefficient(own, k, coefficient[cars])
            if _forms.is_zero(own):  # an unreachable destination has a logsum of -inf, and 0 * -inf is nan
                continue
            codes = term_codes(ctx, own, households=households if of_commuter is None else of_commuter)
            if of_commuter is None:
                utility[:, cars] += logsum_utility(own, values, codes)
            elif own["form"] == "linear":
                utility[:, cars] += logsum_utility(own, np.bincount(of_commuter, values, minlength=n))
            else:  # 0 without a commuter
                utility[:, cars] += np.bincount(of_commuter, logsum_utility(own, values, codes), minlength=n)
    return utility
