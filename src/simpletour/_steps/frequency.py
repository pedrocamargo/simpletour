"""Step 3, tour frequency: per person and purpose, a chain of binary logits for a first tour, then another."""

from __future__ import annotations

import numpy as np

from simpletour import _forms
from simpletour import _keys as keys
from simpletour._context import ModelContext
from simpletour._engine import _choice, _rng
from simpletour._steps import measures
from simpletour._steps.cars import logsum_utility
from simpletour._steps.common import term_codes
from simpletour._steps.location import commutes_today


def usual_zone(ctx: ModelContext, usual: str) -> np.ndarray:
    """The zone of the tours to the usual location `usual`, "work" or "school", by person; -1 for none

    A worker of a hybrid tier has none on the simulated day at home.
    """
    if usual == "work":
        return np.where(commutes_today(ctx), ctx.work_zone, -1)
    return ctx.school_zone


def utility(
    ctx: ModelContext,
    purpose: int,
    persons: np.ndarray,
    access: np.ndarray,
    tours_so_far: np.ndarray,
    income: np.ndarray,
) -> np.ndarray:
    """Utility of a tour of a purpose against none, for each of `persons`, without the constant of its instance

    Parameters
    ----------
    ctx : ModelContext
    purpose : int
        Position of the purpose in the settings.
    persons : np.ndarray
        int [n]: person indices.
    access : np.ndarray
        float [n]: the purpose's logsum at the person's usual zone, or its accessibility from the home zone.
    tours_so_far : np.ndarray
        int [n]: the person's tours of the purposes before this one.
    income : np.ndarray
        float64 [n]: `cars.log_income` of the person's household.

    Returns
    -------
    np.ndarray
        float64 [n]
    """
    population = ctx.population
    section = ctx.coefficients.tour_frequency[ctx.settings.purposes[purpose]]
    household = population.household_index[persons]
    by_type = np.array([section["person_type"][name] for name in ctx.settings.person_types])
    value = by_type[population.person_type[persons]]

    def added(term: dict, x: np.ndarray) -> np.ndarray:
        return _forms.evaluate(term, x, term_codes(ctx, term, persons))

    value += added(section["tours_so_far"], tours_so_far)
    value += section["log_income"] * income
    if not _forms.is_zero(section["income"]):
        value += added(section["income"], np.maximum(population.income[household], 0.0))
    # an unreachable destination has a logsum of -inf, and 0 * -inf is nan
    if not _forms.is_zero(term := section["accessibility"]):
        value += logsum_utility(term, access, term_codes(ctx, term, persons))
    for name, term in section["person_columns"].items():
        value += added(term, population.person_columns[name][persons])
    for name, term in section["household_columns"].items():
        column = ctx.segment.astype(np.float64) if name == "car_sufficiency" else population.hh_columns[name]
        value += added(term, column[household])
    for name, term in section["zone_columns"].items():
        value += added(term, measures.zone_column(ctx, name)[population.home_zone[household]])
    return value


def run(
    ctx: ModelContext,
    purpose: int,
    persons: np.ndarray,
    access: np.ndarray,
    tours_so_far: np.ndarray,
    income: np.ndarray,
) -> list[np.ndarray]:
    """Choose the tours of a purpose of each of `persons`, adding them to `tours_so_far`

    Parameters
    ----------
    ctx, purpose, persons, access
        As in `utility`.
    tours_so_far : np.ndarray
        int8 [persons of the model]: the tours of each person so far, which the purpose's tours are added to.
    income : np.ndarray
        float64 [persons of the model]: `cars.log_income` of the person's household.

    Returns
    -------
    list of np.ndarray
        The persons who make each instance of a tour of the purpose, from the first.
    """
    settings = ctx.settings
    value = utility(ctx, purpose, persons, access, tours_so_far[persons], income[persons])
    constants = ctx.coefficients.tour_frequency[settings.purposes[purpose]]["constant"]
    code = settings._purpose_codes[purpose]
    binary = _rng.alt_keys(np.arange(2))
    fixed = ctx.population.fixed_purposes(persons)
    makers = []
    for instance in range(1, settings._max_tours[purpose] + 1):
        count = len(persons)
        chooser = _rng.chooser_keys(
            settings.seed,
            keys.TOUR_FREQUENCY,
            ctx.population.person_id[persons],
            np.broadcast_to(code, count),
            np.broadcast_to(instance, count),
        )
        constant = constants[min(instance, len(constants)) - 1]
        chosen = _choice.mnl_choose(np.column_stack([np.zeros(count), value + constant]), chooser, binary) == 1
        chosen = np.where(fixed < 0, chosen, (fixed == purpose) & (instance == 1))
        persons, value, fixed = persons[chosen], value[chosen], fixed[chosen]
        tours_so_far[persons] += 1
        makers.append(persons)
    return makers
