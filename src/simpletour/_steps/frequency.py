"""Step 3, tour frequency: per person and purpose, a chain of binary logits for a first tour, then another."""

from __future__ import annotations

import numpy as np

from simpletour import _keys as keys
from simpletour import _terms as terms
from simpletour._context import ModelContext
from simpletour._data.containers import Tours
from simpletour._engine import _choice, _rng
from simpletour._steps.cars import log_income
from simpletour._steps.location import commutes_today


def usual_zones(ctx: ModelContext) -> dict[str, np.ndarray]:
    """The zone of the work and of the education tours of every person, -1 for none: none for a hybrid worker at home"""
    return {"work": np.where(commutes_today(ctx), ctx.work_zone, -1), "education": ctx.school_zone}


def run(ctx: ModelContext) -> None:
    """Choose the tours of every person; sets `ctx.tours`, sorted by person, purpose and instance"""
    from simpletour._steps import destination

    settings, population = ctx.settings, ctx.population
    n = len(population.person_id)
    household = population.household_index
    home = population.home_zone[household]
    segment = ctx.person_segment(ctx.segment)
    income = log_income(population.income)[household]
    usual_zone = usual_zones(ctx)
    binary = _rng.alt_keys(np.arange(2))

    tours_so_far = np.zeros(n, np.int8)
    makers, purposes, instances = [], [], []  # of each link of the chains, in scheduling order
    for index, purpose in enumerate(settings.purposes):
        section = ctx.coefficients.tour_frequency[purpose]
        zone = usual_zone.get(purpose)
        if zone is None:
            persons = np.arange(n)
            by_zone = ctx.shopping_accessibility if purpose == "shopping" else destination.accessibility(ctx, index)
            access = by_zone[home, segment]
        else:
            persons = np.flatnonzero(zone >= 0)
            access = ctx.logsums[home[persons], index, segment[persons], zone[persons]]

        by_type = np.array([section["person_type"][name] for name in terms.PERSON_TYPES])
        utility = by_type[population.person_type[persons]]
        utility += section["tours_so_far"] * tours_so_far[persons]
        utility += section["log_income"] * income[persons]
        if section["accessibility"]:  # an unreachable destination has a logsum of -inf, and 0 * -inf is nan
            utility += section["accessibility"] * access
        for name, coefficient in section["person_columns"].items():
            utility += coefficient * population.person_columns[name][persons]
        for name, coefficient in section["household_columns"].items():
            utility += coefficient * population.hh_columns[name][household[persons]]
        for name, coefficient in section["zone_columns"].items():
            utility += coefficient * ctx.landuse.column(name)[home[persons]]

        constants = section["constant"]
        code = settings.purpose_codes[index]
        for instance in range(1, settings.max_tours[index] + 1):
            count = len(persons)
            chooser = _rng.chooser_keys(
                settings.seed,
                keys.TOUR_FREQUENCY,
                population.person_id[persons],
                np.broadcast_to(code, count),
                np.broadcast_to(instance, count),
            )
            constant = constants[min(instance, len(constants)) - 1]
            chosen = _choice.mnl_choose(np.column_stack([np.zeros(count), utility + constant]), chooser, binary) == 1
            persons, utility = persons[chosen], utility[chosen]
            tours_so_far[persons] += 1
            makers.append(persons)
            purposes.append(np.full(len(persons), index, np.int8))
            instances.append(np.full(len(persons), instance, np.int8))

    person = np.concatenate(makers)
    order = np.argsort(person, kind="stable")
    tours = Tours.empty(len(person))
    tours.person_index[:] = person[order]
    tours.purpose[:] = np.concatenate(purposes)[order]
    tours.instance[:] = np.concatenate(instances)[order]
    tours.household_index[:] = household[tours.person_index]
    tours.origin[:] = home[tours.person_index]
    code = settings.purpose_codes[tours.purpose]
    tours.tour_id[:] = population.person_id[tours.person_index] * 100 + code * 10 + tours.instance
    ctx.tours = tours
