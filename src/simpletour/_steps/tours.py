"""Tours: tour frequency and tour destinations, purpose by purpose in the order of the settings.

A purpose without a usual location asks for its logsums (`logsums.need`), takes its accessibility from them and chooses
its tours. The tours of the purposes whose logsums are held choose their destinations before another group of purposes
replaces them, and at the end. Every draw is keyed by person, purpose and instance, and a tour's destination depends on
no other tour, so the choices don't depend on the groups.
"""

from __future__ import annotations

import logging
from contextlib import nullcontext
from typing import TYPE_CHECKING

import numpy as np

from simpletour._data.containers import OutOfHomeTours, Tours
from simpletour._steps import destination, frequency, logsums, measures
from simpletour._steps.cars import log_income

if TYPE_CHECKING:
    from collections.abc import Callable
    from contextlib import AbstractContextManager

    from simpletour._context import ModelContext

logger = logging.getLogger(__name__)


def run(ctx: ModelContext, timer: Callable[[str], AbstractContextManager[object]] = nullcontext) -> None:
    """Choose the tours of every person and their destinations; `timer(step)` times the parts of each step

    Sets `ctx.tours`, sorted by person, purpose and instance, without the tours that find no destination. Then drops
    the logsums and what was kept from them, which nothing later in a run reads: the next run starts from the lot
    prices that the choice of departure time and mode leaves.
    """
    settings, population = ctx.settings, ctx.population
    ctx.tours, ctx.out_of_home = Tours.empty(0), OutOfHomeTours.empty(0)  # the earlier run's, which nothing reads
    with timer("logsums"):  # with fixed long-term decisions, this starts the demand iteration
        measures.prepare(ctx, renew=not ctx.measures_current)
    household = population.household_index
    home = population.home_zone[household]
    segment = ctx.person_segment(ctx.segment)
    income = log_income(population.income)[household]
    tours_so_far = np.zeros(len(population.person_id), np.int8)
    chosen: list[list[np.ndarray]] = []  # the tours of each purpose in turn: persons, purposes, instances, destinations
    waiting: list[int] = []  # the entries whose destinations are still to choose, with the logsums that are held

    def choose_destinations() -> None:
        if waiting:
            entries = [chosen[i] for i in waiting]
            with timer("destination"):
                zones = destination.run(ctx, *(_joined(entries, column) for column in range(3)))
                ends = np.cumsum([len(entry[0]) for entry in entries])[:-1]
                for entry, zone in zip(entries, np.split(zones, ends), strict=True):
                    entry[3] = zone
            waiting.clear()

    def hold(purpose: int) -> None:
        if purpose not in ctx.logsum_purposes:
            choose_destinations()
            with timer("logsums"):
                logsums.need(ctx, purpose)

    for index, usual in enumerate(settings.usual_location):
        if usual:
            zone = frequency.usual_zone(ctx, usual)
            persons = np.flatnonzero(zone >= 0)
            if ctx.usual_logsum.get(usual) is None:  # read where they are held
                hold(index)
            with timer("frequency"):
                access = logsums.at_usual_zone(ctx, usual, ctx.segment, persons)
            ctx.usual_logsum.pop(usual, None)  # nothing reads them later
        else:
            zone = None
            persons = np.arange(len(population.person_id))
            hold(index)
            with timer("frequency"):
                logsums.accessibility(ctx, index)
                access = logsums.chooser_accessibility(ctx, index, home, segment, persons=persons)
        with timer("frequency"):
            makers = frequency.run(ctx, index, persons, access, tours_so_far, income)
            person = np.concatenate(makers)
            instance = np.concatenate([np.full(len(m), k, np.int8) for k, m in enumerate(makers, 1)])
        if zone is None:
            waiting.append(len(chosen))
        purpose = np.full(len(person), index, np.int8)
        chosen.append([person, purpose, instance, np.empty(0, np.int32) if zone is None else zone[person]])
    choose_destinations()

    with timer("frequency"):
        person, purpose, instance, zone = (_joined(chosen, column) for column in range(4))
        order = np.argsort(person, kind="stable")
        found = order[zone[order] >= 0]
        tours = Tours.empty(len(found))
        tours.person_index[:] = person[found]
        tours.purpose[:] = purpose[found]
        tours.instance[:] = instance[found]
        tours.destination[:] = zone[found]
        tours.household_index[:] = household[tours.person_index]
        tours.origin[:] = home[tours.person_index]
        code = settings._purpose_codes[tours.purpose]
        tours.tour_id[:] = population.person_id[tours.person_index] * 100 + code * 10 + tours.instance
    logger.info("Dropped %d of %d tours without a destination", len(person) - len(found), len(person))
    ctx.tours = tours
    logsums.reset(ctx)


def _joined(entries: list[list[np.ndarray]], column: int) -> np.ndarray:
    return np.concatenate([entry[column] for entry in entries])
