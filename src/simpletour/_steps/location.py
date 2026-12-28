"""Step 1: work from home, and the usual work and school locations, shadow priced to employment and enrolment."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from simpletour import _forms
from simpletour import _keys as keys
from simpletour._data.settings import wfh_tiers
from simpletour._engine import _choice, _rng
from simpletour._steps import measures
from simpletour._steps.common import ln_size, update_shadow_prices
from simpletour._steps.destination import GroupedChoice, zone_column_utility

if TYPE_CHECKING:
    from simpletour._context import ModelContext

# `work_zone` of a worker who works from home full time
HOME = -2
# Codes of the tiers of work from home: commuting on every working day, and full time; the hybrid tiers follow
COMMUTE, FULL_TIME = 0, 1

logger = logging.getLogger(__name__)


class UsualChoice(NamedTuple):
    """Who chooses a usual location and among what; a kind is a sector or a school level"""

    persons: np.ndarray  # int (n): the workers or students
    kind: np.ndarray  # int (n): their sector or school level, 0..K-1
    base: np.ndarray  # float64 (K, Z): ln size and zone terms, without shadow prices; -inf without capacity
    capacity: np.ndarray  # float64 (K, Z): employment or enrolment
    coefficients: list[dict]  # per kind: the location entry


def work_choice(ctx: ModelContext) -> UsualChoice:
    """The choice of the usual work zone of every worker, by sector"""
    population, sectors = ctx.population, ctx.settings.sectors
    workers = np.flatnonzero(population.worker)
    commute = ctx.coefficients.work_location["commute"]
    sizes = np.stack([ln_size(ctx.landuse, commute["sector_size"][sector]) for sector in sectors])
    base = sizes + zone_column_utility(ctx, commute)
    capacity = np.stack([ctx.landuse.column(f"emp_{sector}") for sector in sectors])
    base = np.where(capacity > 0, base, -np.inf)
    return UsualChoice(workers, population.industry[workers], base, capacity, [commute] * len(sectors))


def school_choice(ctx: ModelContext) -> UsualChoice:
    """The choice of the usual school zone of every student, by school level"""
    population, levels = ctx.population, ctx.settings.school_levels
    students = np.flatnonzero(population.student)
    by_level = [ctx.coefficients.school_location["levels"][level] for level in levels]
    base = np.stack([ln_size(ctx.landuse, c["size"]) + zone_column_utility(ctx, c) for c in by_level])
    capacity = np.stack([ctx.landuse.column(f"enrol_{level}") for level in levels])
    base = np.where(capacity > 0, base, -np.inf)
    return UsualChoice(students, population.student[students] - 1, base, capacity, by_level)


def work(ctx: ModelContext, segment: np.ndarray) -> None:
    """Set the tiers of work from home and the usual work zones, shadow priced to employment

    The choices read the car sufficiency `segment` of every household, and the logsums of the purpose whose tours go
    to the work zone, which must be held (`logsums.need`). Those at the zones are kept, for car ownership and tour
    frequency, if they would go before these read them.
    """
    population = ctx.population
    ctx.work_zone = np.full(len(population.person_id), -1, np.int32)
    ctx.wfh_tier = np.full(len(population.person_id), COMMUTE, np.int8)
    if "work" not in ctx.settings.usual_location:
        return
    coefficients = ctx.coefficients.work_location
    choice = work_choice(ctx)
    workers = choice.persons
    ctx.work_zone[workers], ctx.wfh_tier[workers] = _shadow_priced(
        ctx,
        segment,
        usual="work",
        step=keys.WORK_LOCATION,
        choice=choice,
        pricing=coefficients["shadow_pricing"],
        stranded="workers have no reachable job in their sector and work from home full time",
        tier=_work_from_home(ctx, workers, coefficients["work_from_home"]),
    )
    ctx.usual_logsum["work"] = None  # to keep before the logsums go (logsums.need)


def school(ctx: ModelContext, segment: np.ndarray) -> None:
    """Set the usual school zones, shadow priced to enrolment, as `work` does"""
    population = ctx.population
    ctx.school_zone = np.full(len(population.person_id), -1, np.int32)
    if "school" not in ctx.settings.usual_location:
        return
    choice = school_choice(ctx)
    ctx.school_zone[choice.persons], _ = _shadow_priced(
        ctx,
        segment,
        usual="school",
        step=keys.SCHOOL_LOCATION,
        choice=choice,
        pricing=ctx.coefficients.school_location["shadow_pricing"],
        stranded="students have no reachable school of their level and make no education tours",
    )
    ctx.usual_logsum["school"] = None


def commutes_today(ctx: ModelContext) -> np.ndarray:
    """Who goes to their work zone on the simulated day, bool per person

    Every worker with a work zone, but one of a hybrid tier only with the tier's `commute_probability`, by a keyed draw.
    """
    commutes = ctx.work_zone >= 0
    hybrid = np.flatnonzero(ctx.wfh_tier > FULL_TIME)
    if hybrid.size:
        tiers = ctx.coefficients.work_location["work_from_home"]["hybrid"].values()
        probability = np.array([1.0, 0.0, *(tier["commute_probability"] for tier in tiers)])  # by code
        chooser = _rng.chooser_keys(ctx.settings.seed, keys.COMMUTES_TODAY, ctx.population.person_id[hybrid])
        commutes[hybrid] = _rng.uniforms(chooser, _rng.alt_keys(np.zeros(1)))[:, 0] < probability[ctx.wfh_tier[hybrid]]
    return commutes


def _work_from_home(ctx: ModelContext, workers: np.ndarray, section: dict) -> Callable[[np.ndarray], np.ndarray]:
    """The tier of work from home of each of `workers`, as a function of their commute destination logsums."""
    utilities = tier_utilities(ctx, workers, section)
    chooser_keys = _rng.chooser_keys(ctx.settings.seed, keys.WORK_FROM_HOME, ctx.population.person_id[workers])
    alt_keys = _rng.alt_keys(np.arange(1 + len(wfh_tiers(section))))  # the codes

    def tier(logsum: np.ndarray) -> np.ndarray:
        chosen = _choice.mnl_choose(utilities(logsum), chooser_keys, alt_keys)
        # a worker with no zone to commute to works from home full time
        return np.where(np.isfinite(logsum), chosen, FULL_TIME).astype(np.int8)

    return tier


def tier_utilities(ctx: ModelContext, workers: np.ndarray, section: dict) -> Callable[[np.ndarray], np.ndarray]:
    """The utility of each code of work from home, float64 [workers, codes] with 0 for commuting, as a function of the
    commute destination logsums of `workers`, taken as 0 where not finite"""
    population = ctx.population
    household = population.household_index[workers]
    tiers = list(wfh_tiers(section).values())  # codes 1 onwards
    utility = []  # of each tier, without its commute logsum term
    for coefficients in tiers:
        by_sector = np.array([coefficients["sector"][sector] for sector in ctx.settings.sectors])
        income, term = population.income[household], coefficients["income_100k"]
        linear = term["form"] == "linear"  # the product first, then the division
        value = (
            coefficients["constant"]
            + coefficients["part_time"] * (population.worker[workers] == 2)
            + (term["value"] * income / 100_000 if linear else _forms.evaluate(term, income / 100_000))
            + by_sector[population.industry[workers]]
        )
        for column, term in coefficients["person_columns"].items():
            value += _forms.evaluate(term, population.column(column, workers))
        for column, term in coefficients["zone_columns"].items():
            value += _forms.evaluate(term, measures.zone_column(ctx, column)[population.home_zone[household]])
        utility.append(value)

    def at(logsum: np.ndarray) -> np.ndarray:
        commute = np.where(np.isfinite(logsum), logsum, 0.0)
        v = np.zeros((workers.size, 1 + len(tiers)))
        for code, (value, coefficients) in enumerate(zip(utility, tiers, strict=True), 1):
            v[:, code] = value + _forms.evaluate(coefficients["commute_logsum"], commute)
        return v

    return at


def _shadow_priced(
    ctx: ModelContext,
    segment: np.ndarray,
    usual: str,
    step: int,
    choice: UsualChoice,
    pricing: dict,
    stranded: str,
    tier: Callable[[np.ndarray], np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Usual zone of each person of the `choice`, HOME for those who work from home full time, and their tier.

    The choices read the car sufficiency `segment` of every household and the logsums of the purpose whose tours go to
    the usual location `usual`. `tier` gives the tiers of work from home from the persons' destination logsums; without
    it, every person travels (COMMUTE). Shadow prices are added to the choice's `base` [K, Z] until the expected
    choosers of each kind who travel are distributed like its `capacity` [K, Z]; zones without capacity are unavailable.
    The prices start from `ctx.shadow_prices[usual]` and stay there. Persons who reach no zone are counted in a warning
    that ends with `stranded`.
    """
    persons, kind, base, capacity, coefficients = choice
    population = ctx.population
    household = population.household_index[persons]
    grouped = GroupedChoice(
        ctx,
        origin=population.home_zone[household],
        kind=kind,
        segment=ctx.person_segment(segment, persons),
        purpose_of_kind=np.full(len(base), ctx.settings.usual_location.index(usual)),
        coefficients=coefficients,
        persons=persons,
    )
    shadow = ctx.shadow_prices.setdefault(usual, np.zeros(base.shape))

    def tiers() -> np.ndarray:
        if tier is None:
            return np.full(persons.size, COMMUTE, np.int8)
        return tier(grouped.logsums(base + shadow))

    iteration, error, history = 0, np.inf, []
    while error > pricing["tolerance"] and iteration < pricing["max_iterations"]:
        iteration += 1
        start = time.perf_counter()
        expected = grouped.expected(base + shadow, tiers() != FULL_TIME)
        # Capacity that nobody can reach takes no choosers, so targets and expected values have the same totals
        reached = np.where(expected > 0, capacity, 0.0)
        total = reached.sum(axis=1)
        target = reached * (expected.sum(axis=1) / np.where(total > 0, total, 1.0))[:, None]
        error = update_shadow_prices(shadow, target, expected, pricing["damping"], history)
        seconds = time.perf_counter() - start
        logger.debug("%s location: shadow pricing iteration %d, error %.3g, %.3f s", usual, iteration, error, seconds)
    logger.info("%s location: %d shadow pricing iterations, last error %.2g", usual, iteration, error)

    chosen = tiers()
    zone = grouped.choose(base + shadow, _rng.chooser_keys(ctx.settings.seed, step, population.person_id[persons]))
    if unplaced := np.count_nonzero(zone < 0):
        logger.warning("%s location: %d of %d %s", usual, unplaced, persons.size, stranded)
    zone[chosen == FULL_TIME] = HOME
    return zone, chosen
