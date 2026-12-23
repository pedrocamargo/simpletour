"""Step 1: usual work and school locations, shadow priced to zonal employment and enrolment."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np

from simpletour import _keys as keys
from simpletour._engine import _choice, _rng
from simpletour._steps.common import ln_size, update_shadow_prices
from simpletour._steps.destination import GroupedChoice, distance_terms

if TYPE_CHECKING:
    from simpletour._context import ModelContext

# `work_zone` of a worker who works from home full time
HOME = -2

logger = logging.getLogger(__name__)


def run(ctx: ModelContext) -> None:
    """Set the usual work and school zones, and the shadow prices that balance them."""
    od = distance_terms(ctx)
    ctx.work_zone = _work(ctx, od)
    ctx.school_zone = _school(ctx, od)


def _work(ctx: ModelContext, od: np.ndarray) -> np.ndarray:
    population, sectors = ctx.population, ctx.settings.sectors
    zone = np.full(len(population.person_id), -1, np.int32)
    if "work" not in ctx.settings.purposes:
        return zone
    workers = np.flatnonzero(population.worker)
    coefficients = ctx.coefficients.work_location
    commute = coefficients["commute"]
    sizes = np.stack([ln_size(ctx.landuse, commute["sector_size"][sector]) for sector in sectors])
    zone[workers] = _shadow_priced(
        ctx,
        od,
        name="work",
        purpose="work",
        step=keys.WORK_LOCATION,
        persons=workers,
        kind=population.industry[workers],
        base=sizes + ctx.landuse.size(commute["zone_columns"]),
        capacity=np.stack([ctx.landuse.column(f"emp_{sector}") for sector in sectors]),
        coefficients=[commute] * len(sectors),
        pricing=coefficients["shadow_pricing"],
        stranded="workers have no reachable job in their sector and work from home full time",
        stays_home=_work_from_home(ctx, workers, coefficients["work_from_home"]),
    )
    return zone


def _school(ctx: ModelContext, od: np.ndarray) -> np.ndarray:
    population, levels = ctx.population, ctx.settings.school_levels
    zone = np.full(len(population.person_id), -1, np.int32)
    if "education" not in ctx.settings.purposes:
        return zone
    students = np.flatnonzero(population.student)
    coefficients = ctx.coefficients.school_location
    by_level = [coefficients["levels"][level] for level in levels]
    zone[students] = _shadow_priced(
        ctx,
        od,
        name="school",
        purpose="education",
        step=keys.SCHOOL_LOCATION,
        persons=students,
        kind=population.student[students] - 1,
        base=np.stack([ln_size(ctx.landuse, level["size"]) for level in by_level]),
        capacity=np.stack([ctx.landuse.column(f"enrol_{level}") for level in levels]),
        coefficients=by_level,
        pricing=coefficients["shadow_pricing"],
        stranded="students have no reachable school of their level and make no education tours",
    )
    return zone


def _work_from_home(ctx: ModelContext, workers: np.ndarray, coefficients: dict) -> Callable[[np.ndarray], np.ndarray]:
    """Who of `workers` works from home full time, as a function of their commute destination logsums."""
    population = ctx.population
    household = population.household_index[workers]
    by_sector = np.array([coefficients["sector"][sector] for sector in ctx.settings.sectors])
    utility = (
        coefficients["constant"]
        + coefficients["part_time"] * (population.worker[workers] == 2)
        + coefficients["income_100k"] * population.income[household] / 100_000
        + by_sector[population.industry[workers]]
    )
    for name, coefficient in coefficients["person_columns"].items():
        utility += coefficient * population.column(name, workers)
    chooser_keys = _rng.chooser_keys(ctx.settings.seed, keys.WORK_FROM_HOME, population.person_id[workers])
    alt_keys = _rng.alt_keys(np.arange(2))  # 0 commute, 1 home

    def stays_home(logsum: np.ndarray) -> np.ndarray:
        reachable = np.isfinite(logsum)  # a worker with no zone to commute to stays home
        home = utility + coefficients["commute_logsum"] * np.where(reachable, logsum, 0.0)
        choice = _choice.mnl_choose(np.column_stack([np.zeros_like(home), home]), chooser_keys, alt_keys)
        return (choice == 1) | ~reachable

    return stays_home


def _shadow_priced(
    ctx: ModelContext,
    od: np.ndarray,
    name: str,
    purpose: str,
    step: int,
    persons: np.ndarray,
    kind: np.ndarray,
    base: np.ndarray,
    capacity: np.ndarray,
    coefficients: list[dict],
    pricing: dict,
    stranded: str,
    stays_home: Callable[[np.ndarray], np.ndarray] | None = None,
) -> np.ndarray:
    """Usual zone of each of `persons`, HOME for those who stay home.

    Shadow prices are added to `base` [K, Z] until the expected choosers of each kind are distributed like its
    `capacity` [K, Z]; zones without capacity are unavailable. The prices start from `ctx.shadow_prices[name]` and
    stay there. Persons who reach no zone are counted in a warning that ends with `stranded`.
    """
    base = np.where(capacity > 0, base, -np.inf)
    population = ctx.population
    household = population.household_index[persons]
    choice = GroupedChoice(
        ctx,
        od,
        origin=population.home_zone[household],
        kind=kind,
        segment=ctx.person_segment(ctx.location_segment(), persons),
        purpose_of_kind=np.full(len(base), ctx.settings.purposes.index(purpose)),
        coefficients=coefficients,
    )
    shadow = ctx.shadow_prices.setdefault(name, np.zeros(base.shape))

    def travellers() -> np.ndarray:
        if stays_home is None:
            return np.ones(persons.size, bool)
        return ~stays_home(choice.logsums(base + shadow))

    iteration, error, history = 0, np.inf, []
    while error > pricing["tolerance"] and iteration < pricing["max_iterations"]:
        iteration += 1
        start = time.perf_counter()
        expected = choice.expected(base + shadow, travellers())
        # Capacity that nobody can reach takes no choosers, so targets and expected values have the same totals
        reached = np.where(expected > 0, capacity, 0.0)
        total = reached.sum(axis=1)
        target = reached * (expected.sum(axis=1) / np.where(total > 0, total, 1.0))[:, None]
        error = update_shadow_prices(shadow, target, expected, pricing["damping"], history)
        seconds = time.perf_counter() - start
        logger.debug("%s location: shadow pricing iteration %d, error %.3g, %.3f s", name, iteration, error, seconds)
    logger.info("%s location: %d shadow pricing iterations, last error %.2g", name, iteration, error)

    travels = travellers()
    zone = choice.choose(base + shadow, _rng.chooser_keys(ctx.settings.seed, step, population.person_id[persons]))
    if unplaced := np.count_nonzero(zone < 0):
        logger.warning("%s location: %d of %d %s", name, unplaced, persons.size, stranded)
    zone[~travels] = HOME
    return zone
