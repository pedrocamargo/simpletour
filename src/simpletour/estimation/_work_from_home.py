"""Whether workers work from home, full time or on some days a week."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from simpletour._data.settings import wfh_tiers
from simpletour._steps import destination, location, logsums, measures
from simpletour._steps.common import term_codes
from simpletour.estimation._destination import _require_prices
from simpletour.estimation._linear import linear, power_columns, term_columns
from simpletour.estimation._spec import by_alternative

if TYPE_CHECKING:
    from simpletour.estimation._spec import EstimationData
    from simpletour.estimation._survey import Survey


def work_from_home(survey: Survey) -> EstimationData:
    """The logit over commuting and the tiers of work from home, one row per worker, with the places of
    `work_from_home` in `work_location.yml`

    The observed choice is `works_from_home` of the survey's persons, and with hybrid tiers `wfh_tier`, coded as in
    the outputs. The commute logsum is that of the location choice with the model's shadow prices: call `run_long_term`
    first, and after each `load_coefficients` or `load_state`, or this raises. A linear term has one place, such as
    `work_from_home.income_100k`; a form one per coefficient, such as `work_from_home.income_100k.values.1`, and a
    box_cox its power too, `work_from_home.income_100k.power`.
    """
    _require_prices(survey, "work_from_home")
    ctx = survey._context()
    population, sectors = ctx.population, ctx.settings.sectors
    section = ctx.coefficients.work_location["work_from_home"]
    tiers = wfh_tiers(section)

    choice = location.work_choice(ctx)
    workers = choice.persons
    purpose = ctx.settings.usual_location.index("work")
    logsums.need(ctx, purpose)
    grouped = destination.GroupedChoice(
        ctx,
        origin=population.home_zone[population.household_index[workers]],
        kind=choice.kind,
        segment=ctx.person_segment(ctx.segment, workers),
        purpose_of_kind=np.full(len(choice.base), purpose),
        coefficients=choice.coefficients,
        persons=workers,
    )
    logsum = grouped.logsums(choice.base + ctx.shadow_prices.get("work", 0.0))

    column = "wfh_tier" if section["hybrid"] else "works_from_home"
    if column not in population.person_columns:
        raise ValueError(f"work_from_home: the persons need a {column} column")
    code = np.nan_to_num(population.person_columns[column][workers], nan=-1.0)
    known, reachable = code >= 0, np.isfinite(logsum)
    if (bad := known & ~np.isin(code, np.arange(1 + len(tiers)))).any():
        raise ValueError(f"work_from_home: {column} must be from 0 to {len(tiers)}, got {code[bad][0]:g}")
    keep = known & reachable
    dropped = {f"no {column}": int((~known).sum()), "no reachable job": int((known & ~reachable).sum())}

    chosen = code[keep].astype(np.int64)
    v = location.tier_utilities(ctx, workers, section)(logsum)[keep]
    log_probability = v[np.arange(len(chosen)), chosen] - np.log(np.exp(v).sum(axis=1))

    persons, commute = workers[keep], logsum[keep]
    household = population.household_index[persons]
    income = population.income[household] / 100_000
    places, columns, powers = [], [], {}

    def of_codes(tier: int, x: np.ndarray, rest: float = 0.0) -> np.ndarray:
        out = np.full((len(persons), 1 + len(tiers)), rest)
        out[:, tier] = x
        return out

    def add(place: str, tier: int, x: np.ndarray) -> None:
        places.append(place)
        columns.append(of_codes(tier, x))

    for tier, (name, coefficients) in enumerate(tiers.items(), 1):
        prefix = "work_from_home" if name == "home" else f"work_from_home.hybrid.{name}"
        add(f"{prefix}.constant", tier, np.ones(len(persons)))
        add(f"{prefix}.part_time", tier, population.worker[persons] == 2)
        for s, sector in enumerate(sectors):
            add(f"{prefix}.sector.{sector}", tier, population.industry[persons] == s)
        terms = {"income_100k": (coefficients["income_100k"], income)}
        terms["commute_logsum"] = (coefficients["commute_logsum"], commute)
        for person_column, term in coefficients["person_columns"].items():
            terms[f"person_columns.{person_column}"] = (term, population.column(person_column, persons))
        for zone_column, term in coefficients["zone_columns"].items():
            x = measures.zone_column(ctx, zone_column)[population.home_zone[household]]
            terms[f"zone_columns.{zone_column}"] = (term, x)
        for key, (term, x) in terms.items():
            stem, codes = f"{prefix}.{key}", term_codes(ctx, term, persons)
            for place, values in term_columns(stem, term, x, codes).items():
                add(place, tier, values)
            for place, (power_place, power, shifted) in power_columns(stem, term, x, codes).items():
                powers[place] = (power_place, power, of_codes(tier, shifted, 1.0))

    weight = survey.weights["persons"][persons]
    return linear(
        survey.model,
        "work_from_home",
        "work_location",
        places,
        columns,
        chosen,
        weight / weight.mean(),
        log_probability,
        {reason: n for reason, n in dropped.items() if n},
        {"household_id": population.household_id[household], "person_id": population.person_id[persons]},
        by_alternative(
            lambda column: survey._values(column, persons=persons),
            {"commute": 0} | {name: code for code, name in enumerate(tiers, 1)},
        ),
        powers,
    )
