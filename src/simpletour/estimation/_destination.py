"""Tour destinations and the usual work and school locations: one grouped choice over zones."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from simpletour._steps import destination, location, logsums
from simpletour._steps.common import accelerate
from simpletour.estimation._spec import EstimationData, Result, Spec, _unshared, _values, estimate

if TYPE_CHECKING:
    from simpletour._context import ModelContext
    from simpletour.estimation._survey import Survey

# Utilities held at once while the choosers' utilities over all zones are computed
BLOCK = 1_000_000

logger = logging.getLogger(__name__)


def tour_destination(survey: Survey, purpose: str, alternatives: int | None = None) -> EstimationData:
    """The destinations of the purpose's tours, with the places of `tour_destination.yml`

    Parameters
    ----------
    survey : Survey
        The observed tours.
    purpose : str
        A purpose without a usual location.
    alternatives : int, optional
        None takes every zone; k takes the chosen zone and k draws with replacement from the model's probabilities, with
        the correction of the sampling.
    """
    ctx = survey.context()
    index = ctx.settings.purposes.index(purpose)
    entry = ctx.coefficients.tour_destination[purpose]
    tours = survey.tours
    of_purpose = tours.purpose == index
    known = of_purpose & (tours.destination >= 0)
    return _data(
        survey.model,
        ctx,
        "tour_destination",
        index,
        person=tours.person_index[known],
        chosen=tours.destination[known],
        weight=survey.weights["tours"][known],
        kind=np.zeros(np.count_nonzero(known), np.int64),
        base=destination.zone_utility(ctx, entry)[None],
        section=purpose,
        coefficients=entry,
        sizes={f"{purpose}.size": entry["size"]},
        zone_columns=entry["zone_columns"],
        constants=destination.zone_constants(ctx.landuse, entry)[None],
        dropped={"no destination": int(np.count_nonzero(of_purpose & ~known))},
        alternatives=alternatives,
    )


def work_location(survey: Survey, alternatives: int | None = None, districts: str | None = None) -> EstimationData:
    """The usual work zones of the workers with a `work_zone_id`, with the places of `work_location.yml`

    The shadow prices of the model enter as an offset, as in application, and must be those of its current
    coefficients: call `long_term_decisions` before the first estimate and after each `read_coefficients` or
    `load_state`, or this raises. One pass is not an estimate, as the estimates move the prices: repeat until they
    settle (`estimate_usual_location` does that). `alternatives` as in `tour_destination`.

    `districts` names a land-use column of district ids, which gives each district a constant of its own, a free beta
    `commute.district.<id>`, but for the most chosen one, held at 0. They stand in for the zone effects that shadow
    prices capture in application: `estimate` reports them and `Result.write` writes none of them.
    """
    _require_prices(survey, "work_location")
    ctx = survey.context()
    choice = location.work_choice(ctx)
    prices = np.broadcast_to(ctx.shadow_prices.get("work", 0.0), choice.base.shape)
    commute = ctx.coefficients.work_location["commute"]
    zone = ctx.work_zone[choice.persons]
    known = zone >= 0
    persons = choice.persons[known]
    return _data(
        survey.model,
        ctx,
        "work_location",
        ctx.settings.usual_location.index("work"),
        person=persons,
        chosen=zone[known],
        weight=survey.weights["persons"][persons],
        kind=choice.kind[known].astype(np.int64),
        base=choice.base + prices,
        section="commute",
        coefficients=commute,
        sizes={f"commute.sector_size.{sector}": commute["sector_size"][sector] for sector in ctx.settings.sectors},
        zone_columns=commute["zone_columns"],
        constants=prices,
        dropped={
            "no work zone": int(np.count_nonzero(zone == -1)),
            "works from home": int(np.count_nonzero(zone == location.HOME)),
        },
        alternatives=alternatives,
        districts=districts,
    )


def school_location(
    survey: Survey, level: str, alternatives: int | None = None, districts: str | None = None
) -> EstimationData:
    """The usual school zones of the students of the level with a `school_zone_id`, `school_location.yml`

    Shadow prices, `alternatives` and `districts` as in `work_location`, the constants named
    `levels.<level>.district.<id>`.
    """
    _require_prices(survey, "school_location")
    ctx = survey.context()
    row = ctx.settings.school_levels.index(level)
    choice = location.school_choice(ctx)
    students = choice.persons[choice.kind == row]
    zone = ctx.school_zone[students]
    known = zone >= 0
    persons = students[known]
    entry = choice.coefficients[row]
    prices = np.broadcast_to(ctx.shadow_prices.get("school", 0.0), choice.base.shape)[[row]]
    return _data(
        survey.model,
        ctx,
        "school_location",
        ctx.settings.usual_location.index("school"),
        person=persons,
        chosen=zone[known],
        weight=survey.weights["persons"][persons],
        kind=np.zeros(persons.size, np.int64),
        base=choice.base[[row]] + prices,
        section=f"levels.{level}",
        coefficients=entry,
        sizes={f"levels.{level}.size": entry["size"]},
        zone_columns={},
        constants=prices,
        dropped={"no school zone": int(np.count_nonzero(~known))},
        alternatives=alternatives,
        districts=districts,
    )


def estimate_usual_location(
    survey: Survey,
    usual: str,
    specify: Callable[[Spec], None],
    alternatives: int | None = None,
    districts: str | None = None,
    tolerance: float = 0.1,
    rounds: int = 20,
) -> tuple[Result, pd.DataFrame]:
    """Estimate a usual location until its estimates and the shadow prices agree

    Each round builds the data with the current shadow prices, estimates, puts the estimates into the model's
    coefficients and makes the location choice again, shadow priced with the model's settings of it, on the same skims,
    logsums and cars. The coefficients put in are extrapolated from the estimates of the last rounds, as they would
    otherwise settle slowly. The skims must be those of a converged run.

    The model keeps the zones and shadow prices of the last of these choices, but its own coefficients: `write` the
    result and `read_coefficients` it, and call `long_term_decisions` before what reads the shadow prices.

    Parameters
    ----------
    survey : Survey
        The observed usual zones.
    usual : str
        "work" for `work_location`, or a school level for `school_location`.
    specify : callable
        Fills the `Spec` of each round's data.
    alternatives, districts : optional
        As in `work_location`.
    tolerance : float, default 0.1
        Stops once no estimate differs from the value that the round's shadow prices are of by more than this share of
        its robust standard error.
    rounds : int, default 20
        The largest number of estimations.

    Returns
    -------
    Result
        Of the last round.
    pandas.DataFrame
        The estimates of every round, a row each.
    """
    model, ctx = survey.model, survey.model._context
    work = usual == "work"
    name = "work_location" if work else "school_location"
    choose = location.work if work else location.school
    original = getattr(ctx.coefficients, name)
    current = _unshared(original)  # so that a place is set without those that share it in the file
    history: list[pd.Series] = []
    updates: list = []  # of the betas, to extrapolate from
    held = None  # the betas that the shadow prices are of, in units of `unit`, the first standard errors
    try:
        setattr(ctx.coefficients, name, current)
        while True:
            if work:
                data = work_location(survey, alternatives, districts)
            else:
                data = school_location(survey, usual, alternatives, districts)
            spec = Spec(data)
            specify(spec)
            result = estimate(data, spec)
            history.append(result.estimates["value"])
            # the district constants aren't put into the model, and so move no price
            moving = result.estimates[~result.estimates.index.str.contains(".district.", regex=False)]
            if held is None:
                unit = moving["robust_std_err"].to_numpy()
                held = moving["value"].to_numpy() / unit
            else:
                change = moving["value"].to_numpy() / unit - held
                if np.abs(change * unit / moving["robust_std_err"]).max() <= tolerance:
                    break
                accelerate(held[None], change[None], updates)
            if len(history) == rounds:
                logger.warning("%s: the estimates haven't settled after %d rounds", name, rounds)
                break
            values = _values(spec, result.biogeme.get_beta_values() | dict(zip(moving.index, held * unit, strict=True)))
            for place, value in values.items():
                *keys, last = place.split(".")
                node = current
                for key in keys:
                    node = node[key]
                # the extrapolation may not take a size weight below 0
                node[last] = result.values[place] if "size." in place and np.less(value, 0) else value
            logsums.need(ctx, ctx.settings.usual_location.index("work" if work else "school"))
            model._step("location", lambda c: choose(c, c.segment))
            ctx.fixed_long_term = False  # the zones are no longer loaded ones
    finally:
        setattr(ctx.coefficients, name, original)
        if history:
            ctx.current_shadow_prices = False  # of the estimates, not of the model's coefficients
    return result, pd.DataFrame(history).reset_index(drop=True).rename_axis("round")


def _require_prices(survey: Survey, name: str) -> None:
    if not survey.model._context.current_shadow_prices:
        raise ValueError(
            f"{name}: the shadow prices are not of the model's coefficients: call `long_term_decisions()` first, and "
            "after each `read_coefficients` or `load_state`; `estimate_usual_location` repeats until they settle"
        )


def _data(
    model: Any,
    ctx: ModelContext,
    name: str,
    purpose: int,
    person: np.ndarray,
    chosen: np.ndarray,
    weight: np.ndarray,
    kind: np.ndarray,
    base: np.ndarray,
    section: str,
    coefficients: dict,
    sizes: dict[str, dict[str, float]],
    zone_columns: dict[str, float],
    constants: np.ndarray,
    dropped: dict[str, int],
    alternatives: int | None,
    districts: str | None = None,
) -> EstimationData:
    """The data of the grouped destination choice of some choosers

    Parameters
    ----------
    purpose : int
        The purpose whose destination logsums the choice reads.
    person, chosen, weight, kind : np.ndarray
        [n]: the person index, observed zone index, weight and kind of each chooser.
    base : np.ndarray
        float64 (K, Z): what the step gives its kernel for each kind.
    section : str
        The place of the coefficients that all kinds share, which `coefficients` holds.
    sizes : dict
        The size weights of each kind, by their place, in the order of the kinds.
    constants : np.ndarray
        float64 (K, Z): the fixed part of `base`, the zone constants or the shadow prices.
    """
    position = logsums.need(ctx, purpose)
    od = destination.distance_terms(ctx)
    n_zones = len(ctx.landuse.zone_ids)
    origin = ctx.population.home_zone[ctx.population.household_index[person]]
    segment = ctx.person_segment(ctx.segment, person)

    # Availability is the engine's: a zone of the base that the logsums reach
    open_ = np.isfinite(base[kind, chosen]) & np.isfinite(ctx.logsums[origin, position, segment, chosen])
    dropped["zone unavailable"] = int(np.count_nonzero(~open_))
    person, chosen, weight, kind, origin, segment = (
        values[open_] for values in (person, chosen, weight, kind, origin, segment)
    )
    n = person.size

    def utility(rows: np.ndarray, zones: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """V and its distance and logsum terms of the choosers `rows` at `zones`, int (rows, alternatives)"""
        o = origin[rows, None]
        terms = {
            "logsum": ctx.logsums[o, position, segment[rows, None], zones].astype(np.float64),
            "km": od[0][o, zones].astype(np.float64),
            "logkm": od[1][o, zones].astype(np.float64),
            "intra": (zones == o).astype(np.float64),
        }
        by_term = (
            coefficients["logsum"],
            coefficients["distance"]["linear"],
            coefficients["distance"]["log"],
            coefficients["intrazonal"],
        )
        v = base[kind[rows, None], zones]
        with np.errstate(invalid="ignore"):  # an unreachable zone's logsum is -inf
            for coefficient, values in zip(by_term, terms.values(), strict=True):
                v += coefficient * values
        v[~np.isfinite(v)] = -np.inf
        return v, terms

    # The log-sum over all zones, and the sampled choice sets: the chosen zone first, then the others drawn
    total = np.empty(n)
    width = n_zones if alternatives is None else alternatives + 1
    if alternatives is None:
        zones = np.broadcast_to(np.arange(n_zones), (n, n_zones))
        choice = chosen
    else:
        zones = np.repeat(chosen[:, None], width, axis=1)
        times = np.zeros((n, width))  # that each zone of the set is in it
        choice = np.zeros(n, np.int64)
    correction = np.zeros((n, width))
    block = max(1, BLOCK // n_zones)
    for start in range(0, n, block):
        rows = np.arange(start, min(n, start + block))
        v = utility(rows, np.broadcast_to(np.arange(n_zones), (rows.size, n_zones)))[0]
        total[rows] = _log_sum(v)
        if alternatives is None:
            continue
        for v_row, row in zip(v, rows, strict=True):
            probability = np.exp(v_row - total[row])
            generator = np.random.default_rng([ctx.settings.seed, row])
            draws = generator.choice(n_zones, alternatives, p=probability / probability.sum())
            counts = np.bincount(draws, minlength=n_zones)
            counts[chosen[row]] += 1
            others = np.flatnonzero(counts)
            others = others[others != chosen[row]]
            zones[row, 1 : 1 + others.size] = others
            here = zones[row, : 1 + others.size]
            times[row, : here.size] = counts[here]
            correction[row, : here.size] = np.log(counts[here]) - (v_row[here] - total[row])

    grouped = destination.GroupedChoice(
        ctx, od, origin, kind, segment, np.full(len(base), purpose), [coefficients] * len(base)
    )
    engine = grouped.logsums(base)
    assert np.allclose(total, engine, rtol=0, atol=1e-8), f"{name}: the utilities differ from the engine's"

    v, terms = utility(np.arange(n), zones)
    is_open = np.isfinite(v) if alternatives is None else times > 0
    v = np.where(is_open, v + correction, -np.inf)
    log_probability = v[np.arange(n), choice] - _log_sum(v)

    terms["logsum"] = np.where(np.isfinite(terms["logsum"]), terms["logsum"], 0.0)
    columns = {f"size.{column}": ctx.landuse.column(column) for size in sizes.values() for column in size}
    columns |= {f"zone.{column}": ctx.landuse.column(column) for column in zone_columns}
    terms |= {key: values[zones] for key, values in columns.items()}
    if districts is not None:
        ids, district = np.unique(ctx.landuse.column(districts), return_inverse=True)
        picked = np.bincount(district[chosen], minlength=len(ids))
        # One constant is held for identification, as are those of the districts that nobody chose
        free = [d for d in np.flatnonzero(picked) if d != np.argmax(picked)]
        terms["district"] = district[zones]
    terms["offset"] = constants[kind[:, None], zones] + correction
    terms["open"] = is_open.astype(np.float64)
    table = {"choice": choice.astype(np.int64), "weight": weight / weight.mean(), "kind": kind}
    table |= {f"{key}.{a}": values[:, a] for a in range(width) for key, values in terms.items()}

    values = {
        f"{section}.logsum": coefficients["logsum"],
        f"{section}.distance.linear": coefficients["distance"]["linear"],
        f"{section}.distance.log": coefficients["distance"]["log"],
        f"{section}.intrazonal": coefficients["intrazonal"],
    }
    values |= {f"{section}.zone_columns.{column}": value for column, value in zone_columns.items()}
    values |= {f"{place}.{column}": value for place, size in sizes.items() for column, value in size.items()}

    def loglike(spec: Spec) -> Any:
        from biogeme.expressions import Elem, Variable, log
        from biogeme.models import loglogit

        shared = {
            "logsum": spec.at(f"{section}.logsum"),
            "km": spec.at(f"{section}.distance.linear"),
            "logkm": spec.at(f"{section}.distance.log"),
            "intra": spec.at(f"{section}.intrazonal"),
        }
        shared |= {f"zone.{column}": spec.at(f"{section}.zone_columns.{column}") for column in zone_columns}
        by_kind = [[(column, spec.at(f"{place}.{column}")) for column in size] for place, size in sizes.items()]
        utilities, available = {}, {}
        if districts is not None:  # betas of the likelihood alone, which no file holds
            by_district: dict[int, Any] = dict.fromkeys(range(len(ids)), 0.0)
            by_district |= {int(d): spec.beta(f"{section}.district.{ids[d]:g}") for d in free}
        for a in range(width):
            available[a] = Variable(f"open.{a}")
            size = [sum(c * Variable(f"size.{column}.{a}") for column, c in weights) for weights in by_kind]
            if len(size) > 1:
                size = [sum((Variable("kind") == k) * of_kind for k, of_kind in enumerate(size))]
            # A closed zone may have no size: 1 keeps the log, and its gradient, finite
            utility_a = log(size[0] + (1 - available[a])) + Variable(f"offset.{a}")
            utilities[a] = utility_a + sum(c * Variable(f"{key}.{a}") for key, c in shared.items())
            if districts is not None:
                utilities[a] += Elem(by_district, Variable(f"district.{a}"))
        return loglogit(utilities, available, Variable("choice"))

    return EstimationData(
        name=name,
        file=name,
        model=model,
        table=pd.DataFrame(table),
        log_probability=log_probability,
        dropped={reason: count for reason, count in dropped.items() if count},
        values=values,
        loglike=loglike,
    )


def _log_sum(v: np.ndarray) -> np.ndarray:
    """ln of the sum of exp(v) of each row of choosers, who all have an open zone"""
    top = v.max(axis=1)
    return top + np.log(np.exp(v - top[:, None]).sum(axis=1))
