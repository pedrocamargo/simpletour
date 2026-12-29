"""Tour destinations and the usual work and school locations: one grouped choice over zones."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import pandas as pd

from simpletour import _forms
from simpletour._steps import destination, location, logsums, measures
from simpletour.estimation._spec import EstimationData, Result, Spec, _set_term, _unshared, _values

if TYPE_CHECKING:
    from simpletour._context import ModelContext
    from simpletour.estimation._survey import Survey

# Utilities held at once while the choosers' utilities over all zones are computed
BLOCK = 1_000_000
# How `estimate_usual_location` solves the prices, and its steps for the gradient and the observations' scores
PRICE_TOLERANCE = 1e-7
PRICE_ITERATIONS = 2000
GRADIENT_STEP = 1e-5
SCORE_STEP = 1e-4

logger = logging.getLogger(__name__)


def tour_destination(survey: Survey, purpose: str, *, alternatives: int | None = None) -> EstimationData:
    """The destinations of the purpose's tours, with the places of `tour_destination.yml`

    The size term has `<purpose>.size.<column>`, weights or, with `size_form: separate`, coefficients, and, with
    `size_form: log_sum`, `<purpose>.size_scale`. The distance and time terms have a place per coefficient, such as
    `<purpose>.distance.linear`, `<purpose>.time` (linear), `<purpose>.distance.values.0` of a spline and, for those
    of a segment, `<purpose>.segments.<segment>.distance.linear`; the power of a box_cox term is
    `<purpose>.distance.power`, and the other fixed parameters, such as knots, are not estimated.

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
    ctx = survey._context()
    index = ctx.settings.purposes.index(purpose)
    entry = ctx.coefficients.tour_destination[purpose]
    tours = survey._tours
    of_purpose = tours.purpose == index
    known = of_purpose & (tours.destination >= 0)
    return _data(
        survey,
        ctx,
        "tour_destination",
        index,
        person=tours.person_index[known],
        chosen=tours.destination[known],
        weight=survey.weights["tours"][known],
        kind=np.zeros(np.count_nonzero(known), np.int64),
        tours=np.flatnonzero(known),
        base=destination.zone_utility(ctx, entry)[None],
        section=purpose,
        coefficients=entry,
        sizes={f"{purpose}.size": entry["size"]},
        constants=destination.zone_constants(ctx.landuse, entry)[None],
        dropped={"no destination": int(np.count_nonzero(of_purpose & ~known))},
        alternatives=alternatives,
    )


def work_location(survey: Survey, *, alternatives: int | None = None, districts: str | None = None) -> EstimationData:
    """The usual work zones of the workers with a `work_zone_id`, with the places of `work_location.yml`

    The shadow prices of the model enter as an offset, as in application, and must be those of its current
    coefficients: call `run_long_term` before the first estimate and after each `load_coefficients` or
    `load_state`, or this raises. One pass is not an estimate, as the estimates move the prices:
    `estimate_usual_location` solves the prices at every value of the coefficients. `alternatives` as in
    `tour_destination`.

    `districts` names a land-use column of district ids, which gives each district a constant of its own, a free beta
    `commute.district.<id>`, but for the most chosen one, held at 0. They stand in for the zone effects that shadow
    prices capture in application: `estimate` reports them and `Result.write` writes none of them.
    """
    _require_prices(survey, "work_location")
    data = _data(**_work_inputs(survey, survey._context()), alternatives=alternatives, districts=districts)
    data._usual = (survey, "work")
    return data


def _work_inputs(survey: Survey, ctx: ModelContext) -> dict[str, Any]:
    """What `_data` takes for the usual work zones of the survey's workers in `ctx`"""
    choice = location.work_choice(ctx)
    prices = np.broadcast_to(ctx.shadow_prices.get("work", 0.0), choice.base.shape)
    commute = ctx.coefficients.work_location["commute"]
    zone = ctx.work_zone[choice.persons]
    known = zone >= 0
    persons = choice.persons[known]
    return {
        "survey": survey,
        "ctx": ctx,
        "name": "work_location",
        "purpose": ctx.settings.usual_location.index("work"),
        "person": persons,
        "chosen": zone[known],
        "weight": survey.weights["persons"][persons],
        "kind": choice.kind[known].astype(np.int64),
        "base": choice.base + prices,
        "section": "commute",
        "coefficients": commute,
        "sizes": {f"commute.sector_size.{sector}": commute["sector_size"][sector] for sector in ctx.settings.sectors},
        "constants": prices,
        "dropped": {
            "no work zone": int(np.count_nonzero(zone == -1)),
            "works from home": int(np.count_nonzero(zone == location.HOME)),
        },
    }


def school_location(
    survey: Survey, level: str, *, alternatives: int | None = None, districts: str | None = None
) -> EstimationData:
    """The usual school zones of the students of the level with a `school_zone_id`, `school_location.yml`

    Shadow prices, `alternatives` and `districts` as in `work_location`, the constants named
    `levels.<level>.district.<id>`.
    """
    _require_prices(survey, "school_location")
    data = _data(**_school_inputs(survey, survey._context(), level), alternatives=alternatives, districts=districts)
    data._usual = (survey, level)
    return data


def _school_inputs(survey: Survey, ctx: ModelContext, level: str) -> dict[str, Any]:
    """What `_data` takes for the usual school zones of the survey's students of the level in `ctx`"""
    row = ctx.settings.school_levels.index(level)
    choice = location.school_choice(ctx)
    students = choice.persons[choice.kind == row]
    zone = ctx.school_zone[students]
    known = zone >= 0
    persons = students[known]
    entry = choice.coefficients[row]
    prices = np.broadcast_to(ctx.shadow_prices.get("school", 0.0), choice.base.shape)[[row]]
    return {
        "survey": survey,
        "ctx": ctx,
        "name": "school_location",
        "purpose": ctx.settings.usual_location.index("school"),
        "person": persons,
        "chosen": zone[known],
        "weight": survey.weights["persons"][persons],
        "kind": np.zeros(persons.size, np.int64),
        "base": choice.base[[row]] + prices,
        "section": f"levels.{level}",
        "coefficients": entry,
        "sizes": {f"levels.{level}.size": entry["size"]},
        "constants": prices,
        "dropped": {"no school zone": int(np.count_nonzero(~known))},
    }


def estimate_usual_location(data: EstimationData, spec: Spec) -> Result:
    """Estimate a usual location with its shadow prices solved at every value of the coefficients

    The likelihood of the observed zones is maximised over the free betas (with SciPy's L-BFGS-B), each of its values
    taken at the shadow prices that the model's location choice gives with those coefficients, on the same skims,
    logsums and cars: a profile likelihood, whose estimates and prices agree. The skims must be those of a converged
    run. The prices are solved more tightly than the model's settings ask, so that the likelihood is smooth.

    The shadow prices match every zone's capacity, so they take up whatever depends on the zone alone: the size
    terms and zone columns can't be estimated here and keep the file's values, and district constants have no place.
    The robust standard errors are from the observations' scores, by central differences, so they count the response
    of the prices.

    The model keeps the zones and shadow prices of the last of these choices, but its own coefficients: `write` the
    result, which loads it, and call `run_long_term` before what reads the shadow prices.

    Parameters
    ----------
    data : EstimationData
        Of `work_location` or `school_location`, without `districts`: its survey and choosers. The profile likelihood
        computes its own probabilities, not those of the data's table.
    spec : Spec
        Of the data.

    Returns
    -------
    Result
        Whose `raw` holds SciPy's `OptimizeResult`.
    """
    from scipy.optimize import minimize

    if data._usual is None:
        raise ValueError(f"estimate_usual_location takes the data of work_location or school_location, not {data.name}")
    if "district.0" in data.table:
        raise ValueError(
            f"{data.name}: estimate_usual_location takes data built without `districts`, whose constants the shadow "
            "prices stand for"
        )
    if spec._extras:
        raise ValueError(f"{data.name}: estimate_usual_location takes no survey terms")
    survey, usual = data._usual
    model, ctx = survey.model, survey.model._context
    work = usual == "work"
    name = data.name
    choose = location.work if work else location.school
    observed = survey._context()  # once: its logsums are computed on the first call

    def inputs() -> dict[str, Any]:
        return _work_inputs(survey, observed) if work else _school_inputs(survey, observed, usual)

    betas = {beta.name: beta for place in spec._places for beta in _betas(spec._at(place))}
    of_zones = ("size.", ".size_scale", ".zone_columns.")
    if zonal := [p for p in spec._places if any(part in p for part in of_zones) and any(_betas(spec._at(p)))]:
        raise ValueError(
            f"{name}: {', '.join(zonal)} depend on the zone alone, which the shadow prices take up: they can't be "
            "estimated with them"
        )
    names = list(betas)
    original = getattr(ctx.coefficients, name)
    current = _unshared(original)  # so that a place is set without those that share it in the file
    current["shadow_pricing"] = current["shadow_pricing"] | {
        "tolerance": PRICE_TOLERANCE,
        "max_iterations": PRICE_ITERATIONS,
        "method": "prices",  # the likelihood reads no cap
    }
    purpose = ctx.settings.usual_location.index("work" if work else "school")

    def log_probability(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        for place, value in _values(spec, dict(zip(names, x, strict=True))).items():
            if place in data._terms:
                section, of_segment, part, k = data._terms[place]
                entry = current
                for key in section.split("."):
                    entry = entry[key]
                _set_term(entry, of_segment, part, k, value)
                continue
            *keys, last = place.split(".")
            node = current
            for key in keys:
                node = node[key]
            node[last] = value
        if any(p.endswith(".power") for p in spec._places):  # the basis functions kept are of earlier powers
            ctx.od_terms.clear()
            observed.od_terms.clear()
        logsums.need(ctx, purpose)
        model._step("location", lambda c: choose(c, c.segment))
        observed.shadow_prices = dict(ctx.shadow_prices)
        return _log_probability(**inputs())

    def negative(x: np.ndarray) -> float:
        probability, weight = log_probability(x)
        return -float(weight @ probability)

    try:
        setattr(ctx.coefficients, name, current)
        start = np.array([betas[n].init_value for n in names], float)
        initial = -negative(start)
        bounds = [(betas[n].lower_bound, betas[n].upper_bound) for n in names]
        fit = minimize(negative, start, method="L-BFGS-B", bounds=bounds, options={"eps": GRADIENT_STEP})
        steps = SCORE_STEP * np.maximum(1.0, np.abs(fit.x))
        scores = np.stack(
            [
                (log_probability(fit.x + step)[0] - log_probability(fit.x - step)[0]) / (2 * h)
                for step, h in zip(np.diag(steps), steps, strict=True)
            ],
            axis=1,
        )
        probability, weight = log_probability(fit.x)  # the model is left at the estimates' prices
        bread = np.linalg.inv((weight[:, None] * scores).T @ scores)
        meat = (weight[:, None] ** 2 * scores).T @ scores
        error = np.sqrt(np.diag(bread @ meat @ bread))
    finally:
        setattr(ctx.coefficients, name, original)
        ctx.current_shadow_prices = False  # of the estimates, not of the model's coefficients
        ctx.fixed_long_term = False  # the zones are no longer loaded ones
    estimates = pd.DataFrame(
        {"value": fit.x, "robust_std_err": error, "robust_t_stat": fit.x / error},
        index=pd.Index(names, name="name"),
    )
    return Result(
        estimates=estimates,
        values=_values(spec, dict(zip(names, fit.x, strict=True))),
        loglike=float(weight @ probability),
        initial_loglike=initial,
        observations=probability.size,
        converged=bool(fit.success),
        raw=fit,
        data=data,
    )


def _betas(node: Any) -> Iterator[Any]:
    """The Biogeme Betas in what a place holds"""
    from biogeme.expressions import Beta

    if isinstance(node, list):
        for value in node:
            yield from _betas(value)
    elif isinstance(node, Beta):
        yield node
    elif hasattr(node, "get_children"):
        for child in node.get_children():
            yield from _betas(child)


class _Column(NamedTuple):
    """A basis function of a distance, time or same-district term of a location entry"""

    name: str  # its place under the section, such as `distance.linear` or `segments.1.time`
    term: tuple[Any, str, int]  # its segment (None: the entry's), the term's key, and its coefficient's position
    coefficient: float
    basis: np.ndarray  # float32 [Z, Z]; [D, D] where `district` is given
    codes: list[int]  # of `destination.term_segment`: the choosers whom it enters
    district: np.ndarray | None = None  # int32 [Z]: the district index of each zone, by which `basis` is
    # Of a box_cox coefficient: its term's place under the section, the power's suffix (`_forms.powers`), the file's
    # power and x + shift - 1, as `basis`
    power: tuple[str, str, float, np.ndarray] | None = None


def _columns(ctx: ModelContext, coefficients: dict) -> list[_Column]:
    """The columns of a location entry's distance, time and same-district terms, and then of those of its segments"""
    segments = coefficients["segments"]["values"]
    fields = ("distance", "time", "same_district") if ctx.settings.districts else ("distance", "time")
    held = [(None, field, coefficients[field]) for field in fields]
    held += [
        (segment, field, term) for segment, own in segments.items() for field, term in own.items() if field in fields
    ]
    sets = destination.term_sets(ctx, coefficients)

    def enters(field: str, segment: Any, code: int | None) -> list[int]:
        return [index for index, own in enumerate(sets) if own[field][1] == (segment, code)]

    columns = []
    for segment, field, term in held:
        stem = field if segment is None else f"segments.{segment}.{field}"
        if field == "same_district":  # a number
            district, same = destination.district_basis(ctx)
            columns.append(_Column(stem, (segment, field, 0), term, same, enters(field, segment, None), district))
            continue
        basis_of_zones = [
            (code, basis) for code, part in _forms.parts(term) for basis in destination.od_basis(ctx, field, part)
        ]
        parts = zip(_forms.places(stem, term), _forms.coefficients(term), basis_of_zones, strict=True)
        powers = {k: (stem, suffix, power) for suffix, (k, power) in _forms.powers(term).items()}
        if powers:
            unit = _forms.parts(_forms.unit_power(term))
            unit = [basis for _, part in unit for basis in destination.od_basis(ctx, field, part)]
        columns += [
            _Column(
                name,
                (segment, field, k),
                coefficient,
                basis,
                enters(field, segment, code),
                power=(*powers[k], unit[k]) if k in powers else None,
            )
            for k, (name, coefficient, (code, basis)) in enumerate(parts)
        ]
    return columns


def _term_segment(ctx: ModelContext, coefficients: dict, person: np.ndarray, segment: np.ndarray) -> np.ndarray:
    """`destination.term_segment` of each person, of logsum segment `segment`"""
    group = destination.term_segment(ctx, coefficients, persons=person, segment=segment)
    return np.broadcast_to(group, person.shape)


class _ZoneColumn(NamedTuple):
    """A basis function of a `zone_columns` term of a location entry"""

    name: str  # its place under `zone_columns`: the column, and for a form the coefficient's key
    term: tuple[str, int]  # the column, and the coefficient's position
    coefficient: float
    basis: np.ndarray  # float64 [Z]
    power: tuple[str, str, float, np.ndarray] | None = None  # as `_Column.power`


def _zone_columns(ctx: ModelContext, coefficients: dict) -> list[_ZoneColumn]:
    out = []
    for column, term in coefficients["zone_columns"].items():
        basis_of_zones = _forms.basis(term, measures.zone_column(ctx, column))
        parts = zip(_forms.names(term), _forms.coefficients(term), basis_of_zones, strict=True)
        linear = term["form"] == "linear"  # whose key is the term's own
        powers = {k: (column, suffix, power) for suffix, (k, power) in _forms.powers(term).items()}
        unit = _forms.basis(_forms.unit_power(term), measures.zone_column(ctx, column)) if powers else []
        out += [
            _ZoneColumn(
                column if linear else f"{column}.{name}",
                (column, k),
                coefficient,
                basis,
                (*powers[k], unit[k]) if k in powers else None,
            )
            for k, (name, coefficient, basis) in enumerate(parts)
        ]
    return out


def _places(
    section: str, coefficients: dict, columns: list[_Column], sizes: dict, zone_columns: list[_ZoneColumn]
) -> dict:
    """The places of a destination choice and the file's values"""
    values = {f"{section}.logsum": coefficients["logsum"]}
    values |= {f"{section}.{column.name}": column.coefficient for column in columns}
    values[f"{section}.intrazonal"] = coefficients["intrazonal"]
    if coefficients["size_form"] == "log_sum":
        values[f"{section}.size_scale"] = coefficients["size_scale"]
    values |= {f"{section}.zone_columns.{column.name}": column.coefficient for column in zone_columns}
    return values | {f"{place}.{column}": value for place, size in sizes.items() for column, value in size.items()}


def _log_probability(
    ctx: ModelContext,
    purpose: int,
    person: np.ndarray,
    chosen: np.ndarray,
    weight: np.ndarray,
    kind: np.ndarray,
    base: np.ndarray,
    coefficients: dict,
    **_: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """The engine's ln P of each available chooser's zone over all zones, and the weights, of mean 1"""
    position = logsums.need(ctx, purpose)
    columns = _columns(ctx, coefficients)
    origin = ctx.population.home_zone[ctx.population.household_index[person]]
    segment = ctx.person_segment(ctx.segment, person)
    group = _term_segment(ctx, coefficients, person, segment)
    open_ = np.isfinite(base[kind, chosen]) & np.isfinite(ctx.logsums[origin, position, segment, chosen])
    origin, segment, group, kind, chosen, weight = (
        values[open_] for values in (origin, segment, group, kind, chosen, weight)
    )
    n_zones = len(ctx.landuse.zone_ids)
    zones = np.arange(n_zones)
    result = np.empty(chosen.size)
    block = max(1, BLOCK // n_zones)
    for start in range(0, chosen.size, block):
        rows = slice(start, start + block)
        of_rows = (origin[rows], segment[rows], group[rows], kind[rows])
        v = _utility(ctx, position, columns, *of_rows, base, coefficients, zones)[0]
        result[rows] = v[np.arange(v.shape[0]), chosen[rows]] - _log_sum(v)
    return result, weight / weight.mean()


def _utility(
    ctx: ModelContext,
    position: int,
    columns: list[_Column],
    origin: np.ndarray,
    segment: np.ndarray,
    group: np.ndarray,
    kind: np.ndarray,
    base: np.ndarray,
    coefficients: dict,
    zones: np.ndarray,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """V of choosers at `zones`, int (choosers, alternatives) or (zones), and what each shared coefficient multiplies"""
    o = origin[:, None]
    terms = {"logsum": ctx.logsums[o, position, segment[:, None], zones].astype(np.float64)}
    for column in columns:
        enters = np.isin(group, column.codes)[:, None]
        at = (o, zones) if column.district is None else (column.district[o], column.district[zones])
        terms[column.name] = np.where(enters, column.basis[at], 0).astype(np.float64)
    terms["intra"] = (zones == o).astype(np.float64)
    by_term = (coefficients["logsum"], *(column.coefficient for column in columns), coefficients["intrazonal"])
    v = base[kind[:, None], zones]
    with np.errstate(invalid="ignore"):  # an unreachable zone's logsum is -inf
        for coefficient, values in zip(by_term, terms.values(), strict=True):
            v += coefficient * values
    if coefficients["district_pairs"]:  # fixed: no beta, so the likelihood has them in its offset
        district, table = destination.district_basis(ctx, coefficients["district_pairs"])
        terms["pairs"] = table[district[o], district[zones]].astype(np.float64)
        v += terms["pairs"]
    v[~np.isfinite(v)] = -np.inf
    return v, terms


def _require_prices(survey: Survey, name: str) -> None:
    if not survey.model._context.current_shadow_prices:
        raise ValueError(
            f"{name}: the shadow prices are not of the model's coefficients: call `run_long_term()` first, and "
            "after each `load_coefficients` or `load_state`; `estimate_usual_location` solves them with the estimates"
        )


def _data(
    survey: Survey,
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
    constants: np.ndarray,
    dropped: dict[str, int],
    alternatives: int | None,
    districts: str | None = None,
    tours: np.ndarray | None = None,
) -> EstimationData:
    """The data of the grouped destination choice of some choosers

    Parameters
    ----------
    purpose : int
        The purpose whose destination logsums the choice reads.
    person, chosen, weight, kind : np.ndarray
        [n]: the person index, observed zone index, weight and kind of each chooser.
    tours : np.ndarray, optional
        [n]: the row of each chooser's tour among the survey's.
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
    columns = _columns(ctx, coefficients)
    n_zones = len(ctx.landuse.zone_ids)
    origin = ctx.population.home_zone[ctx.population.household_index[person]]
    segment = ctx.person_segment(ctx.segment, person)
    group = _term_segment(ctx, coefficients, person, segment)

    # Availability is the engine's: a zone of the base that the logsums reach
    open_ = np.isfinite(base[kind, chosen]) & np.isfinite(ctx.logsums[origin, position, segment, chosen])
    dropped["zone unavailable"] = int(np.count_nonzero(~open_))
    person, chosen, weight, kind, origin, segment, group = (
        values[open_] for values in (person, chosen, weight, kind, origin, segment, group)
    )
    population = ctx.population
    keys = {"household_id": population.household_id[population.household_index[person]]}
    keys |= {"person_id": population.person_id[person]}
    if tours is not None:
        tours = tours[open_]
        keys["tour_id"] = survey._tours.tour_id[tours]
    n = person.size

    def utility(rows: np.ndarray, zones: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """V and its distance, time and logsum terms of the choosers `rows` at `zones`, int (rows, alternatives)"""
        of_rows = (origin[rows], segment[rows], group[rows], kind[rows])
        return _utility(ctx, position, columns, *of_rows, base, coefficients, zones)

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
        ctx, origin, kind, segment, np.full(len(base), purpose), [coefficients] * len(base), persons=person
    )
    engine = grouped.logsums(base)
    assert np.allclose(total, engine, rtol=0, atol=1e-8), f"{name}: the utilities differ from the engine's"

    v, terms = utility(np.arange(n), zones)
    is_open = np.isfinite(v) if alternatives is None else times > 0
    v = np.where(is_open, v + correction, -np.inf)
    log_probability = v[np.arange(n), choice] - _log_sum(v)

    terms["logsum"] = np.where(np.isfinite(terms["logsum"]), terms["logsum"], 0.0)
    separate = coefficients["size_form"] == "separate"
    enters = np.log1p if separate else np.asarray  # how a size column enters
    of_zones = {f"size.{column}": enters(ctx.landuse.column(column)) for size in sizes.values() for column in size}
    zone_columns = _zone_columns(ctx, coefficients)
    of_zones |= {f"zone.{column.name}": column.basis for column in zone_columns}
    # x + shift of the box_cox terms where they enter, and 1, whose transform is 0, elsewhere
    of_zones |= {f"shift.zone.{c.name}": c.power[3] + 1 for c in zone_columns if c.power}
    terms |= {key: values[zones] for key, values in of_zones.items()}
    for column in columns:
        if column.power:
            enters = np.isin(group, column.codes)[:, None]
            terms[f"shift.{column.name}"] = np.where(enters, column.power[3][origin[:, None], zones], 0) + 1.0
    if districts is not None:
        ids, district = np.unique(ctx.landuse.column(districts), return_inverse=True)
        picked = np.bincount(district[chosen], minlength=len(ids))
        # One constant is held for identification, as are those of the districts that nobody chose
        free = [d for d in np.flatnonzero(picked) if d != np.argmax(picked)]
        terms["district"] = district[zones]
    terms["offset"] = constants[kind[:, None], zones] + correction + terms.pop("pairs", 0.0)
    terms["open"] = is_open.astype(np.float64)
    table = keys | {"choice": choice.astype(np.int64), "weight": weight / weight.mean(), "kind": kind}
    table |= {f"{key}.{a}": values[:, a] for a in range(width) for key, values in terms.items()}

    values = _places(section, coefficients, columns, sizes, zone_columns)
    term_places: dict[str, tuple[str, Any, str, int | str]] = {
        f"{section}.{column.name}": (section, *column.term) for column in columns
    }
    term_places |= {
        f"{section}.zone_columns.{column.name}": (f"{section}.zone_columns", None, *column.term)
        for column in zone_columns
    }
    term_names = [column.name for column in columns]
    zone_names = [column.name for column in zone_columns]

    # The powers are places of the box_cox terms too
    powered = {}
    named: list[tuple[str, Any, str, tuple]] = [(column.name, column, section, column.term) for column in columns]
    named += [(f"zone.{c.name}", c, f"{section}.zone_columns", (None, *c.term)) for c in zone_columns]
    for key, column, of_section, (of_segment, field, _) in named:
        if column.power:
            stem, suffix, power, _ = column.power
            place = f"{of_section}.{stem}.{suffix}"
            values[place], term_places[place] = power, (of_section, of_segment, field, suffix)
            powered |= {f"{key}.{a}": (place, [f"shift.{key}.{a}"]) for a in range(width)}

    # A survey term of some zones enters the alternatives that are one of them
    def survey_terms(column: str, names: list[str]) -> dict[int, np.ndarray]:
        ids = {str(int(z)): i for i, z in enumerate(ctx.landuse.zone_ids)}
        if unknown := [name for name in names if name not in ids]:
            raise ValueError(f"unknown zone {unknown[0]}")
        x = survey._values(column, persons=person, tours=tours)
        of_names = np.isin(zones, [ids[name] for name in names])
        return {a: x * of_names[:, a] for a in np.flatnonzero(of_names.any(axis=0)).tolist()}

    def loglike(spec: Spec) -> Any:
        from biogeme.expressions import Elem, Variable, log
        from biogeme.models import loglogit

        shared = {"logsum": spec._at(f"{section}.logsum")}
        shared |= {key: spec._at(f"{section}.{key}") for key in term_names}
        shared["intra"] = spec._at(f"{section}.intrazonal")
        shared |= {f"zone.{column}": spec._at(f"{section}.zone_columns.{column}") for column in zone_names}
        by_kind = [[(column, spec._at(f"{place}.{column}")) for column in size] for place, size in sizes.items()]
        utilities, available = {}, {}
        if districts is not None:  # betas of the likelihood alone, which no file holds
            by_district: dict[int, Any] = dict.fromkeys(range(len(ids)), 0.0)
            by_district |= {int(d): spec.beta(f"{section}.district.{ids[d]:g}") for d in free}
        for a in range(width):
            available[a] = Variable(f"open.{a}")
            size = [sum(c * Variable(f"size.{column}.{a}") for column, c in weights) for weights in by_kind]
            if len(size) > 1:
                size = [sum((Variable("kind") == k) * of_kind for k, of_kind in enumerate(size))]
            if separate:  # each column's ln(1 + column) with its coefficient
                utility_a = size[0] + Variable(f"offset.{a}")
            else:  # A closed zone may have no size: 1 keeps the log, and its gradient, finite
                scale = spec._at(f"{section}.size_scale")
                utility_a = scale * log(size[0] + (1 - available[a])) + Variable(f"offset.{a}")
            utilities[a] = utility_a + sum(c * spec._variable(f"{key}.{a}") for key, c in shared.items())
            for extra in spec._extra(a):
                utilities[a] = utilities[a] + extra
            if districts is not None:
                utilities[a] += Elem(by_district, Variable(f"district.{a}"))
        return loglogit(utilities, available, Variable("choice"))

    return EstimationData(
        name=name,
        file=name,
        model=survey.model,
        table=pd.DataFrame(table),
        log_probability=log_probability,
        dropped={reason: count for reason, count in dropped.items() if count},
        values=values,
        loglike=loglike,
        floors={} if separate else {f"{section}.size_scale": 1e-6},  # the loader takes values above 0
        _terms=term_places,
        _powers=powered,
        _survey=survey_terms,
    )


def _log_sum(v: np.ndarray) -> np.ndarray:
    """ln of the sum of exp(v) of each row of choosers, who all have an open zone"""
    top = v.max(axis=1)
    return top + np.log(np.exp(v - top[:, None]).sum(axis=1))
