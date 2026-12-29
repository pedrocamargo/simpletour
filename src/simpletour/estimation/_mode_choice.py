"""The mode of the tours, with the hour terms held."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from simpletour import _forms
from simpletour import _terms as terms
from simpletour._data.settings import DEPARTURE_TERMS
from simpletour._steps import departure_mode
from simpletour._steps.common import UNREACHABLE_KM, road_matrix, term_codes
from simpletour.estimation._linear import power_columns, term_columns
from simpletour.estimation._spec import EstimationData, by_alternative

if TYPE_CHECKING:
    from simpletour.estimation._spec import Spec
    from simpletour.estimation._survey import Survey

_COST = terms.ESTIMATED_TERMS.index("cost")
_ROOT = -1  # of the tree's nodes, which are the modes by their rows, then the nests, then this
_AWAY = -2  # what a nest's logit chooses in the rows whose chosen mode is not below it: alone there, so ln P is 0


def mode_choice(survey: Survey) -> EstimationData:
    """The nested logit over the mode table's tree of the tours with an observed destination and mode, all purposes

    Its places are the level-of-service terms, constants, `person_columns` and `zone_columns` and `distance` terms and
    scales of `departure_mode.yml`. Where `time_scale` moves, the hour terms of the purpose move with it.
    """
    ctx, tours = survey._context(), survey._tours
    coefficients, settings, population = ctx.coefficients.departure_mode, ctx.settings, ctx.population
    modes = settings._mode_table
    observed = departure_mode.observed(ctx, tours)

    log_probability = observed["log_probability"][:, 0]
    reasons = {
        "no mode": tours.mode < 0,
        "no destination": tours.destination < 0,
    }
    forced = population.must_drive(tours.person_index) & (ctx.segment[tours.household_index] > 0)
    if forced.any():  # day visitors with a car, who are its drivers
        other = modes.kind[tours.mode] != terms.KINDS.index("car_driver")
        reasons["a day visitor with a car not as its driver"] = forced & other
    reasons["a mode that the model doesn't offer"] = np.isneginf(log_probability)
    keep, dropped = np.ones(len(tours), bool), {}
    for reason, out in reasons.items():
        dropped[reason] = int((keep & out).sum())
        keep &= ~out
    sample, household = tours.take(keep), tours.household_index[keep]

    # float64 (n, pairs): the engine's departure term over time_scale, which holds the hour terms in its units
    departure = observed["departure"][keep] / coefficients.time_scale[sample.purpose, None]
    # (n, modes, pairs), with what a mode's shifts of the hour terms add to its departure term
    offset = observed["offset"][keep] + observed["shift_pairs"][keep]
    open_pairs = np.isfinite(offset) & np.isfinite(departure)[:, None, :]
    offset = np.where(open_pairs, offset, 0.0)
    x = np.where(open_pairs[..., None], observed["terms"][keep], 0.0)  # (n, modes, pairs, terms)
    departure = np.where(np.isfinite(departure), departure, 0.0)
    n_pairs = departure.shape[1]

    # The tree that some tour reaches: each node's parent, and the nodes under each nest and the root
    n_modes = len(modes.names)
    offered = np.flatnonzero(open_pairs.any((0, 2))).tolist()
    available = {m: open_pairs[:, m].any(1) for m in offered}
    up = {m: n_modes + int(modes.nest[m]) if modes.nest[m] >= 0 else _ROOT for m in offered}
    under: dict[int, list[int]] = {}
    for m in offered:
        under.setdefault(up[m], []).append(m)
    nests = []  # the nests with a mode below, leaves first: the table lists parents first
    for n in reversed(range(len(modes.nests))):
        node = n_modes + n
        if node in under:
            nests.append(n)
            up[node] = n_modes + int(modes.nest_parent[n]) if modes.nest_parent[n] >= 0 else _ROOT
            under.setdefault(up[node], []).append(node)
            available[node] = np.any([available[child] for child in under[node]], axis=0)
    node_name = {m: modes.names[m] for m in offered} | {n_modes + n: f"nest.{modes.nests[n]}" for n in nests}
    # Under each nest and the root, the node on the path to the row's chosen mode
    path = {m: sample.mode == m for m in offered}  # whether the chosen mode is the node or below it
    for node in (n_modes + n for n in nests):
        path[node] = np.any([path[child] for child in under[node]], axis=0)
    chosen = {node: np.select([path[child] for child in children], children, _AWAY) for node, children in under.items()}

    weight = survey.weights["tours"][keep]
    columns: dict[str, np.ndarray] = {
        "household_id": population.household_id[household],
        "person_id": population.person_id[sample.person_index],
        "tour_id": sample.tour_id,
        "choice": sample.mode,
        "weight": weight / weight.mean(),
    }
    # Dummies of the row's purpose, car sufficiency and, for the cost, purpose and income band, which pick a coefficient
    n_bands = len(settings.income_bands) + 1
    of_row = {
        "purpose": (sample.purpose, len(settings.purposes)),
        "segment": (ctx.segment[household], terms.N_SEGMENTS),
        "cost": (sample.purpose * n_bands + population.income_band[household], len(settings.purposes) * n_bands),
    }
    for column, (key, n_keys) in of_row.items():
        columns |= {f"is.{column}.{k}": (key == k).astype(np.int8) for k in range(n_keys)}
    columns |= {f"d.{k}": departure[:, k] for k in range(n_pairs)}
    columns |= {f"in.{node_name[n_modes + n]}": path[n_modes + n].astype(np.int8) for n in nests}
    columns |= {f"av.{node_name[node]}": values.astype(np.int8) for node, values in available.items()}
    columns |= {f"choice.{node_name.get(node, 'root')}": values for node, values in chosen.items()}
    used = {m: np.flatnonzero(x[:, m].any((0, 1))).tolist() for m in offered}  # the terms of each mode
    in_use = sorted(set().union(*used.values()))
    with_offset = {m for m in offered if offset[:, m].any()}
    for m in offered:
        name = modes.names[m]
        for k in range(n_pairs):
            columns[f"open.{name}.{k}"] = open_pairs[:, m, k].astype(np.int8)
            if m in with_offset:
                columns[f"offset.{name}.{k}"] = offset[:, m, k]
            for t in used[m]:
                columns[f"x.{name}.{terms.ESTIMATED_TERMS[t]}.{k}"] = x[:, m, k, t]
    # The columns that person_columns may name: those of the model's population, whose files the loader checks
    own = survey.model._context.population
    named = []
    for name in {**population.person_columns, **population.hh_columns}:
        if name in own.person_columns or name in own.hh_columns:
            values = population.column(name, sample.person_index)
            if np.isfinite(values).all():
                named.append(name)
                columns[f"column.{name}"] = values
    # The land-use columns that zone_columns may name, at the destination
    zonal = []
    for name, by_zone in ctx.landuse.columns.items():
        values = by_zone[sample.destination]
        if np.isfinite(values).all():
            zonal.append(name)
            columns[f"zone.{name}"] = values

    purposes = {int(r): settings.purposes[r] for r in np.unique(sample.purpose)}
    values: dict[str, float | list[float]] = {}
    for r, purpose in purposes.items():
        for t in in_use:
            value = coefficients.mode_terms[r, terms.MODE_TERMS.index(terms.ESTIMATED_TERMS[t])]
            if t == _COST and ctx.bands > 1:  # by band, so that a specification can tell the bands apart
                value = np.broadcast_to(coefficients.cost_by_band[r], n_bands)
            values[f"utility.{purpose}.{terms.ESTIMATED_TERMS[t]}"] = value.tolist()
        for m in offered:
            values[f"constants.{purpose}.{modes.names[m]}"] = coefficients.asc[r, :, m].tolist()
        for n in nests:
            values[f"nesting.{purpose}.nest_scale.{modes.nests[n]}"] = float(coefficients.nest_scale[r, n])
        values[f"nesting.{purpose}.time_scale"] = float(coefficients.time_scale[r])
    of_column: dict[int, dict[str, str]] = {m: {} for m in offered}  # the table's column of each column term's place
    powered: dict[str, tuple[str, list[str]]] = {}  # of the columns of the box_cox terms
    sections = {
        "person_columns": (coefficients.person_columns, "column", named),
        "zone_columns": (coefficients.zone_columns, "zone", zonal),
    }
    for m in offered:
        for section, (by_mode, prefix, names) in sections.items():
            in_file = by_mode.get(modes.names[m], {})
            for name in names:
                term = in_file.get(name, {"form": "linear", "value": 0.0})
                place = f"{section}.{modes.names[m]}.{name}"
                if term["form"] == "linear":
                    values[place], of_column[m][place] = term["value"], f"{prefix}.{name}"
                    continue
                codes = term_codes(ctx, term, sample.person_index)
                basis = term_columns(place, term, columns[f"{prefix}.{name}"], codes)
                for (key, column), coefficient in zip(basis.items(), _forms.coefficients(term), strict=True):
                    columns[f"basis.{key}"] = column
                    values[key], of_column[m][key] = coefficient, f"basis.{key}"
                of_power = power_columns(place, term, columns[f"{prefix}.{name}"], codes)
                for key, (power_place, power, shifted) in of_power.items():
                    columns[f"shift.{key}"], values[power_place] = shifted, power
                    powered[f"basis.{key}"] = (power_place, [f"shift.{key}"])
    # The distance terms: each basis function at the road km of the leg there plus at that of the leg back
    road = road_matrix(ctx, "distance")
    legs = road[sample.origin, sample.destination], road[sample.destination, sample.origin]
    for m in offered:
        term = coefficients.distance.get(modes.names[m], {"form": "linear", "value": 0.0})
        there, back = ([np.where(km < UNREACHABLE_KM, b, 0) for b in _forms.basis(term, km)] for km in legs)
        places = _forms.places(f"distance.{modes.names[m]}", term)
        for key, out, ret, coefficient in zip(places, there, back, _forms.coefficients(term), strict=True):
            columns[f"basis.{key}"] = out + ret
            values[key], of_column[m][key] = coefficient, f"basis.{key}"
        # A Box-Cox is of each leg: 1, whose transform is 0, where there is no path
        of_legs = [power_columns(f"distance.{modes.names[m]}", term, km) for km in legs]
        for key, (power_place, power, _) in of_legs[0].items():
            names = [f"shift.{key}.{leg}" for leg in ("out", "ret")]
            for name, km, own in zip(names, legs, of_legs, strict=True):
                columns[name] = np.where(km < UNREACHABLE_KM, own[key][2], 1)
            values[power_place] = power
            powered[f"basis.{key}"] = (power_place, names)

    # X is (hours + shift) / time_scale, and the shifts of a person type's, segment's or mode's table stay: the
    # purposes with shifts keep their scale. Also those without a tour, which a scale under `all` moves
    shifted = [
        r
        for r in range(len(settings.purposes))
        if any(
            (getattr(coefficients, f"{t}_pt")[r] != getattr(coefficients, t)[r]).any()
            or getattr(coefficients, f"{t}_seg")[r].any()
            or getattr(coefficients, f"{t}_mode")[r].any()
            for t in DEPARTURE_TERMS
        )
    ]
    for r in shifted:
        values[f"nesting.{settings.purposes[r]}.time_scale"] = float(coefficients.time_scale[r])

    def loglike(spec: Spec) -> Any:
        from biogeme import models
        from biogeme.expressions import MultipleSum, Numeric, Variable, WeightedLogSumExp

        for r in shifted:
            place = f"nesting.{settings.purposes[r]}.time_scale"
            held = spec._at(place)
            if not (isinstance(held, (int, float)) and held == coefficients.time_scale[r]):
                raise ValueError(
                    f"mode_choice: departure shifts by person type, segment or mode don't move with {place}: keep it "
                    "at the file's value"
                )

        # The value of the row's purpose, car sufficiency or purpose and band: the commonest value, and what the keys
        # of the others add to it. Not a Biogeme Elem, which compiles to a switch: the cost's, in every period pair,
        # would take most of the time of building the likelihood
        def pick(column: str, choices: dict[int, Any]) -> Any:
            groups: dict[object, tuple[Any, list[int]]] = {}  # by number, or by expression
            for key, value in choices.items():
                same = value if isinstance(value, (int, float)) else id(value)
                groups.setdefault(same, (value, []))[1].append(key)
            (common, _), *others = sorted(groups.values(), key=lambda group: -len(group[1]))
            picked = common
            for value, keys in others:
                picked = picked + (value - common) * MultipleSum([Variable(f"is.{column}.{key}") for key in keys])
            return picked

        def by_purpose(place: str) -> Any:
            return pick("purpose", {r: spec._at(place.format(purpose)) for r, purpose in purposes.items()})

        beta = {t: by_purpose(f"utility.{{}}.{terms.ESTIMATED_TERMS[t]}") for t in in_use if t != _COST}
        if _COST in in_use:
            costs = {}  # of each purpose and band
            for r, purpose in purposes.items():
                value = spec._at(f"utility.{purpose}.cost")
                for b in range(n_bands):
                    costs[r * n_bands + b] = value[b] if isinstance(value, list) else value
            beta[_COST] = pick("cost", costs)
        time_scale = by_purpose("nesting.{}.time_scale")

        node_value = {}  # of each node: its constant and inclusive value
        for m in offered:
            name = modes.names[m]
            pairs = []  # the utility of each period pair over time_scale
            for k in range(n_pairs):
                legs = [beta[t] * Variable(f"x.{name}.{terms.ESTIMATED_TERMS[t]}.{k}") for t in used[m]]
                if m in with_offset:
                    legs.append(Variable(f"offset.{name}.{k}"))
                pairs.append(Variable(f"d.{k}") + MultipleSum(legs) / time_scale if legs else Variable(f"d.{k}"))
            constants = {r: spec._at(f"constants.{purpose}.{name}") for r, purpose in purposes.items()}
            value = pick(
                "segment",
                {s: pick("purpose", {r: v[s] for r, v in constants.items()}) for s in range(terms.N_SEGMENTS)},
            )
            for place, column in of_column[m].items():
                coefficient = spec._at(place)
                if not (isinstance(coefficient, (int, float)) and coefficient == 0):
                    value = value + coefficient * spec._variable(column)
            for extra in spec._extra(m):
                value = value + extra
            opened: list[Any] = [Variable(f"open.{name}.{k}") for k in range(n_pairs)]
            node_value[m] = value + time_scale * WeightedLogSumExp(pairs, opened)

        # The nests from the leaves up, as probabilities() does: each is its scale times the log-sum of its children
        # over that scale, and ln P is the sum of the logits of the nodes on the chosen mode's path
        def node_logit(node: int, scale: Any) -> Any:
            children = under[node]
            utility = {child: node_value[child] / scale for child in children}
            opened: dict[int, Any] = {child: Variable(f"av.{node_name[child]}") for child in children}
            choice = Variable(f"choice.{node_name.get(node, 'root')}")
            if node == _ROOT:
                return models.loglogit(utility, opened, choice)
            here = Variable(f"in.{node_name[node]}")
            node_value[node] = scale * WeightedLogSumExp(list(utility.values()), list(opened.values()))
            opened = {child: here * value for child, value in opened.items()}
            return models.loglogit(utility | {_AWAY: Numeric(0.0)}, opened | {_AWAY: 1 - here}, choice)

        logits = [node_logit(n_modes + n, by_purpose(f"nesting.{{}}.nest_scale.{modes.nests[n]}")) for n in nests]
        return MultipleSum([node_logit(_ROOT, 1.0), *logits])

    # The loader needs lot_scale <= time_scale
    floors = {f"nesting.{p}.time_scale": float(coefficients.lot_scale[r]) for r, p in enumerate(settings.purposes)}
    floors["nesting.all.time_scale"] = float(coefficients.lot_scale.max())

    # The hour terms are held in units of time_scale, so they move with it
    def finish(estimates: dict) -> dict:
        more = {}
        for r, purpose in enumerate(settings.purposes):
            old = coefficients.time_scale[r]
            new = estimates.get(f"nesting.{purpose}.time_scale", estimates.get("nesting.all.time_scale", old))
            if new != old:
                for term in DEPARTURE_TERMS:
                    more[f"departure.{purpose}.{term}"] = (getattr(coefficients, term)[r] * (new / old)).tolist()
        return more

    return EstimationData(
        name="mode_choice",
        file="departure_mode",
        model=survey.model,
        table=pd.DataFrame(columns),
        log_probability=log_probability[keep],
        dropped=dropped,
        values=values,
        loglike=loglike,
        finish=finish,
        floors=floors,
        _powers=powered,
        _survey=by_alternative(
            lambda column: survey._values(column, persons=sample.person_index, tours=np.flatnonzero(keep)),
            {modes.names[m]: m for m in offered},
        ),
    )
