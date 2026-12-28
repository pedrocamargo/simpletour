"""The cars of each household."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np

from simpletour import _forms
from simpletour._steps import cars, logsums
from simpletour.estimation._linear import linear, probes, zeroed

if TYPE_CHECKING:
    from simpletour.estimation._spec import EstimationData
    from simpletour.estimation._survey import Survey


def car_ownership(survey: Survey) -> EstimationData:
    """One row per household over 0, 1, 2 and 3+ cars, with the places of `car_ownership.yml`"""
    ctx = survey._context(expected_usual=True)
    if ctx.settings._accessibility_purpose >= 0:
        logsums.accessibility(ctx, ctx.settings._accessibility_purpose)
    coefficients = ctx.coefficients.car_ownership
    choice = ctx.cars.astype(np.int64)  # 3 is 3 or more
    utility = cars.utility(ctx)
    utility -= utility.max(axis=1, keepdims=True)
    log_probability = utility[np.arange(len(choice)), choice] - np.log(np.exp(utility).sum(axis=1))

    zeros = {
        section: {name: [0.0] * cars.N_CARS if name == "constant" else zeroed(term) for name, term in entries.items()}
        for section, entries in coefficients.items()
    }
    places, columns = [], []
    unreachable = np.zeros(len(choice), bool)  # households without a destination for a logsum under a form
    elements = np.eye(cars.N_CARS).tolist()  # one element 1, everything else 0

    def probe(section: str, name: str, one: list | dict) -> np.ndarray:
        probed = {**zeros, section: {**zeros[section], name: one}}
        ctx.coefficients = replace(ctx.coefficients, car_ownership=probed)
        return cars.utility(ctx)

    for section, entries in coefficients.items():
        for name, term in entries.items():
            if name == "constant":
                for c, element in enumerate(elements):
                    places.append(f"{section}.{name}[{c}]")
                    columns.append(probe(section, name, element))
                continue
            for c, element in enumerate(elements):
                used = any(coefficient[c] for coefficient in _forms.coefficients(term))
                for place, one in probes(f"{section}.{name}", term, element):
                    column = probe(section, name, one)
                    if not used:  # as the engine, which skips a zero term: the logsum may be -inf
                        column[np.isinf(column)] = 0.0
                    elif term["form"] != "linear":
                        unreachable |= np.isinf(column).any(axis=1)
                    places.append(f"{place}[{c}]")
                    columns.append(column)

    keep = ~unreachable
    weight = survey.weights["households"][keep]
    dropped = {"households without a reachable destination": int(unreachable.sum())} if unreachable.any() else {}
    return linear(
        survey.model,
        "car_ownership",
        "car_ownership",
        places,
        [column[keep] for column in columns],
        choice[keep],
        weight / weight.mean(),
        log_probability[keep],
        dropped,
        {"household_id": ctx.population.household_id[keep]},
    )
