"""The cars of each household."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np

from simpletour._steps import cars, logsums
from simpletour.estimation._linear import linear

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

    zeros = {section: dict.fromkeys(entries, [0.0] * cars.N_CARS) for section, entries in coefficients.items()}
    places, columns = [], []
    for section, entries in coefficients.items():
        for name, value in entries.items():
            for c, element in enumerate(np.eye(cars.N_CARS).tolist()):  # one element 1, everything else 0
                probe = {**zeros, section: {**zeros[section], name: element}}
                ctx.coefficients = replace(ctx.coefficients, car_ownership=probe)
                column = cars.utility(ctx)
                if value[c] == 0:  # as the engine, which skips a zero coefficient: the logsum may be -inf
                    column[np.isinf(column)] = 0.0
                places.append(f"{section}.{name}[{c}]")
                columns.append(column)

    weight = survey.weights["households"]
    return linear(
        survey.model,
        "car_ownership",
        "car_ownership",
        places,
        columns,
        choice,
        weight / weight.mean(),
        log_probability,
        {},
        {"household_id": ctx.population.household_id},
    )
