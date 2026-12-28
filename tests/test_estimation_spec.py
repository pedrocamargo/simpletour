"""Specifications, estimation and the files that come back, on toy tables"""

import numpy as np
import pandas as pd
import pytest

from simpletour import estimation
from simpletour.estimation._linear import linear

pytest.importorskip("biogeme")


def binary(utility):
    """ln P of the chosen of two alternatives, the first with this utility and the second with 0"""
    p = 1 / (1 + np.exp(-utility[0]))
    return np.log(np.where(utility[1] == 0, p, 1 - p))


def toy_mode_choice(model):
    """A binary logit of two purposes on places of departure_mode.yml, under `all` and by purpose"""
    rng = np.random.default_rng(1)
    purposes = model.settings.purposes[:2]
    ctx = model._context
    departure = ctx.coefficients.departure_mode
    walk, car = ctx.settings._mode_table.names.index("walk"), ctx.settings._mode_table.nests.index("car")
    values: dict = {}
    for r, purpose in enumerate(purposes):
        values[f"utility.{purpose}.walk_time"] = float(departure.mode_terms[r, 7])
        values[f"constants.{purpose}.walk"] = departure.asc[r, :, walk].tolist()
        values[f"nesting.{purpose}.nest_scale.car"] = float(departure.nest_scale[r, car])
        values[f"nesting.{purpose}.time_scale"] = float(departure.time_scale[r])

    n = 400
    table = pd.DataFrame({"choice": rng.integers(0, 2, n), "weight": rng.uniform(1.0, 3.0, n)})
    table["purpose"] = rng.integers(0, 2, n)
    table["sufficiency"] = rng.integers(0, 3, n)
    table["time"] = rng.uniform(5.0, 40.0, n)

    def loglike(spec):
        from biogeme import models
        from biogeme.expressions import Elem, Variable

        utilities = []
        for purpose in purposes:
            constant = Elem(dict(enumerate(spec[f"constants.{purpose}.walk"])), Variable("sufficiency"))
            scale = spec[f"nesting.{purpose}.time_scale"] / spec[f"nesting.{purpose}.nest_scale.car"]
            utilities.append(scale * (constant + spec[f"utility.{purpose}.walk_time"] * Variable("time")))
        utility = Elem(dict(enumerate(utilities)), Variable("purpose"))
        return models.loglogit({0: utility, 1: 0}, None, Variable("choice"))

    v = np.empty(n)
    for r, purpose in enumerate(purposes):
        scale = values[f"nesting.{purpose}.time_scale"] / values[f"nesting.{purpose}.nest_scale.car"]
        constant = np.array(values[f"constants.{purpose}.walk"])[table.sufficiency]
        utility = scale * (constant + values[f"utility.{purpose}.walk_time"] * table.time)
        v[table.purpose == r] = utility[table.purpose == r]
    return estimation.EstimationData(
        name="toy",
        file="departure_mode",
        model=model,
        table=table,
        log_probability=binary((v, table.choice.to_numpy())),
        dropped={},
        values=values,
        loglike=loglike,
    )


def test_round_trip(demand_model, tmp_path):
    data = toy_mode_choice(demand_model)
    first, second = demand_model.settings.purposes[:2]
    assert estimation.check_likelihood(data) < 1e-4

    spec = estimation.Spec(data)
    spec.set(f"utility.{second}.walk_time", -0.2)  # overridden by `all` below
    spec.free("utility.all.walk_time")
    spec.set(f"utility.{second}.walk_time", spec["utility.all.walk_time"] - 0.01234567)
    shift = spec.beta("shift")
    spec.set("constants.all.walk", [shift + 1.0, shift, 0.25])
    spec.free(f"constants.{second}.walk")
    spec.free("nesting.all.nest_scale.car", lower=0.55, upper=1.0)
    spec.set("nesting.all.time_scale", spec["nesting.all.nest_scale.car"] * 0.75)
    result = estimation.estimate(data, spec)
    assert result.converged
    assert result.loglike > result.initial_loglike
    assert "utility.all.walk_time" in result.estimates.index
    result.write(tmp_path)

    demand_model.load_coefficients(tmp_path)
    loaded = demand_model._context.coefficients.departure_mode
    walk = demand_model.settings._mode_table.names.index("walk")

    def six(value):
        return [float(f"{v:.6g}") for v in np.atleast_1d(value)]

    values = result.values
    assert loaded.mode_terms[0, 7] == six(values["utility.all.walk_time"])[0]
    assert loaded.mode_terms[1, 7] == six(values[f"utility.{second}.walk_time"])[0]
    assert loaded.asc[0, :, walk].tolist() == six(values["constants.all.walk"])
    assert loaded.asc[1, :, walk].tolist() == six(values[f"constants.{second}.walk"])
    assert loaded.time_scale.tolist() == six(values["nesting.all.time_scale"]) * len(demand_model.settings.purposes)
    assert f"utility.{first}.walk_time" not in values

    result.values = {"nesting.all.time_scale": 0.99}  # above the nest scales
    with pytest.raises(ValueError, match="time_scale"):
        result.write(tmp_path)


def test_linear_round_trip(demand_model, tmp_path):
    rng = np.random.default_rng(2)
    n = 500
    places = ["terms.constant[1]", "terms.adults[1]"]
    coefficients = demand_model._context.coefficients.car_ownership
    columns = [np.zeros((n, 4)), np.zeros((n, 4))]
    columns[0][:, 1] = 1.0
    columns[1][:, 1] = rng.integers(1, 4, n)
    values = coefficients["terms"]["constant"], coefficients["terms"]["adults"]["value"]
    utility = sum(value[1] * x for value, x in zip(values, columns, strict=True))
    log_p = utility - np.log(np.exp(utility).sum(axis=1, keepdims=True))
    choice = rng.integers(0, 4, n)
    data = linear(
        demand_model,
        "car_ownership",
        "car_ownership",
        places,
        columns,
        choice,
        np.ones(n),
        log_p[np.arange(n), choice],
        {},
        {"household_id": np.arange(n)},
    )

    spec = estimation.Spec(data)
    spec.free(*places)
    result = estimation.estimate(data, spec)
    result.write(tmp_path)

    demand_model.load_coefficients(tmp_path)
    loaded = demand_model._context.coefficients.car_ownership["terms"]
    assert loaded["constant"][1] == float(f"{result.values[places[0]]:.6g}")
    assert loaded["adults"]["value"][1] == float(f"{result.values[places[1]]:.6g}")
    assert loaded["adults"]["value"][2] == coefficients["terms"]["adults"]["value"][2]
