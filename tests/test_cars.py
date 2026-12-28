"""Car ownership against the multinomial logit computed household by household."""

import dataclasses

import numpy as np
import pytest

from simpletour import _keys as keys
from simpletour._engine import _rng
from simpletour._forms import Term
from simpletour._steps import cars, logsums


@pytest.fixture
def model(ctx):
    rng = np.random.default_rng(1)
    n_zones, n_persons = len(ctx.landuse.zone_ids), len(ctx.population.person_id)
    ctx.logsums = rng.uniform(-2, 2, (n_zones, 1, 5, n_zones)).astype(np.float32)
    ctx.logsum_purposes = (ctx.settings.purposes.index("work"),)  # held for work alone
    ctx.settings = dataclasses.replace(ctx.settings, driving_age=18)  # so that some workers can't drive
    work_zone = np.where(ctx.population.worker > 0, rng.integers(0, n_zones, n_persons), -1)
    ctx.work_zone = np.where((work_zone >= 0) & (rng.random(n_persons) < 0.1), -2, work_zone).astype(np.int32)
    accessibility = rng.uniform(-2, 2, (n_zones, 5))
    ctx.accessibility[ctx.settings._accessibility_purpose] = accessibility
    # Large accessibility effects, so that a wrong zone or segment changes choices
    coefficients = ctx.coefficients.car_ownership
    coefficients["terms"]["work_accessibility"] = Term(4).parse([0.0, 0.3, 0.6, 0.7], "work")
    coefficients["terms"]["shopping_accessibility"] = Term(4).parse([0.0, 0.2, 0.4, 0.5], "shopping")
    coefficients["household_columns"] = {"hh_size": Term(4).parse([0.0, 0.05, 0.1, 0.15], "hh_size")}
    return ctx, accessibility


def utilities(ctx, accessibility):
    population, coefficients = ctx.population, ctx.coefficients.car_ownership
    term = {name: value if name == "constant" else value["value"] for name, value in coefficients["terms"].items()}
    density = ctx.landuse.column("density")
    utility = np.empty((len(population.household_id), 4))
    for h, home in enumerate(population.home_zone):
        members = population.household_index == h
        work_zones = ctx.work_zone[members]
        non_drivers = population.age[members] < ctx.settings.driving_age
        adults = population.adults[h]
        for k in range(4):
            segment = 0 if k == 0 else 1 if k < adults else 2
            commutes = sum(
                float(ctx.logsums[home, 0, segment + 2 * (segment > 0 and non_driver), zone])
                for zone, non_driver in zip(work_zones, non_drivers, strict=True)
                if zone >= 0
            )
            utility[h, k] = (
                term["constant"][k]
                + term["adults"][k] * adults
                + term["workers"][k] * population.workers[h]
                + term["children"][k] * population.children[h]
                + term["log_income"][k] * np.log(max(population.income[h], 1000) / 10_000)
                + term["work_accessibility"][k] * commutes
                + term["shopping_accessibility"][k] * accessibility[home, segment]
                + coefficients["household_columns"]["hh_size"]["value"][k] * population.hh_size[h]
                + coefficients["zone_columns"]["density"]["value"][k] * density[home]
            )
    return utility


def test_choices_follow_the_logit(model):
    ctx, accessibility = model
    logsums.keep_usual(ctx, "work")
    cars.run(ctx)  # with the logsums at the work zones that were kept
    kept = ctx.cars
    del ctx.usual_logsum["work"]
    cars.run(ctx)  # and with those where they are held
    np.testing.assert_array_equal(ctx.cars, kept)
    utility = utilities(ctx, accessibility)
    probability = np.exp(utility) / np.exp(utility).sum(axis=1, keepdims=True)
    tolerance = 4 * np.sqrt((probability * (1 - probability)).sum(axis=0))
    assert (np.abs(np.bincount(ctx.cars, minlength=4) - probability.sum(axis=0)) < tolerance).all()
    # Household by household: keyed by household id, alternative ids are the numbers of cars
    chooser = _rng.chooser_keys(ctx.settings.seed, keys.CAR_OWNERSHIP, ctx.population.household_id)
    assert (ctx.cars == (utility + _rng.gumbels(chooser, _rng.alt_keys(np.arange(4)))).argmax(axis=1)).all()
    adults = ctx.population.adults
    assert (ctx.segment == np.select([ctx.cars == 0, ctx.cars < adults], [0, 1], 2)).all()


def test_commute_out_of_reach_without_a_car(model):
    ctx, _ = model
    ctx.logsums[:, 0, 0, :] = -np.inf
    cars.run(ctx)
    assert (ctx.cars >= 0).all()
    assert (ctx.cars == 0).any()


def test_forms_of_the_terms(model):
    ctx, _ = model
    logsums.keep_usual(ctx, "work")
    population, term = ctx.population, ctx.coefficients.car_ownership["terms"]
    for name in ("children", "shopping_accessibility"):
        term[name] = Term(4).parse(None, name)
    base = cars.utility(ctx)
    values = {1: [0.0, 0.1, 0.2, 0.3], 2: [0.0, 0.2, 0.4, 0.6]}
    term["children"] = Term(4).parse({"form": "categories", "values": values}, "children")
    bands = {"form": "bands", "edges": [50_000], "values": [[0.0] * 4, [0.0, 0.5, 1.0, 1.5]]}
    term["income"] = Term(4).parse(bands, "income")
    # A term of the logsum for 2 cars alone, under a form
    spline = {"form": "spline", "knots": [0], "values": [[0.0, 0.0, 0.2, 0.0], [0.0, 0.0, 0.4, 0.0]]}
    term["shopping_accessibility"] = Term(4).parse(spline, "shopping")
    difference = cars.utility(ctx) - base

    expected = np.zeros_like(difference)
    for children, coefficients in values.items():
        expected[population.children == children] += coefficients
    expected[population.income >= 50_000] += [0.0, 0.5, 1.0, 1.5]
    segment = population.car_sufficiency(np.full(len(population.adults), 2, np.int8))
    access = ctx.accessibility[ctx.settings._accessibility_purpose][population.home_zone, segment]
    expected[:, 2] += 0.2 * np.minimum(access, 0) + 0.4 * np.maximum(access, 0)
    np.testing.assert_allclose(difference, expected, atol=1e-12)


def test_work_accessibility_of_each_commuter(model):
    ctx, _ = model
    logsums.keep_usual(ctx, "work")
    term = ctx.coefficients.car_ownership["terms"]
    term["work_accessibility"] = Term(4).parse(None, "work")
    base = cars.utility(ctx)
    bands = {"form": "bands", "edges": [0], "values": [[0.0] * 4, [0.0, 0.4, 0.6, 0.6]]}
    term["work_accessibility"] = Term(4).parse(bands, "work")
    difference = cars.utility(ctx) - base

    commuters = np.bincount(ctx.population.household_index[ctx.work_zone >= 0], minlength=len(base))
    assert (difference[commuters == 0] == 0).all()
    steps = difference[:, 1] / 0.4  # the commuters with a logsum of 0 or more
    np.testing.assert_allclose(steps, np.round(steps), atol=1e-12)
    assert (steps <= commuters + 1e-12).all() and steps.max() > 1

    # A negative linear coefficient closes the alternatives without a reachable destination too
    np.testing.assert_array_equal(
        cars.logsum_utility(Term().parse(-0.5, "work"), np.array([-np.inf, 2.0])), [-np.inf, -1.0]
    )
