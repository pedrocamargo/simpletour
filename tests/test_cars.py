"""Car ownership against the multinomial logit computed household by household."""

import dataclasses

import numpy as np
import pytest

from simpletour import _keys as keys
from simpletour._engine import _rng
from simpletour._steps import cars, destination


@pytest.fixture
def model(ctx, monkeypatch):
    rng = np.random.default_rng(1)
    n_zones, n_purposes = len(ctx.landuse.zone_ids), len(ctx.settings.purposes)
    n_persons = len(ctx.population.person_id)
    ctx.logsums = rng.uniform(-2, 2, (n_zones, n_purposes, 5, n_zones)).astype(np.float32)
    ctx.settings = dataclasses.replace(ctx.settings, driving_age=18)  # so that some workers can't drive
    work_zone = np.where(ctx.population.worker > 0, rng.integers(0, n_zones, n_persons), -1)
    ctx.work_zone = np.where((work_zone >= 0) & (rng.random(n_persons) < 0.1), -2, work_zone).astype(np.int32)
    accessibility = rng.uniform(-2, 2, (n_purposes, n_zones, 5))
    monkeypatch.setattr(destination, "accessibility", lambda _, purpose: accessibility[purpose], raising=False)
    # Large accessibility effects, so that a wrong zone or segment changes choices
    coefficients = ctx.coefficients.car_ownership
    coefficients["terms"]["work_accessibility"] = [0.0, 0.3, 0.6, 0.7]
    coefficients["terms"]["shopping_accessibility"] = [0.0, 0.2, 0.4, 0.5]
    coefficients["household_columns"] = {"hh_size": [0.0, 0.05, 0.1, 0.15]}
    return ctx, accessibility


def utilities(ctx, accessibility):
    population, coefficients = ctx.population, ctx.coefficients.car_ownership
    term = coefficients["terms"]
    work, shopping = ctx.settings.purposes.index("work"), ctx.settings.purposes.index("shopping")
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
                float(ctx.logsums[home, work, segment + 2 * (segment > 0 and non_driver), zone])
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
                + term["shopping_accessibility"][k] * accessibility[shopping, home, segment]
                + coefficients["household_columns"]["hh_size"][k] * population.hh_size[h]
                + coefficients["zone_columns"]["density"][k] * density[home]
            )
    return utility


def test_choices_follow_the_logit(model):
    ctx, accessibility = model
    cars.run(ctx)
    utility = utilities(ctx, accessibility)
    probability = np.exp(utility) / np.exp(utility).sum(axis=1, keepdims=True)
    tolerance = 4 * np.sqrt((probability * (1 - probability)).sum(axis=0))
    assert (np.abs(np.bincount(ctx.cars, minlength=4) - probability.sum(axis=0)) < tolerance).all()
    # Household by household: keyed by household id, alternative ids are the numbers of cars
    chooser = _rng.chooser_keys(ctx.settings.seed, keys.CAR_OWNERSHIP, ctx.population.household_id)
    assert (ctx.cars == (utility + _rng.gumbels(chooser, _rng.alt_keys(np.arange(4)))).argmax(axis=1)).all()
    adults = ctx.population.adults
    np.testing.assert_array_equal(ctx.shopping_accessibility, accessibility[ctx.settings.purposes.index("shopping")])
    assert (ctx.segment == np.select([ctx.cars == 0, ctx.cars < adults], [0, 1], 2)).all()


def test_commute_out_of_reach_without_a_car(model):
    ctx, _ = model
    ctx.logsums[:, ctx.settings.purposes.index("work"), 0, :] = -np.inf
    cars.run(ctx)
    assert (ctx.cars >= 0).all()
    assert (ctx.cars == 0).any()
