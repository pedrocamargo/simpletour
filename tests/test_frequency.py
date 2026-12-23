"""Tour frequency: who makes which tours, the keyed binary logits and the order of the tour table."""

import numpy as np
import pytest

from simpletour import _keys as keys
from simpletour import _terms as terms
from simpletour._engine import _rng
from simpletour._steps import destination, frequency


@pytest.fixture
def model(ctx, monkeypatch):
    rng = np.random.default_rng(2)
    population = ctx.population
    n_zones, n_purposes, n_persons = len(ctx.landuse.zone_ids), len(ctx.settings.purposes), len(population.person_id)
    ctx.logsums = rng.uniform(-2, 2, (n_zones, n_purposes, 5, n_zones)).astype(np.float32)
    work_zone = np.where(population.worker > 0, rng.integers(0, n_zones, n_persons), -1)
    ctx.work_zone = np.where((work_zone >= 0) & (rng.random(n_persons) < 0.1), -2, work_zone).astype(np.int32)
    ctx.school_zone = np.where(population.student > 0, rng.integers(0, n_zones, n_persons), -1).astype(np.int32)
    ctx.segment = population.car_sufficiency(population.cars_synthetic)
    accessibility = rng.uniform(-2, 2, (n_purposes, n_zones, 5))
    shopping = ctx.settings.purposes.index("shopping")
    ctx.shopping_accessibility = accessibility[shopping]  # from the car ownership step, not to be computed again

    def computed(_, purpose):
        assert purpose != shopping
        return accessibility[purpose]

    monkeypatch.setattr(destination, "accessibility", computed, raising=False)
    return ctx, accessibility


def test_tours_are_eligible_numbered_and_sorted(model):
    ctx, _ = model
    frequency.run(ctx)
    tours, settings, population = ctx.tours, ctx.settings, ctx.population
    person = tours.person_index
    assert (ctx.work_zone[person[tours.purpose == settings.purposes.index("work")]] >= 0).all()
    assert (ctx.school_zone[person[tours.purpose == settings.purposes.index("education")]] >= 0).all()
    assert (tours.instance <= settings.max_tours[tours.purpose]).all()
    assert (tours.instance > 1).any()
    # Sorted by person, purpose and instance, and each instance above 1 follows the one before it
    order = person.astype(np.int64) * 100 + tours.purpose * 10 + tours.instance
    assert (np.diff(order) > 0).all()
    assert tours.instance[0] == 1
    assert (np.diff(order)[tours.instance[1:] > 1] == 1).all()
    code = settings.purpose_codes[tours.purpose]
    assert (tours.tour_id == population.person_id[person] * 100 + code * 10 + tours.instance).all()
    assert len(np.unique(tours.tour_id)) == len(tours)
    assert (tours.household_index == population.household_index[person]).all()
    assert (tours.origin == population.home_zone[tours.household_index]).all()
    assert (tours.destination == -1).all()


def test_first_tour_of_each_purpose_is_a_keyed_binary_logit(model):
    ctx, accessibility = model
    social = ctx.coefficients.tour_frequency["social"]
    social["person_columns"] = {"age": 0.01}
    social["zone_columns"] = {"density": 0.002}
    frequency.run(ctx)
    tours, population, settings = ctx.tours, ctx.population, ctx.settings
    household = population.household_index
    home = population.home_zone[household]
    segment = ctx.person_segment(ctx.segment)
    n = len(population.person_id)
    tours_so_far = np.zeros(n)
    for index, purpose in enumerate(settings.purposes):
        section = ctx.coefficients.tour_frequency[purpose]
        zone = {"work": ctx.work_zone, "education": ctx.school_zone}.get(purpose)
        if zone is None:
            eligible, access = np.ones(n, bool), accessibility[index, home, segment]
        else:
            eligible, access = zone >= 0, ctx.logsums[home, index, segment, zone]
        utility = (
            section["constant"][0]
            + np.array([section["person_type"][name] for name in terms.PERSON_TYPES])[population.person_type]
            + section["accessibility"] * access
            + section["tours_so_far"] * tours_so_far
            + section["log_income"] * np.log(np.maximum(population.income, 1000) / 10_000)[household]
        )
        for name, coefficient in section["person_columns"].items():
            utility += coefficient * population.person_columns[name]
        for name, coefficient in section["household_columns"].items():
            utility += coefficient * population.hh_columns[name][household]
        for name, coefficient in section["zone_columns"].items():
            utility += coefficient * ctx.landuse.column(name)[home]
        code = np.full(n, settings.purpose_codes[index])
        chooser = _rng.chooser_keys(settings.seed, keys.TOUR_FREQUENCY, population.person_id, code, np.ones(n))
        gumbel = _rng.gumbels(chooser, _rng.alt_keys(np.arange(2)))
        made = np.zeros(n, bool)
        made[tours.person_index[(tours.purpose == index) & (tours.instance == 1)]] = True
        assert (made == (eligible & (utility + gumbel[:, 1] > gumbel[:, 0]))).all(), purpose
        tours_so_far += np.bincount(tours.person_index[tours.purpose == index], minlength=n)
