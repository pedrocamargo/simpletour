"""Tour frequency: who makes which tours, the keyed binary logits and the order of the tour table."""

import numpy as np
import pytest

from simpletour import _keys as keys
from simpletour._engine import _rng
from simpletour._forms import Term
from simpletour._steps import frequency, logsums, tours


@pytest.fixture
def model(ctx):
    rng = np.random.default_rng(2)
    population, settings = ctx.population, ctx.settings
    n_zones, n_purposes, n_persons = len(ctx.landuse.zone_ids), len(settings.purposes), len(population.person_id)
    ctx.logsums = rng.uniform(-2, 2, (n_zones, n_purposes, 5, n_zones)).astype(np.float32)
    ctx.logsum_purposes = tuple(range(n_purposes))  # every purpose held
    work_zone = np.where(population.worker > 0, rng.integers(0, n_zones, n_persons), -1)
    ctx.work_zone = np.where((work_zone >= 0) & (rng.random(n_persons) < 0.1), -2, work_zone).astype(np.int32)
    ctx.school_zone = np.where(population.student > 0, rng.integers(0, n_zones, n_persons), -1).astype(np.int32)
    ctx.segment = population.car_sufficiency(population.cars_synthetic)
    accessibility = rng.uniform(-2, 2, (n_purposes, n_zones, 5))
    for index, usual in enumerate(settings.usual_location):
        if usual:
            logsums.keep_usual(ctx, usual)
        else:
            ctx.accessibility[index] = accessibility[index]  # kept, not to be computed again
    return ctx, accessibility


def test_tours_are_eligible_numbered_and_sorted(model):
    ctx, _ = model
    tours.run(ctx)
    made, settings, population = ctx.tours, ctx.settings, ctx.population
    person = made.person_index
    for name, zone in (("work", ctx.work_zone), ("education", ctx.school_zone)):  # to the usual zones
        of_purpose = made.purpose == settings.purposes.index(name)
        np.testing.assert_array_equal(made.destination[of_purpose], zone[person[of_purpose]])
    assert (made.destination >= 0).all()
    assert (made.instance <= settings._max_tours[made.purpose]).all()
    assert (made.instance > 1).any()
    # Sorted by person, purpose and instance, and each instance above 1 follows the one before it
    order = person.astype(np.int64) * 100 + made.purpose * 10 + made.instance
    assert (np.diff(order) > 0).all()
    assert made.instance[0] == 1
    assert (np.diff(order)[made.instance[1:] > 1] == 1).all()
    code = settings._purpose_codes[made.purpose]
    assert (made.tour_id == population.person_id[person] * 100 + code * 10 + made.instance).all()
    assert len(np.unique(made.tour_id)) == len(made)
    assert (made.household_index == population.household_index[person]).all()
    assert (made.origin == population.home_zone[made.household_index]).all()
    # what was kept from the logsums goes with them
    assert not (ctx.logsum_purposes or ctx.usual_logsum or ctx.accessibility)


def test_first_tour_of_each_purpose_is_a_keyed_binary_logit(model):
    ctx, accessibility = model
    social = ctx.coefficients.tour_frequency["social"]
    social["person_columns"] = {"age": Term().parse(0.01, "age")}
    social["zone_columns"] = {"density": Term().parse(0.002, "density")}
    logsums_ = ctx.logsums.copy()
    tours.run(ctx)
    made, population, settings = ctx.tours, ctx.population, ctx.settings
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
            eligible, access = zone >= 0, logsums_[home, index, segment, zone]
        utility = (
            section["constant"][0]
            + np.array([section["person_type"][name] for name in settings.person_types])[population.person_type]
            + section["accessibility"]["value"] * access
            + section["tours_so_far"]["value"] * tours_so_far
            + section["log_income"] * np.log(np.maximum(population.income, 1000) / 10_000)[household]
        )
        for name, term in section["person_columns"].items():
            utility += term["value"] * population.person_columns[name]
        for name, term in section["household_columns"].items():
            utility += term["value"] * population.hh_columns[name][household]
        for name, term in section["zone_columns"].items():
            utility += term["value"] * ctx.landuse.column(name)[home]
        code = np.full(n, settings._purpose_codes[index])
        chooser = _rng.chooser_keys(settings.seed, keys.TOUR_FREQUENCY, population.person_id, code, np.ones(n))
        gumbel = _rng.gumbels(chooser, _rng.alt_keys(np.arange(2)))
        first = np.zeros(n, bool)
        first[made.person_index[(made.purpose == index) & (made.instance == 1)]] = True
        assert (first == (eligible & (utility + gumbel[:, 1] > gumbel[:, 0]))).all(), purpose
        tours_so_far += np.bincount(made.person_index[made.purpose == index], minlength=n)


def test_forms_of_the_terms(model):
    ctx, _ = model
    population = ctx.population
    persons = np.arange(len(population.person_id))
    zeros = np.zeros(len(persons))
    so_far = persons % 3
    access = np.where(persons % 7 == 0, -np.inf, persons % 5 - 2.0).astype(np.float32)
    index = ctx.settings.purposes.index("social")
    section = ctx.coefficients.tour_frequency["social"]

    def value():
        return frequency.utility(ctx, index, persons, access, so_far, zeros)

    for name in ("accessibility", "tours_so_far"):
        section[name] = Term().parse(0.0, name)
    base = value()
    section["income"] = Term().parse({"form": "bands", "edges": [40_000], "values": [0.1, 0.7]}, "income")
    section["tours_so_far"] = Term().parse({"form": "categories", "values": {1: -0.5}}, "tours_so_far")
    spline = {"form": "spline", "knots": [30], "values": [0.02, -0.01]}
    section["person_columns"] = {"age": Term().parse(spline, "age")}
    section["accessibility"] = Term().parse({"form": "bands", "edges": [0], "values": [0.0, 0.3]}, "accessibility")

    age = population.person_columns["age"]
    expected = base + np.where(population.income[population.household_index] < 40_000, 0.1, 0.7)
    expected += np.where(so_far == 1, -0.5, 0.0) + 0.02 * np.minimum(age, 30) - 0.01 * np.maximum(age - 30, 0)
    expected += np.where(access >= 0, 0.3, 0.0)
    expected[access == -np.inf] = -np.inf  # no destination, whatever the form
    np.testing.assert_allclose(value(), expected, atol=1e-12)
