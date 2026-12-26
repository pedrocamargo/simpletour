import numpy as np
import pytest

from simpletour import _keys as keys
from simpletour._engine import _rng
from simpletour._steps import destination
from simpletour._terms import ROAD_FIELDS


@pytest.fixture
def model(ctx):
    n_zones, purposes = len(ctx.landuse.zone_ids), ctx.settings.purposes
    ctx.logsums = np.random.default_rng(2).uniform(-2, 2, (n_zones, 2, 5, n_zones)).astype(np.float32)
    ctx.logsum_purposes = (purposes.index("social"), purposes.index("shopping"))  # held, in another order
    ctx.segment = ctx.population.car_sufficiency(ctx.population.cars_synthetic)
    return ctx


def utility(ctx, purpose, origin, segment):
    """Brute force utility of every zone for tours of one purpose, float64 [n, Z]"""
    coefficients = ctx.coefficients.tour_destination[ctx.settings.purposes[purpose]]
    distance = ctx.skims._road[ctx.settings._reference_index, ROAD_FIELDS.index("distance")].astype(float)[origin]
    with np.errstate(divide="ignore"):
        v = np.tile(np.log(ctx.landuse.size(coefficients["size"])), (len(origin), 1))
    v += coefficients["logsum"] * ctx.logsums[origin, ctx.logsum_purposes.index(purpose), segment].astype(float)
    v += coefficients["distance"]["linear"] * distance + coefficients["distance"]["log"] * np.log1p(distance)
    v[np.arange(len(origin)), origin] += coefficients["intrazonal"]
    return v


def test_tour_destinations(model):
    model.coefficients.tour_destination["shopping"]["size"] = {"enrol_secondary": 1.0}  # most zones have none
    population, settings = model.population, model.settings
    shopping, social = settings.purposes.index("shopping"), settings.purposes.index("social")
    n = len(population.person_id)
    person = np.tile(np.arange(n), 2)  # a shopping and a social tour of every person
    purpose = np.repeat(np.array([shopping, social], np.int8), n)
    chosen = destination.run(model, person, purpose, np.ones(2 * n, np.int8))
    assert (model.landuse.column("enrol_secondary")[chosen[:n]] > 0).all()

    segment = model.person_segment(model.segment)
    sufficiency = model.segment[population.household_index]
    non_driver = (population.age < settings.driving_age) & (sufficiency > 0)
    assert non_driver.any()
    np.testing.assert_array_equal(segment, np.where(non_driver, sufficiency + 2, sufficiency))
    origin = population.home_zone[population.household_index]
    for index, rows in ((shopping, slice(None, n)), (social, slice(n, None))):
        code = np.full(n, settings._purpose_codes[index])
        chooser_keys = _rng.chooser_keys(settings.seed, keys.TOUR_DESTINATION, population.person_id, code, np.ones(n))
        errors = _rng.gumbels(chooser_keys, _rng.alt_keys(model.landuse.zone_ids))
        np.testing.assert_array_equal(chosen[rows], (utility(model, index, origin, segment) + errors).argmax(axis=1))
    none = np.empty(0, np.int8)
    assert destination.run(model, none, none, none).size == 0  # the purposes waiting made no tours


def test_accessibility(model):
    model.logsums = np.abs(model.logsums)
    shopping = model.settings.purposes.index("shopping")
    n_zones = len(model.landuse.zone_ids)
    low = destination.accessibility(model, shopping)
    assert low.shape == (n_zones, 5)
    origin, segment = np.repeat(np.arange(n_zones), 5), np.tile(np.arange(5), n_zones)
    want = np.log(np.exp(utility(model, shopping, origin, segment)).sum(axis=1))
    np.testing.assert_allclose(low.ravel(), want, rtol=1e-6)

    model.coefficients.tour_destination["shopping"]["logsum"] += 0.2
    assert (destination.accessibility(model, shopping) > low).all()
