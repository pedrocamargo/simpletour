import numpy as np
import pytest

from simpletour import _keys as keys
from simpletour._data.containers import Tours
from simpletour._engine import _rng
from simpletour._steps import destination, location
from simpletour._terms import ROAD_FIELDS


@pytest.fixture
def model(ctx):
    n_zones, n_purposes = len(ctx.landuse.zone_ids), len(ctx.settings.purposes)
    shape = (n_zones, n_purposes, 5, n_zones)
    ctx.logsums = np.random.default_rng(2).uniform(-2, 2, shape).astype(np.float32)
    ctx.segment = ctx.location_segment()
    return ctx


def all_tours(ctx) -> Tours:
    """One tour of every purpose for every person"""
    population, n_purposes = ctx.population, len(ctx.settings.purposes)
    n_persons = len(population.person_id)
    tours = Tours.empty(n_persons * n_purposes)
    tours.person_index[:] = np.repeat(np.arange(n_persons), n_purposes)
    tours.household_index[:] = population.household_index[tours.person_index]
    tours.purpose[:] = np.tile(np.arange(n_purposes), n_persons)
    tours.instance[:] = 1
    tours.origin[:] = population.home_zone[tours.household_index]
    codes = ctx.settings.purpose_codes[tours.purpose]
    tours.tour_id[:] = population.person_id[tours.person_index] * 100 + codes * 10 + 1
    return tours


def utility(ctx, purpose, origin, segment):
    """Brute force utility of every zone for tours of one purpose, float64 [n, Z]"""
    coefficients = ctx.coefficients.tour_destination[ctx.settings.purposes[purpose]]
    distance = ctx.skims.road[ctx.settings.reference_period, ROAD_FIELDS.index("distance")].astype(float)[origin]
    with np.errstate(divide="ignore"):
        v = np.tile(np.log(ctx.landuse.size(coefficients["size"])), (len(origin), 1))
    v += coefficients["logsum"] * ctx.logsums[origin, purpose, segment].astype(float)
    v += coefficients["distance"]["linear"] * distance + coefficients["distance"]["log"] * np.log1p(distance)
    v[np.arange(len(origin)), origin] += coefficients["intrazonal"]
    return v


def test_tour_destinations(model):
    model.coefficients.tour_destination["shopping"]["size"] = {"enrol_secondary": 1.0}  # most zones have none
    location.run(model)
    model.tours = all_tours(model)
    destination.run(model)
    tours, purposes = model.tours, model.settings.purposes

    for name, zone in (("work", model.work_zone), ("education", model.school_zone)):
        of_purpose = tours.purpose == purposes.index(name)
        np.testing.assert_array_equal(tours.destination[of_purpose], zone[tours.person_index[of_purpose]])
        assert of_purpose.sum() == (zone >= 0).sum()  # tours without a usual zone are dropped

    shopping = purposes.index("shopping")
    rows = tours.purpose == shopping
    assert rows.sum() == len(model.population.person_id)
    assert (model.landuse.column("enrol_secondary")[tours.destination[rows]] > 0).all()

    person = tours.person_index[rows]
    segment = model.person_segment(model.segment)[person]
    sufficiency = model.segment[tours.household_index[rows]]
    non_driver = (model.population.age[person] < model.settings.driving_age) & (sufficiency > 0)
    assert non_driver.any()
    np.testing.assert_array_equal(segment, np.where(non_driver, sufficiency + 2, sufficiency))
    chooser_keys = _rng.chooser_keys(
        model.settings.seed,
        keys.TOUR_DESTINATION,
        model.population.person_id[tours.person_index[rows]],
        np.full(rows.sum(), keys.PURPOSES["shopping"]),
        tours.instance[rows],
    )
    errors = _rng.gumbels(chooser_keys, _rng.alt_keys(model.landuse.zone_ids))
    best = (utility(model, shopping, tours.origin[rows], segment) + errors).argmax(axis=1)
    np.testing.assert_array_equal(tours.destination[rows], best)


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
