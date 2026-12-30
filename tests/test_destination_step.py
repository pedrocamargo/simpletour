import numpy as np
import pytest

from simpletour import _keys as keys
from simpletour._engine import _rng
from simpletour._forms import Term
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


@pytest.mark.parametrize(("form", "scale"), [("log_sum", 0.5), ("separate", 1.0)])
def test_size_forms(model, form, scale):
    """A size scale, and each land-use column with a term and coefficient of its own"""
    entry = model.coefficients.tour_destination["shopping"]
    entry |= {"size_form": form, "size_scale": scale, "size": {"emp_retail": 0.7, "enrol_secondary": 0.3}}
    retail, school = (model.landuse.column(name).astype(float) for name in entry["size"])
    with np.errstate(divide="ignore"):
        if form == "separate":
            size = np.where((retail > 0) | (school > 0), 0.7 * np.log1p(retail) + 0.3 * np.log1p(school), -np.inf)
        else:
            size = scale * np.log(0.7 * retail + 0.3 * school)
    population, shopping = model.population, model.settings.purposes.index("shopping")
    n = len(population.person_id)
    chosen = destination.run(model, np.arange(n), np.full(n, shopping, np.int8), np.ones(n, np.int8))
    origin = population.home_zone[population.household_index]
    with np.errstate(divide="ignore"):
        v = utility(model, shopping, origin, model.person_segment(model.segment))
        v += np.where(np.isfinite(size), size - np.log(model.landuse.size(entry["size"])), -np.inf)
    code = np.full(n, model.settings._purpose_codes[shopping])
    chooser_keys = _rng.chooser_keys(model.settings.seed, keys.TOUR_DESTINATION, population.person_id, code, np.ones(n))
    errors = _rng.gumbels(chooser_keys, _rng.alt_keys(model.landuse.zone_ids))
    np.testing.assert_array_equal(chosen, (v + errors).argmax(axis=1))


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


def term(value):
    """A parsed distance or time term"""
    return Term(default="linear_log").parse(value, "test")


def road(ctx, field, origin):
    return ctx.skims._road[ctx.settings._reference_index, ROAD_FIELDS.index(field)].astype(float)[origin]


def assert_chosen(ctx, chosen, person, purpose, impedance):
    """The tours of `person` go where the utility with `impedance`, float64 [n, Z], in place of distance puts them"""
    settings, population = ctx.settings, ctx.population
    coefficients = ctx.coefficients.tour_destination[settings.purposes[purpose]]
    origin = population.home_zone[population.household_index[person]]
    segment = ctx.person_segment(ctx.segment, person)
    with np.errstate(divide="ignore"):
        v = np.tile(np.log(ctx.landuse.size(coefficients["size"])), (len(person), 1))
    v += coefficients["logsum"] * ctx.logsums[origin, ctx.logsum_purposes.index(purpose), segment].astype(float)
    v += impedance
    v[np.arange(len(person)), origin] += coefficients["intrazonal"]
    code = np.full(len(person), settings._purpose_codes[purpose])
    chooser_keys = _rng.chooser_keys(
        settings.seed, keys.TOUR_DESTINATION, population.person_id[person], code, np.ones(len(person))
    )
    np.testing.assert_array_equal(
        chosen, (v + _rng.gumbels(chooser_keys, _rng.alt_keys(ctx.landuse.zone_ids))).argmax(1)
    )


def spline(d):
    return -0.5 * np.minimum(d, 2) - 0.2 * np.clip(d - 2, 0, 3) - 0.05 * np.maximum(d - 5, 0)


@pytest.mark.parametrize(
    ("distance", "want"),
    [
        ({"form": "spline", "knots": [2, 5], "values": [-0.5, -0.2, -0.05]}, spline),
        ({"form": "bands", "edges": [3], "values": [1.0, -2.0]}, lambda d: np.where(d < 3, 1.0, -2.0)),
    ],
)
def test_distance_forms_and_time(model, distance, want):
    purposes = model.settings.purposes
    shopping, social = purposes.index("shopping"), purposes.index("social")
    entry = model.coefficients.tour_destination["shopping"]
    n = len(model.population.person_id)
    person, one = np.arange(n), np.ones(n, np.int8)
    before = destination.run(model, person, np.full(n, shopping, np.int8), one)
    entry |= {"distance": term(distance), "time": term(-0.04)}
    both = np.repeat(np.array([shopping, social], np.int8), n)  # with a purpose of the legacy terms in the same choice
    chosen = destination.run(model, np.tile(person, 2), both, np.ones(2 * n, np.int8))
    assert (chosen[:n] != before).any()

    origin = model.population.home_zone[model.population.household_index]
    d, t = road(model, "distance", origin), road(model, "time", origin)
    assert_chosen(model, chosen[:n], person, shopping, want(d) - 0.04 * t)
    other = model.coefficients.tour_destination["social"]["distance"]
    assert_chosen(model, chosen[n:], person, social, other["linear"] * d + other["log"] * np.log1p(d))


@pytest.mark.parametrize("by", ["income_band", "person_type", "car_sufficiency", "sex", "hh_size"])
def test_segments_give_their_choosers_their_terms(model, by):
    population, settings = model.population, model.settings
    shopping = settings.purposes.index("shopping")
    entry = model.coefficients.tour_destination["shopping"]
    n = len(population.person_id)
    person, purpose, one = np.arange(n), np.full(n, shopping, np.int8), np.ones(n, np.int8)
    if by == "income_band":
        population.income_band = (np.arange(len(population.household_id)) % 2).astype(np.int8)
        key, mine = 2, population.income_band[population.household_index] == 1
    elif by == "person_type":
        key, mine = "retired", population.person_type == settings.person_types.index("retired")
    elif by == "car_sufficiency":
        key, mine = 1, model.segment[population.household_index] == 1
    elif by == "sex":  # a column of the persons
        key, mine = 1, population.person_columns["sex"] == 1
    else:  # and one of the households
        key, mine = 2, population.hh_columns["hh_size"][population.household_index] == 2
    assert mine.any() and not mine.all()
    own = entry["distance"]
    entry["segments"] = {"by": by, "values": {key: {"distance": term({"linear": -1.0, "log": 0.0})}}}
    chosen = destination.run(model, person, purpose, one)

    d = road(model, "distance", population.home_zone[population.household_index])
    usual = own["linear"] * d + own["log"] * np.log1p(d)
    assert_chosen(model, chosen, person, shopping, np.where(mine[:, None], -1.0 * d, usual))

    # A household, as of car ownership, takes the segments of what it has one of
    of_household = destination.term_segment(model, entry, households=np.arange(len(population.household_id)))
    assert np.any(of_household) == (by in ("income_band", "hh_size"))

    # The accessibility of the run takes them too
    model.logsums = np.abs(model.logsums)
    values = destination.accessibility(model, shopping, by_term_segment=True)
    entry["segments"] = {"by": None, "values": {}}
    without = destination.accessibility(model, shopping)
    entry["distance"] = term({"linear": -1.0, "log": 0.0})
    segment = destination.accessibility(model, shopping)
    if by == "car_sufficiency":  # part of the logsum segment: of 1, with those of persons under the driving age
        assert values.shape[0] == 1
        np.testing.assert_array_equal(values[0][:, [1, 3]], segment[:, [1, 3]])
        np.testing.assert_array_equal(values[0][:, [0, 2, 4]], without[:, [0, 2, 4]])
    else:
        np.testing.assert_array_equal(values, np.stack([without, segment]))


def test_accessibility_by_car_sufficiency_and_another_segment(model):
    entry = model.coefficients.tour_destination["shopping"]
    shopping = model.settings.purposes.index("shopping")
    model.logsums = np.abs(model.logsums)
    parse = Term(by={"car_sufficiency": {0: 0}, "income_band": {1: 0}}).parse

    def plain(distance, time):
        entry["distance"], entry["time"] = parse(distance, "x"), parse(time, "x")
        return destination.accessibility(model, shopping)

    carless, others = -0.6, -0.15
    expected = [(plain(carless, time), plain(others, time)) for time in (0.0, -0.05)]
    entry["distance"] = parse({"value": others, "by": "car_sufficiency", "values": {0: carless}}, "x")
    entry["time"] = parse({"value": 0.0, "by": "income_band", "values": {1: -0.05}}, "x")
    values = destination.accessibility(model, shopping, by_term_segment=True)  # by income band, not by cars
    none = np.arange(values.shape[2]) % 5 == 0  # the logsum segments without a car
    np.testing.assert_allclose(values, [np.where(none, a, b) for a, b in expected], rtol=1e-12)


def test_log_of_a_zone_column_with_zeros_is_refused(model):
    entry = model.coefficients.tour_destination["shopping"]
    log = {"form": "log", "value": 0.4, "shift": 0}
    entry["zone_columns"] = {"enrol_secondary": Term().parse(log, "tour_destination.yml: shopping.zone_columns.enrol")}
    with pytest.raises(ValueError, match="tour_destination.yml: shopping.zone_columns.enrol: x \\+ shift"):
        destination.zone_utility(model, entry)
    root = {"form": "box_cox", "power": 0.5, "value": 0.4, "shift": 0}  # finite at 0
    entry["zone_columns"] = {"enrol_secondary": Term().parse(root, "test")}
    assert np.isfinite(destination.zone_column_utility(model, entry)).all()
