import numpy as np
import pytest

from simpletour._steps import location
from simpletour._steps.common import update_shadow_prices
from simpletour._terms import ROAD_FIELDS


@pytest.fixture
def model(ctx):
    n_zones, n_purposes = len(ctx.landuse.zone_ids), len(ctx.settings.purposes)
    shape = (n_zones, n_purposes, 5, n_zones)
    ctx.logsums = np.random.default_rng(1).uniform(-2, 2, shape).astype(np.float32)
    return ctx


def expected_choosers(ctx, persons, kind, base, by_kind, purpose):
    """Brute force expected choosers per (kind, zone), float64 [K, Z]"""
    population = ctx.population
    household = population.household_index[persons]
    origin, segment = population.home_zone[household], ctx.person_segment(ctx.location_segment())[persons]
    distance = ctx.skims.road[ctx.settings.reference_period, ROAD_FIELDS.index("distance")].astype(float)[origin]
    logsum = ctx.logsums[origin, ctx.settings.purposes.index(purpose), segment]

    def of_kind(term):
        return np.array([term(c) for c in by_kind])[kind][:, None]

    v = base[kind] + of_kind(lambda c: c["logsum"]) * logsum
    v += of_kind(lambda c: c["distance"]["linear"]) * distance + of_kind(lambda c: c["distance"]["log"]) * np.log1p(
        distance
    )
    v[np.arange(len(persons)), origin] += of_kind(lambda c: c["intrazonal"])[:, 0]
    p = np.exp(v)
    p /= p.sum(axis=1, keepdims=True)
    expected = np.zeros(base.shape)
    np.add.at(expected, kind, p)
    return expected


def assert_balanced(expected, capacity, tolerance):
    target = capacity * (expected.sum(axis=1) / capacity.sum(axis=1))[:, None]
    wanted = target > 0
    np.testing.assert_allclose(expected[wanted], target[wanted], rtol=tolerance)


def test_shadow_pricing_reaches_the_tolerance(model):
    location.run(model)
    population, settings = model.population, model.settings

    work = model.coefficients.work_location
    commuters = np.flatnonzero(model.work_zone >= 0)
    employment = np.stack([model.landuse.column(f"emp_{sector}") for sector in settings.sectors])
    with np.errstate(divide="ignore"):
        base = np.log(employment) + model.shadow_prices["work"]
    expected = expected_choosers(
        model, commuters, population.industry[commuters], base, [work["commute"]] * len(employment), "work"
    )
    assert_balanced(expected, employment, work["shadow_pricing"]["tolerance"])

    school = model.coefficients.school_location
    students = np.flatnonzero(population.student)
    enrolment = np.stack([model.landuse.column(f"enrol_{level}") for level in settings.school_levels])
    with np.errstate(divide="ignore"):
        base = np.log(enrolment) + model.shadow_prices["school"]
    by_level = [school["levels"][level] for level in settings.school_levels]
    expected = expected_choosers(model, students, population.student[students] - 1, base, by_level, "education")
    assert_balanced(expected, enrolment, school["shadow_pricing"]["tolerance"])


def test_zones_only_where_there_is_size(model):
    retail = model.landuse.column("emp_retail")
    model.landuse.columns["emp_retail"] = np.where(np.arange(retail.size) % 2, retail, 0.0)
    location.run(model)
    population = model.population
    for i, sector in enumerate(model.settings.sectors):
        zones = model.work_zone[(population.industry == i) & (model.work_zone >= 0)]
        assert zones.size and (model.landuse.column(f"emp_{sector}")[zones] > 0).all()
    for i, level in enumerate(model.settings.school_levels):
        zones = model.school_zone[population.student == i + 1]
        assert zones.size and (model.landuse.column(f"enrol_{level}")[zones] > 0).all()
    assert ((model.work_zone == -1) == (population.worker == 0)).all()
    assert ((model.school_zone == -1) == (population.student == 0)).all()


def test_zones_without_capacity_are_unavailable(model, caplog):
    for level in model.coefficients.school_location["levels"].values():
        level["size"] = level["size"] | {"households": 0.05}
    sector_size = model.coefficients.work_location["commute"]["sector_size"]
    for sector in model.settings.sectors:
        sector_size[sector] = sector_size[sector] | {"households": 0.05}
    with caplog.at_level("INFO"):
        location.run(model)
    population = model.population
    for i, sector in enumerate(model.settings.sectors):
        zones = model.work_zone[(population.industry == i) & (model.work_zone >= 0)]
        assert (model.landuse.column(f"emp_{sector}")[zones] > 0).all()
    for i, level in enumerate(model.settings.school_levels):
        zones = model.school_zone[population.student == i + 1]
        assert (model.landuse.column(f"enrol_{level}")[zones] > 0).all()
    errors = [record.args[2] for record in caplog.records if "shadow pricing" in record.msg]
    tolerance = model.coefficients.school_location["shadow_pricing"]["tolerance"]
    assert len(errors) == 2 and max(errors) <= tolerance


def test_persons_who_reach_no_zone_are_reported(model, caplog):
    model.landuse.columns["emp_retail"] = np.zeros_like(model.landuse.column("emp_retail"))
    model.landuse.columns["enrol_tertiary"] = np.zeros_like(model.landuse.column("enrol_tertiary"))
    location.run(model)
    population, settings = model.population, model.settings
    retail = (population.worker > 0) & (population.industry == settings.sectors.index("retail"))
    tertiary = population.student == settings.school_levels.index("tertiary") + 1
    assert (model.work_zone[retail] == location.HOME).all() and (model.school_zone[tertiary] == -1).all()
    warnings = [record.getMessage() for record in caplog.records if record.levelname == "WARNING"]
    assert warnings == [
        f"work location: {retail.sum()} of {(population.worker > 0).sum()} workers have no reachable job in their "
        "sector and work from home full time",
        f"school location: {tertiary.sum()} of {(population.student > 0).sum()} students have no reachable school of "
        "their level and make no education tours",
    ]


def test_work_from_home_responds_to_its_constant(model):
    home = []
    for constant in (-30.0, -2.8, 0.0, 30.0):
        model.coefficients.work_location["work_from_home"]["constant"] = constant
        model.shadow_prices.clear()
        location.run(model)
        home.append(model.work_zone == location.HOME)
    assert not home[0].any()
    assert 0 < home[1].sum() < home[2].sum()
    assert (home[1] <= home[2]).all()  # the same errors: a higher constant only sends more workers home
    np.testing.assert_array_equal(home[3], model.population.worker > 0)


def test_shadow_prices_of_competing_zones_are_accelerated():
    # choosers of two places who strongly prefer their own zone, so that each zone's price barely moves its demand
    utility = np.array([[4.0, 0.0, 0.0], [0.0, 4.0, 1.0]])
    choosers, target = np.array([70.0, 30.0]), np.array([[40.0, 40.0, 20.0]])

    def iterations(history):
        shadow, error, count = np.zeros((1, 3)), np.inf, 0
        while error > 1e-6:
            share = np.exp(utility + shadow)
            expected = choosers @ (share / share.sum(axis=1, keepdims=True))
            error, count = update_shadow_prices(shadow, target, expected[None], 1.0, history), count + 1
        return count

    assert iterations([]) < iterations(None) / 2
