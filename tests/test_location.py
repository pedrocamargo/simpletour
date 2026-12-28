import shutil
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import yaml
from region import SyntheticSupply, assert_shares, set_skims

from simpletour import DemandModel
from simpletour._data.settings import load_coefficients
from simpletour._forms import Term
from simpletour._steps import location, logsums
from simpletour._steps.common import update_shadow_prices
from simpletour._terms import N_SEGMENTS, ROAD_FIELDS


@pytest.fixture
def model(ctx):
    n_zones, purposes = len(ctx.landuse.zone_ids), ctx.settings.purposes
    ctx.logsums = np.random.default_rng(1).uniform(-2, 2, (n_zones, 2, 5, n_zones)).astype(np.float32)
    ctx.logsum_purposes = (purposes.index("work"), purposes.index("education"))  # held for the two
    return ctx


def synthetic(ctx):
    """The car sufficiency of every household from its synthetic cars, which the first location choices read"""
    return ctx.population.car_sufficiency(ctx.population.cars_synthetic)


def locate(ctx):
    """Both usual locations, on the synthetic cars"""
    location.work(ctx, synthetic(ctx))
    location.school(ctx, synthetic(ctx))


def expected_choosers(ctx, persons, kind, base, by_kind, purpose, cars):
    """Brute force expected choosers per (kind, zone), float64 [K, Z], with the car sufficiency `cars`"""
    population = ctx.population
    household = population.household_index[persons]
    origin, segment = population.home_zone[household], ctx.person_segment(cars)[persons]
    distance = ctx.skims._road[ctx.settings._reference_index, ROAD_FIELDS.index("distance")].astype(float)[origin]
    logsum = ctx.logsums[origin, ctx.logsum_purposes.index(ctx.settings.purposes.index(purpose)), segment]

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
    locate(model)
    population, settings = model.population, model.settings

    work = model.coefficients.work_location
    commuters = np.flatnonzero(model.work_zone >= 0)
    employment = np.stack([model.landuse.column(f"emp_{sector}") for sector in settings.sectors])
    with np.errstate(divide="ignore"):
        base = np.log(employment) + model.shadow_prices["work"]
    by_sector = [work["commute"]] * len(employment)
    expected = expected_choosers(
        model, commuters, population.industry[commuters], base, by_sector, "work", synthetic(model)
    )
    assert_balanced(expected, employment, work["shadow_pricing"]["tolerance"])

    school = model.coefficients.school_location
    students = np.flatnonzero(population.student)
    enrolment = np.stack([model.landuse.column(f"enrol_{level}") for level in settings.school_levels])
    with np.errstate(divide="ignore"):
        base = np.log(enrolment) + model.shadow_prices["school"]
    by_level = [school["levels"][level] for level in settings.school_levels]
    kind = population.student[students] - 1
    expected = expected_choosers(model, students, kind, base, by_level, "education", synthetic(model))
    assert_balanced(expected, enrolment, school["shadow_pricing"]["tolerance"])


def over_target(ctx, zone, kind, capacity):
    """Persons over each (kind, zone)'s target, the capacity scaled to the kind's choosers, rounded up"""
    chosen = np.zeros(capacity.shape)
    np.add.at(chosen, (kind[zone >= 0], zone[zone >= 0]), 1)
    target = capacity * (chosen.sum(axis=1) / capacity.sum(axis=1))[:, None]
    return np.maximum(chosen - np.ceil(target - 1e-6), 0)


@pytest.mark.parametrize("max_iterations", [0, 20])
def test_capped_zones_end_within_their_targets(model, max_iterations):
    population, settings = model.population, model.settings
    pricings = [
        model.coefficients.work_location["shadow_pricing"],
        model.coefficients.school_location["shadow_pricing"],
    ]
    for pricing in pricings:
        assert pricing["method"] == "prices"
        pricing["max_iterations"] = max_iterations
    sectors = np.stack([model.landuse.column(f"emp_{sector}") for sector in settings.sectors])
    levels = np.stack([model.landuse.column(f"enrol_{level}") for level in settings.school_levels])

    def run():
        model.shadow_prices.clear()
        locate(model)
        workers, students = population.worker > 0, population.student > 0
        over = (
            over_target(model, model.work_zone[workers], population.industry[workers], sectors),
            over_target(model, model.school_zone[students], population.student[students] - 1, levels),
        )
        return model.work_zone.copy(), model.school_zone.copy(), over

    work, school, over = run()
    assert all(excess.sum() > 0 for excess in over)
    for pricing in pricings:
        pricing["method"] = "cap"
    capped_work, capped_school, capped_over = run()
    assert not any(excess.any() for excess in capped_over)
    # Who works from home is the same, and only some of the others move
    for zone, capped in ((work, capped_work), (school, capped_school)):
        np.testing.assert_array_equal(capped < 0, zone < 0)
        assert 0 < np.count_nonzero(capped != zone) < np.count_nonzero(zone >= 0) / 2
    again_work, again_school, _ = run()
    np.testing.assert_array_equal(again_work, capped_work)
    np.testing.assert_array_equal(again_school, capped_school)


def test_zones_only_where_there_is_size(model):
    retail = model.landuse.column("emp_retail")
    model.landuse.columns["emp_retail"] = np.where(np.arange(retail.size) % 2, retail, 0.0)
    locate(model)
    population = model.population
    for i, sector in enumerate(model.settings.sectors):
        zones = model.work_zone[(population.industry == i) & (model.work_zone >= 0)]
        assert zones.size and (model.landuse.column(f"emp_{sector}")[zones] > 0).all()
    for i, level in enumerate(model.settings.school_levels):
        zones = model.school_zone[population.student == i + 1]
        assert zones.size and (model.landuse.column(f"enrol_{level}")[zones] > 0).all()
    assert ((model.work_zone == -1) == (population.worker == 0)).all()
    assert ((model.school_zone == -1) == (population.student == 0)).all()


def test_size_forms_of_the_usual_locations(model):
    commute = model.coefficients.work_location["commute"]
    commute |= {"size_form": "separate", "size_scale": 1.0}
    commute["sector_size"] = {sector: {"households": -0.2, f"emp_{sector}": 0.8} for sector in model.settings.sectors}
    level = model.coefficients.school_location["levels"]["primary"]
    level["size_scale"] = 0.5

    landuse, work, school = model.landuse, location.work_choice(model), location.school_choice(model)
    for k, sector in enumerate(model.settings.sectors):
        jobs = landuse.column(f"emp_{sector}")
        value = -0.2 * np.log1p(landuse.column("households")) + 0.8 * np.log1p(jobs)
        np.testing.assert_allclose(work.base[k], np.where(jobs > 0, value, -np.inf))
    row = model.settings.school_levels.index("primary")
    with np.errstate(divide="ignore"):
        value = 0.5 * np.log(landuse.size(level["size"]))
    np.testing.assert_allclose(school.base[row], np.where(landuse.column("enrol_primary") > 0, value, -np.inf))


def test_zones_without_capacity_are_unavailable(model, caplog):
    for level in model.coefficients.school_location["levels"].values():
        level["size"] = level["size"] | {"households": 0.05}
    sector_size = model.coefficients.work_location["commute"]["sector_size"]
    for sector in model.settings.sectors:
        sector_size[sector] = sector_size[sector] | {"households": 0.05}
    with caplog.at_level("INFO"):
        locate(model)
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
    locate(model)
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


def test_zone_columns_of_a_school_level_move_its_students(model):
    model.coefficients.school_location["shadow_pricing"]["max_iterations"] = 0  # solved prices take the column up
    location.school(model, synthetic(model))
    before = model.school_zone.copy()
    level = model.coefficients.school_location["levels"]["primary"]
    level["zone_columns"] = {"parking_cost": Term().parse(1.0, "test")}
    model.shadow_prices.clear()
    location.school(model, synthetic(model))

    primary = model.population.student == 1
    cost = model.landuse.column("parking_cost")
    assert cost[model.school_zone[primary]].mean() > cost[before[primary]].mean() + 1
    np.testing.assert_array_equal(model.school_zone[~primary], before[~primary])


def test_work_from_home_responds_to_its_constant(model):
    home = []
    for constant in (-30.0, -2.8, 0.0, 30.0):
        model.coefficients.work_location["work_from_home"]["constant"] = constant
        model.shadow_prices.clear()
        location.work(model, synthetic(model))
        home.append(model.work_zone == location.HOME)
    assert not home[0].any()
    assert 0 < home[1].sum() < home[2].sum()
    assert (home[1] <= home[2]).all()  # the same errors: a higher constant only sends more workers home
    np.testing.assert_array_equal(home[3], model.population.worker > 0)


def test_forms_of_work_from_home(model):
    work = model.coefficients.work_location["work_from_home"]
    work["constant"] = -90.0
    work["income_100k"] = {"form": "bands", "edges": [0.8], "values": [0.0, 60.0]}
    work["person_columns"] = {"age": {"form": "bands", "edges": [40.0], "values": [0.0, 60.0]}}
    location.work(model, synthetic(model))
    population = model.population
    both = (population.income[population.household_index] >= 80_000) & (population.age >= 40)
    np.testing.assert_array_equal(model.work_zone == location.HOME, both & (population.worker > 0))


def test_hybrid_tiers(region, tmp_path):
    folder = shutil.copytree(region.parent, tmp_path / "region")
    path = folder / "coefficients" / "work_location.yml"
    data = yaml.safe_load(path.read_text())
    data["work_from_home"] = {  # the terms not given are 0
        "constant": -2.0,
        "hybrid": {
            "days_1_2": {"commute_probability": 0.7, "constant": -1.0, "sector": {"office": 30.0}},
            "days_3_4": {"commute_probability": 0.3, "constant": -1.5},
        },
    }
    path.write_text(yaml.safe_dump(data))
    model = DemandModel(folder / region.name)
    set_skims(model, SyntheticSupply(folder))
    model.run()
    ctx, population = model._context, model._context.population
    tier, workers = ctx.wfh_tier, population.worker > 0
    office = workers & (population.industry == ctx.settings.sectors.index("office"))

    # The shares of the tiers follow from their constants, and every office worker takes the first hybrid tier
    share = np.exp([0.0, -2.0, -1.0, -1.5])
    assert_shares(np.bincount(tier[workers & ~office], minlength=4), share / share.sum())
    assert (tier[office] == 2).all() and (tier[~workers] == 0).all()

    # On the simulated day a hybrid worker commutes with the tier's probability, and makes work tours only then
    commutes = location.commutes_today(ctx)
    for code, probability in ((2, 0.7), (3, 0.3)):
        assert_shares(np.bincount(commutes[tier == code], minlength=2), np.array([1 - probability, probability]))
    np.testing.assert_array_equal(commutes[tier < 2], ctx.work_zone[tier < 2] >= 0)
    work = ctx.tours.person_index[ctx.tours.purpose == ctx.settings.purposes.index("work")]
    assert commutes[work].all() and (tier[work] > location.FULL_TIME).any()

    # The tiers are written and loaded back
    model.write_outputs(tmp_path / "base")
    loaded = DemandModel(folder / region.name)
    loaded.load_long_term_decisions(
        tmp_path / "base/household_choices.parquet", tmp_path / "base/person_choices.parquet"
    )
    pd.testing.assert_frame_equal(loaded.persons, model.persons)

    # Hybrid workers count against employment: the office jobs, which only they take, are shadow priced to it
    logsums.need(ctx, ctx.settings.purposes.index("work"))
    location.work(ctx, ctx.segment)  # again, on the car sufficiency the run chose, which expected_choosers uses
    commuters = np.flatnonzero(ctx.work_zone >= 0)
    employment = np.stack([ctx.landuse.column(f"emp_{sector}") for sector in ctx.settings.sectors])
    with np.errstate(divide="ignore"):
        base = np.log(employment) + ctx.shadow_prices["work"]
    work_location = ctx.coefficients.work_location
    by_sector = [work_location["commute"]] * len(employment)
    expected = expected_choosers(ctx, commuters, population.industry[commuters], base, by_sector, "work", ctx.segment)
    assert_balanced(expected, employment, work_location["shadow_pricing"]["tolerance"])

    # Their shares are calibrated, and the constants written
    targets = tmp_path / "targets.yml"
    targets.write_text(yaml.safe_dump({"work_from_home": {"home": 0.1, "days_3_4": 0.15}}))
    report = model.calibrate(targets, tolerance=0.02)
    assert (report["final"] / report["target"] - 1).abs().max() <= 0.02, report
    model.write_coefficients(tmp_path / "calibrated")
    written = load_coefficients(replace(ctx.settings, coefficients_folder=tmp_path / "calibrated"), ctx.landuse)
    assert written.work_location == work_location


def test_logsums_at_the_usual_zones_are_kept_before_they_go(model):
    model.settings = replace(model.settings, driving_age=18)  # so that some workers can't drive
    locate(model)
    held = model.logsums.copy()
    assert model.usual_logsum == {"work": None, "school": None}
    logsums.need(model, model.settings.purposes.index("shopping"))  # computes the group of shopping in their place
    population = model.population
    for usual, zone, position in (("work", model.work_zone, 0), ("school", model.school_zone, 1)):
        persons = np.flatnonzero(zone >= 0)
        home = population.home_zone[population.household_index[persons]]
        under_age = population.age[persons] < model.settings.driving_age
        assert under_age.any() and not under_age.all()
        for sufficiency in range(N_SEGMENTS):
            segment = sufficiency + 2 * (under_age & (sufficiency > 0))  # one fare class
            np.testing.assert_array_equal(
                model.usual_logsum[usual][:, sufficiency], held[home, position, segment, zone[persons]]
            )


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


def test_a_run_with_forms_and_segments(region, tmp_path):
    folder = shutil.copytree(region.parent, tmp_path / "region")

    def edit(file, *keys, **values):
        path = folder / "coefficients" / file
        data = node = yaml.safe_load(path.read_text())
        for key in keys:
            node = node.setdefault(key, {})
        node.update(values)
        path.write_text(yaml.safe_dump(data))

    spline = {"form": "spline", "knots": [5], "values": [-0.3, -0.1]}
    by_sex = {"by": "sex", "values": {1: {"distance": {"linear": -2.0}}}}  # a column of the persons
    edit("work_location.yml", "commute", distance=spline, time=-0.02, segments=by_sex)
    by_car = {"by": "car_sufficiency", "values": {0: {"distance": {"linear": -0.3}}}}
    edit("school_location.yml", "levels", "primary", segments=by_car)
    by_type = {"by": "person_type", "values": {"retired": {"distance": {"linear": -5.0}}}}
    edit("tour_destination.yml", "shopping", distance=0.0, segments=by_type)
    model = DemandModel(folder / region.name)
    set_skims(model, SyntheticSupply(folder))
    model.run()
    ctx, population, tours = model._context, model._context.population, model._context.tours

    road = ctx.skims._road[ctx.settings._reference_index, ROAD_FIELDS.index("distance")]
    workers = np.flatnonzero(ctx.work_zone >= 0)
    commute = road[population.home_zone[population.household_index[workers]], ctx.work_zone[workers]]
    sex = population.person_columns["sex"][workers]
    assert commute[sex == 1].mean() < 0.7 * commute[sex == 0].mean()

    # The retired shop closer to home than the others, who don't mind distance
    shop = tours.purpose == ctx.settings.purposes.index("shopping")
    km = road[tours.origin[shop], tours.destination[shop]]
    retired = population.person_type[tours.person_index[shop]] == ctx.settings.person_types.index("retired")
    assert retired.any() and km[retired].mean() < 0.5 * km[~retired].mean()

    # Welfare reads each person's own terms: the retired have far worse access to shops
    minutes = model.person_logsums().shopping_minutes.to_numpy()
    of_retired = population.person_type == ctx.settings.person_types.index("retired")
    assert minutes[of_retired].mean() < 0.5 * minutes[~of_retired].mean()
