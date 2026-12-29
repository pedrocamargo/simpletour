import copy
import dataclasses
import shutil

import numpy as np
import pandas as pd
import pytest
import yaml
from region import ROAD_FIELDS, SyntheticSupply, matrix, price_parking, set_skims, write_survey

from simpletour import DemandModel, estimation

pytest.importorskip("biogeme")

# The generating values of the freed places; the constants of car passenger and walk are shifted from their own
TRUTH = {
    "utility.all.car_time": -0.030,
    "utility.all.walk_time": -0.065,
    "utility.all.bike_time": -0.050,
    "utility.all.transit_wait": -0.050,
    "nesting.all.nest_scale.car": 0.8,
    "nesting.all.time_scale": 0.5,
}
# The slopes of walk_transit utility by age, a spline on a person column
AGE = {"form": "spline", "knots": [18, 30, 65], "values": [0.06, -0.08, 0.0, 0.05]}
TRUTH |= {f"person_columns.walk_transit.age.values.{i}": value for i, value in enumerate(AGE["values"])}
# A linear term and a form on land-use columns of the destination
TRUTH["zone_columns.walk.parking_cost"] = 0.08
SHIFTED = {"car_passenger": 0.5, "walk": -0.5}  # in the files that the estimation starts from


def edit_coefficients(folder, change) -> None:
    path = folder / "coefficients" / "departure_mode.yml"
    entries = yaml.safe_load(path.read_text())
    change(entries)
    path.write_text(yaml.safe_dump(entries, sort_keys=False))


# Files that start away from the truth. The hour terms move with time_scale, which leaves the hours as they were
def perturb(entries) -> None:
    entries["utility"]["all"] |= {"car_time": -0.02, "walk_time": -0.045, "bike_time": -0.07, "transit_wait": -0.03}
    entries["nesting"]["all"]["nest_scale"]["car"] = 0.95
    entries["nesting"]["all"]["time_scale"] = 0.6
    entries["person_columns"]["walk_transit"]["age"]["values"] = [0.02, -0.03, 0.02, 0.0]
    entries["zone_columns"]["walk"]["parking_cost"] = 0.0
    for by_mode in entries["constants"].values():
        for mode, shift in SHIFTED.items():
            if mode in by_mode:
                by_mode[mode] = [value + shift for value in by_mode[mode]]
    for by_term in entries["departure"].values():
        for term, values in by_term.items():
            by_term[term] = [value * 0.6 / 0.5 for value in values]


@pytest.fixture(scope="module")
def survey(region, tmp_path_factory):
    """A survey of a run of the region with transit fare classes, VoT bands, a person term and parking by the hour, free
    for some workers, whose files have since moved away from the generating values"""
    folder = shutil.copytree(region.parent, tmp_path_factory.mktemp("mode") / "region")
    price_parking(folder)
    settings = yaml.safe_load((folder / region.name).read_text())
    settings["population"]["income_bands"] = [30_000, 60_000]
    settings["skims"]["fare"]["person_type"] = {"part_time_worker": {"base": 1.0}, "school_child": {"base": 0.5}}
    (folder / region.name).write_text(yaml.safe_dump(settings, sort_keys=False))

    def bands_and_person_term(entries):
        entries["utility"]["all"]["cost"] = [-0.35, -0.25, -0.15]
        entries["utility"]["work"]["cost"] = [-0.25, -0.18, -0.1]
        entries["person_columns"] = {"walk": {"age": -0.01}, "walk_transit": {"age": AGE}}
        entries["zone_columns"] = {"walk": {"parking_cost": 0.08}}
        bands = {"form": "bands", "edges": [3], "values": [0.0, -0.3]}
        entries["zone_columns"]["car_passenger"] = {"parking_cost": bands}

    edit_coefficients(folder, bands_and_person_term)
    model = DemandModel(folder / region.name)
    set_skims(model, SyntheticSupply(folder))
    model.run()
    survey = estimation.Survey(model, *write_survey(model, folder))
    edit_coefficients(folder, perturb)
    model.load_coefficients(folder / "coefficients")
    return survey


@pytest.fixture(scope="module")
def formed_survey(region, tmp_path_factory):
    """A survey of a run with a log cost, income and distance forms and parking by the hour, whose file has since lost
    most of the log cost"""
    folder = shutil.copytree(region.parent, tmp_path_factory.mktemp("forms") / "region")
    price_parking(folder)
    land = pd.read_parquet(folder / "landuse.parquet")  # and by the tour at every other zone without an hourly rate
    land.loc[(land.parking_rate == 0) & (land.index % 2 == 0), "parking_cost"] = 3.0
    land.to_parquet(folder / "landuse.parquet", index=False)

    def forms(entries):
        entries["utility"]["all"] |= {
            "log_cost": -0.8,
            "cost_income_elasticity": 0.5,
            "income_reference": 40_000,
            "cost_distance_elasticity": 0.3,
            "cost_distance_reference": 5,
        }

    edit_coefficients(folder, forms)
    model = DemandModel(folder / region.name)
    set_skims(model, SyntheticSupply(folder))
    model.run()
    survey = estimation.Survey(model, *write_survey(model, folder))
    edit_coefficients(folder, lambda entries: entries["utility"]["all"].update(log_cost=-0.2))
    model.load_coefficients(folder / "coefficients")
    return survey


def test_estimation_recovers_the_log_cost(formed_survey):
    data = estimation.mode_choice(formed_survey)
    assert estimation.check_likelihood(data) < 1e-4
    spec = estimation.Spec(data)
    spec.free("utility.all.log_cost")
    result = estimation.estimate(data, spec)
    estimate = result.estimates.loc["utility.all.log_cost"]
    assert result.converged and estimate.robust_std_err < 0.2
    assert abs(estimate.value + 0.8) < 3 * estimate.robust_std_err


def test_estimation_recovers_the_elasticities_of_cost(formed_survey, tmp_path):
    model = formed_survey.model
    files = model.settings.coefficients_folder
    folder = shutil.copytree(files, tmp_path / "coefficients")
    path = folder / "departure_mode.yml"
    entries = yaml.safe_load(path.read_text())
    zero = {"cost_distance_elasticity": 0.0, "cost_distance_minimum": 1, "cost_income_elasticity": 0.0}
    entries["utility"]["all"] |= zero
    path.write_text(yaml.safe_dump(entries, sort_keys=False))
    model.load_coefficients(folder)
    try:
        data = estimation.mode_choice(formed_survey)
        spec = estimation.Spec(data)
        places = [f"utility.all.{key}" for key in ("cost_distance_elasticity", "cost_income_elasticity", "log_cost")]
        spec.free(*places)
        result = estimation.estimate(data, spec)
        estimates = result.estimates.loc[places]
        error = (estimates.value - [0.3, 0.5, -0.8]) / estimates.robust_std_err
        assert result.converged and np.abs(error).max() < 3 and estimates.robust_std_err.max() < 0.2, estimates
        assert result.initial_loglike == pytest.approx(data.table.weight @ data.log_probability, rel=1e-5)
        result.write(tmp_path / "estimated")  # which compares what loads with the estimates
    finally:
        model.load_coefficients(files)


def test_the_elasticities_of_cost_damp_each_leg_by_its_own_road(formed_survey, tmp_path):
    # Road km that differ by period and by direction: without station access or an hourly charge, the likelihood at
    # other elasticities than the file's is the engine's at them
    model = formed_survey.model
    files = model.settings.coefficients_folder
    supply = SyntheticSupply(files.parent)
    ids, road = model.centroid_ids, supply.free_flow_road()
    longer = np.where(np.arange(len(ids))[:, None] < np.arange(len(ids)), 1.3, 1.0)
    for p, period in enumerate(model.settings.periods):
        fields = dict(zip(ROAD_FIELDS, road, strict=True))
        fields["distance"] = fields["distance"] * (1 + 0.4 * p) * longer
        model.skims.set_road(period.name, matrix(ids, ROAD_FIELDS, fields.values()))
    moved = {"cost_distance_elasticity": 0.9, "cost_income_elasticity": 1.2}
    try:
        data = estimation.mode_choice(formed_survey)
        spec = estimation.Spec(data)
        for key, value in moved.items():
            spec.set(f"utility.all.{key}", value)
        estimator = estimation.to_biogeme(data, spec)
        found = estimator.simulate(estimator.expressions_registry.free_betas_init_values)["log_like"].to_numpy()

        folder = shutil.copytree(files, tmp_path / "coefficients")
        path = folder / "departure_mode.yml"
        entries = yaml.safe_load(path.read_text())
        entries["utility"]["all"] |= moved
        path.write_text(yaml.safe_dump(entries, sort_keys=False))
        model.load_coefficients(folder)
        exact = estimation.mode_choice(formed_survey).log_probability

        tours = pd.Series(formed_survey._tours.destination, index=formed_survey._tours.tour_id)
        plain = model._context.landuse.column("parking_rate")[tours[data.table.tour_id].to_numpy()] == 0
        for mode in ("pnr", "knr"):
            plain &= data.table[f"av.{mode}"].to_numpy() == 0
        assert plain.sum() > 100
        np.testing.assert_allclose(found[plain], exact[plain], rtol=0, atol=1e-5)
    finally:
        model.load_coefficients(files)
        set_skims(model, supply)


def test_the_data_has_the_engines_likelihood(survey):
    data = estimation.mode_choice(survey)
    assert estimation.check_likelihood(data) < 1e-4


def test_estimation_recovers_the_mode_choice(survey):
    data = estimation.mode_choice(survey)
    spec = estimation.Spec(data)
    spec.free(*(place for place in TRUTH if "nesting" not in place))
    spec.free("nesting.all.nest_scale.car", "nesting.all.time_scale", lower=0.05, upper=1.0)
    shifts = {mode: spec.beta(f"{mode}_shift") for mode in SHIFTED}
    for purpose in survey.model.settings.purposes:
        for mode, shift in shifts.items():
            place = f"constants.{purpose}.{mode}"
            spec.set(place, [value + shift for value in spec[place]])
    result = estimation.estimate(data, spec)

    truth = TRUTH | {f"{mode}_shift": -shift for mode, shift in SHIFTED.items()}
    estimates = result.estimates.loc[list(truth)]
    error = (estimates.value - np.array(list(truth.values()))) / estimates.robust_std_err
    assert result.converged and np.abs(error).max() < 3, error
    # The hour terms follow time_scale
    scale = estimates.value["nesting.all.time_scale"]
    work = survey.model.settings.purposes.index("work")
    hours = survey.model._context.coefficients.departure_mode.out_hour[work]
    np.testing.assert_allclose(result.values["departure.work.out_hour"], hours * scale / 0.6)


def test_rows_at_a_time_gives_biogemes_mode_choice(survey):
    data = estimation.mode_choice(survey)
    difference = estimation.check_likelihood(data)
    assert abs(estimation.check_likelihood(data, rows_at_a_time=1000) - difference) < 1e-10
    data = dataclasses.replace(data, table=data.table.iloc[:2000], log_probability=data.log_probability[:2000])
    spec = estimation.Spec(data)
    spec.free("utility.all.car_time", "utility.all.walk_time")
    spec.free("nesting.all.nest_scale.car", "nesting.all.time_scale", lower=0.05, upper=1.0)
    by_rows = estimation.estimate(data, copy.deepcopy(spec), rows_at_a_time=300)
    result = estimation.estimate(data, spec)
    assert by_rows.converged and result.converged
    np.testing.assert_allclose(by_rows.loglike, result.loglike, rtol=1e-8)
    ours, theirs = by_rows.estimates, result.estimates
    assert (np.abs(ours.value - theirs.value) <= 0.01 * theirs.robust_std_err).all()
    np.testing.assert_allclose(ours.robust_std_err, theirs.robust_std_err, rtol=0.01)


def test_forms_are_written_back(survey, tmp_path):
    files = survey.model.settings.coefficients_folder
    data = estimation.mode_choice(survey)
    spec = estimation.Spec(data)
    spec.set("person_columns.walk_transit.age.values.1", -0.125)
    spec.set("person_columns.walk.age", -0.5)
    spec.set("zone_columns.bike.parking_cost", 0.25)
    result = estimation.Result(pd.DataFrame(), {p: spec[p] for p in spec._places}, 0, 0, 0, True, None, data)
    result.write(tmp_path / "written")
    entries = yaml.safe_load((tmp_path / "written/departure_mode.yml").read_text())
    survey.model.load_coefficients(files)
    assert entries["zone_columns"]["bike"] == {"parking_cost": 0.25}
    written = entries["person_columns"]
    assert written["walk"] == {"age": -0.5}
    assert written["walk_transit"]["age"] == AGE | {"values": [0.02, -0.125, 0.02, 0.0]}
