import shutil

import numpy as np
import pandas as pd
import pytest
import yaml
from region import SyntheticSupply, make_region, set_skims, write_survey

from simpletour import DemandModel, estimation

pytest.importorskip("biogeme")


def edit(path, change):
    data = yaml.safe_load(path.read_text())
    change(data)
    path.write_text(yaml.safe_dump(data, sort_keys=False))


@pytest.fixture
def survey(region, tmp_path) -> estimation.Survey:
    """Every household of a run of the region, with a fare class, VoT bands, a zone column and a zone constant"""
    folder = shutil.copytree(region.parent, tmp_path / "region")
    free = {"base": 0.0, "per_extra_boarding": 0.0, "per_km": 0.0}
    edit(folder / region.name, lambda s: s["skims"]["fare"].update(person_type={"retired": free}))
    edit(folder / region.name, lambda s: s["population"].update(income_bands=[40_000, 90_000]))
    files = folder / "coefficients"
    edit(files / "departure_mode.yml", lambda c: c["utility"]["all"].update(cost=[-0.35, -0.25, -0.15]))
    edit(files / "tour_destination.yml", lambda c: c["all"].update(zone_columns={"parking_cost": -0.05}))
    edit(files / "tour_destination.yml", lambda c: c["shopping"].update(zone_constants={1: 0.5}))
    model = DemandModel(folder / region.name)
    set_skims(model, SyntheticSupply(folder))
    model.run()
    model._context.stations.shadow_price[:] = 0  # the run chose its destinations at these lot prices
    return estimation.Survey(model, *write_survey(model, tmp_path, n_households=10_000))


def perturb(section, place):
    """Move the shared coefficients of a section, and return their generating values by place"""
    truth = {
        f"{place}.logsum": section["logsum"],
        f"{place}.distance.linear": section["distance"]["linear"],
        f"{place}.distance.log": section["distance"]["log"],
        f"{place}.intrazonal": section["intrazonal"],
    }
    section["logsum"] *= 0.5
    section["distance"] = {"linear": section["distance"]["linear"] * 1.5, "log": section["distance"]["log"] * 0.5}
    section["intrazonal"] = 0.0
    return truth


def assert_recovers(data, spec, truth):
    result = estimation.estimate(data, spec)
    assert result.converged
    estimates = result.estimates.loc[list(truth)]
    error = np.abs(estimates["value"] - list(truth.values()))
    assert (error <= 3 * estimates["robust_std_err"]).all(), estimates


def test_the_likelihood_is_the_engines(survey):
    for data in (
        estimation.tour_destination(survey, "shopping"),
        estimation.tour_destination(survey, "shopping", alternatives=20),
        estimation.work_location(survey),
        estimation.work_location(survey, alternatives=20),
        estimation.school_location(survey, "primary"),
        estimation.school_location(survey, "secondary", alternatives=20),
    ):
        assert estimation.check(data) < 1e-4, data.name

    # The usual locations take the run's shadow prices as an offset, as in application
    prices = survey.model._context.shadow_prices["work"]
    data = estimation.work_location(survey)
    assert prices.any()
    np.testing.assert_array_equal(data.table["offset.0"], prices[data.table["kind"], 0])


def test_tour_destination_recovery_with_sampled_alternatives(survey):
    section = survey.model._context.coefficients.tour_destination["shopping"]
    truth = perturb(section, "shopping")
    truth["shopping.size.emp_service"] = section["size"]["emp_service"]
    section["size"] = section["size"] | {"emp_service": 0.5}
    data = estimation.tour_destination(survey, "shopping", alternatives=20)
    spec = estimation.Spec(data)
    spec.free("shopping.logsum", "shopping.distance.linear", "shopping.distance.log", "shopping.intrazonal")
    spec.free("shopping.size.emp_service", lower=0.0)
    assert_recovers(data, spec, truth)


def test_work_location_recovery(survey):
    truth = perturb(survey.model._context.coefficients.work_location["commute"], "commute")
    data = estimation.work_location(survey, alternatives=30)
    spec = estimation.Spec(data)
    spec.free(*truth)
    assert_recovers(data, spec, truth)


def test_school_location_recovery(survey):
    truth = perturb(survey.model._context.coefficients.school_location["levels"]["primary"], "levels.primary")
    data = estimation.school_location(survey, "primary")
    spec = estimation.Spec(data)
    spec.free(*truth)
    assert_recovers(data, spec, truth)


def test_usual_location_loop_recovery_with_district_constants(tmp_path):
    settings = make_region(tmp_path, n_zones=30, n_persons=12_000, n_stations=4, seed=7)
    land = pd.read_parquet(tmp_path / "landuse.parquet")
    land["district"] = 1 + (land.x > land.x.median()) + 2 * (land.y > land.y.median())
    land.to_parquet(tmp_path / "landuse.parquet", index=False)
    model = DemandModel(settings)
    set_skims(model, SyntheticSupply(tmp_path))
    model.run()
    survey = estimation.Survey(model, *write_survey(model, tmp_path, n_households=12_000))
    truth = perturb(model._context.coefficients.work_location["commute"], "commute")
    model.long_term_decisions()  # the shadow prices of the wrong coefficients, where the loop starts

    result, history = estimation.estimate_usual_location(
        survey, "work", lambda spec: spec.free(*truth), districts="district"
    )
    assert len(history) <= 8
    estimates = result.estimates.loc[list(truth)]
    error = np.abs(estimates["value"] - list(truth.values()))
    assert (error <= 3 * estimates["robust_std_err"]).all(), estimates
    assert result.estimates.index.str.startswith("commute.district.").sum() == 3
    assert set(result.values) == set(truth)  # `write` gets no district constant
