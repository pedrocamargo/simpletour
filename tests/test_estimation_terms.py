"""Estimated Box-Cox powers, and the terms of the estimation alone on the survey's columns"""

import shutil

import numpy as np
import pandas as pd
import pytest
import yaml
from region import SyntheticSupply, set_skims, write_survey

from simpletour import DemandModel, estimation

pytest.importorskip("biogeme")

POWER, VALUE = 0.4, -1.2  # of the distance of the shopping destinations
SHIFT = 1.0  # of the constant of two cars in the second of two pooled surveys


def test_estimation_recovers_a_box_cox_power(region, tmp_path):
    folder = shutil.copytree(region.parent, tmp_path / "region")
    path = folder / "coefficients" / "tour_destination.yml"
    entries = yaml.safe_load(path.read_text(encoding="utf-8"))
    entries["shopping"]["distance"] = {"form": "box_cox", "power": POWER, "value": VALUE}
    path.write_text(yaml.safe_dump(entries, sort_keys=False), encoding="utf-8")
    model = DemandModel(folder / region.name)
    set_skims(model, SyntheticSupply(folder))
    model.run()
    survey = estimation.Survey(model, *write_survey(model, folder, n_households=10_000))
    entries["shopping"]["distance"] |= {"power": 1.0, "value": -0.4}  # the estimation starts away from the truth
    path.write_text(yaml.safe_dump(entries, sort_keys=False), encoding="utf-8")
    model.load_coefficients(folder / "coefficients")

    data = estimation.tour_destination(survey, "shopping", alternatives=20)
    spec = estimation.Spec(data)
    places = ["shopping.distance.value", "shopping.distance.power"]
    spec.free(*places)
    result = estimation.estimate(data, spec)
    # The likelihood with the power in it starts at the engine's
    assert result.initial_loglike == pytest.approx(data.table.weight @ data.log_probability, rel=1e-5)
    estimates = result.estimates.loc[places]
    error = (estimates.value - [VALUE, POWER]) / estimates.robust_std_err
    assert result.converged and np.abs(error).max() < 3, error
    assert estimates.robust_std_err[places[1]] < 0.2
    # At a power of 0, where the transform is ln x, the slope in the power is that of the likelihood around it
    spec = estimation.Spec(data)
    spec.free(places[0])
    spec.free(places[1], start=0.0)
    estimator = estimation.to_biogeme(data, spec)
    at = {
        power: estimator.function_evaluator.evaluate(
            {places[0]: VALUE, places[1]: power}, gradient=True, hessian=False, bhhh=False
        )
        for power in (-2e-3, 0.0, 2e-3)
    }
    slope = (at[2e-3].function - at[-2e-3].function) / 4e-3
    assert at[0.0].gradient[estimator.expressions_registry.free_betas_names.index(places[1])] == pytest.approx(
        slope, rel=1e-3
    )

    result.write(tmp_path / "estimated")
    term = model._context.coefficients.tour_destination["shopping"]["distance"]
    assert term["power"] == pytest.approx(estimates.value[places[1]], rel=1e-5)
    assert term["value"] == pytest.approx(estimates.value[places[0]], rel=1e-5)


def test_a_survey_term_is_estimated_and_not_written(demand_model, tmp_path):
    # Two surveys, one of each half of the households: more have two cars in the second
    demand_model.run()
    paths = write_survey(demand_model, tmp_path, n_households=10_000)
    households, persons, tours = (pd.read_parquet(path) for path in paths)
    constant = demand_model._context.coefficients.car_ownership["terms"]["constant"]
    original = list(constant)
    constant[2] += SHIFT
    demand_model.run_long_term()
    households["wave"] = households.household_id % 2
    cars = demand_model.households.set_index("household_id").cars[households.household_id].to_numpy()
    households["cars"] = np.where(households.wave == 1, cars, households.cars)
    constant[:] = original
    survey = estimation.Survey(demand_model, households, persons, tours)

    data = estimation.car_ownership(survey)
    spec = estimation.Spec(data)
    spec.survey_term("wave", 2)
    spec.free("terms.constant[1]")
    result = estimation.estimate(data, spec)
    term = result.estimates.loc["survey.wave.2"]
    assert result.converged and abs(term.value - SHIFT) < 3 * term.robust_std_err < 0.6
    assert list(result.values) == ["terms.constant[1]"]

    result.write(tmp_path / "estimated")
    assert "wave" not in (tmp_path / "estimated" / "car_ownership.yml").read_text(encoding="utf-8")
    assert demand_model._context.coefficients.car_ownership["terms"]["constant"][2] == original[2]
