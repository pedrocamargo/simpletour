"""Estimation of the functional forms of tour frequency and car ownership, on a run that was made with them."""

import shutil
from typing import Any

import numpy as np
import pytest
import yaml
from region import SyntheticSupply, set_skims

from simpletour import DemandModel, estimation

AGE: dict[str, Any] = {"form": "spline", "knots": [35, 60], "values": [0.05, -0.03, 0.02]}
INCOME: dict[str, Any] = {"form": "bands", "edges": [35_000, 60_000], "values": [0.0, 0.5, 1.0]}
SIZE: dict[str, Any] = {
    "form": "categories",
    "values": {2: [0.0, 0.5, 1.0, 1.2], 3: [0.0, 0.7, 1.4, 1.8], 4: [0.0, 0.8, 1.7, 2.2]},
}


@pytest.fixture
def demand_model(region, tmp_path) -> DemandModel:
    """The region with forms in the shopping tours and car ownership, which the `survey` fixture is a run of"""
    folder = shutil.copytree(region.parent, tmp_path / "model", ignore=shutil.ignore_patterns("output"))
    files = folder / "coefficients"
    frequency = yaml.safe_load((files / "tour_frequency.yml").read_text(encoding="utf-8"))
    frequency["shopping"] |= {"person_columns": {"age": AGE}, "income": INCOME}
    frequency["shopping"]["zone_columns"] = {"parking_cost": {"form": "log", "value": -0.1}}
    (files / "tour_frequency.yml").write_text(yaml.safe_dump(frequency, sort_keys=False), encoding="utf-8")
    cars = yaml.safe_load((files / "car_ownership.yml").read_text(encoding="utf-8"))
    cars["household_columns"] = {"hh_size": SIZE}
    slopes = cars["terms"]["work_accessibility"]
    cars["terms"]["work_accessibility"] = {"form": "spline", "knots": [0], "values": [slopes, slopes]}
    (files / "car_ownership.yml").write_text(yaml.safe_dump(cars, sort_keys=False), encoding="utf-8")
    model = DemandModel(folder / region.name)
    set_skims(model, SyntheticSupply(folder))
    return model


def recovered(result, places, generating):
    assert result.converged
    estimates = result.estimates.loc[places]
    errors = (estimates["value"] - generating) / estimates["robust_std_err"]
    assert (errors.abs() < 3).all(), errors


def test_tour_frequency_recovers_a_spline_and_bands(survey, tmp_path):
    pytest.importorskip("biogeme")
    data = estimation.tour_frequency(survey, "shopping")
    assert estimation.check_likelihood(data) < 1e-4
    places = [f"shopping.person_columns.age.values.{i}" for i in range(3)]
    places += [f"shopping.income.values.{i}" for i in (1, 2)]
    spec = estimation.Spec(data)
    spec.free(*places, start=0.0)
    spec.free("shopping.constant[0]", "shopping.constant[1]", "shopping.constant[2]")
    result = estimation.estimate(data, spec)
    recovered(result, places, [*AGE["values"], *INCOME["values"][1:]])

    result.write(tmp_path / "estimated")
    section = survey.model._context.coefficients.tour_frequency["shopping"]
    age, income = section["person_columns"]["age"], section["income"]
    written = [*age["values"], *income["values"]]
    estimates = [result.values[place] for place in places]
    np.testing.assert_allclose(written, [*estimates[:3], 0.0, *estimates[3:]], rtol=1e-5)
    assert age["knots"] == AGE["knots"] and income["edges"] == INCOME["edges"]


def test_car_ownership_recovers_categories(survey, tmp_path):
    pytest.importorskip("biogeme")
    data = estimation.car_ownership(survey)
    assert estimation.check_likelihood(data) < 1e-4
    spec = estimation.Spec(data)
    places, generating = [], []
    for category, values in SIZE["values"].items():
        for cars in (2, 3):  # hardly any household of the sample has no car, so 1 car stays as it is
            places.append(f"household_columns.hh_size.values.{category}[{cars}]")
            generating.append(values[cars])
    spec.free(*places, start=0.0)
    result = estimation.estimate(data, spec)
    recovered(result, places, generating)

    result.write(tmp_path / "estimated")
    term = survey.model._context.coefficients.car_ownership["household_columns"]["hh_size"]
    written = [term["values"][category][cars] for category in SIZE["values"] for cars in (2, 3)]
    np.testing.assert_allclose(written, result.estimates.loc[places, "value"], rtol=1e-5)
