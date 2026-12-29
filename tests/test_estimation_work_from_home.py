import shutil

import numpy as np
import pandas as pd
import pytest
import yaml
from region import SyntheticSupply, estimate_both_ways, set_skims, write_survey

from simpletour import DemandModel, estimation

pytest.importorskip("biogeme")

HOME, SOME = "work_from_home", "work_from_home.hybrid.some_days"
# Full time at home by bands of income, and on some days linear in it
TRUTH = {
    f"{HOME}.constant": -1.0,
    f"{HOME}.income_100k.values.0": -0.8,
    f"{HOME}.income_100k.values.2": 0.8,
    f"{SOME}.constant": -1.5,
    f"{SOME}.income_100k": 0.4,
}


@pytest.fixture
def survey(region, tmp_path) -> estimation.Survey:
    """Every household of a run of the region with a hybrid tier, whose files then move off the generating values"""
    folder = shutil.copytree(region.parent, tmp_path / "region")
    path = folder / "coefficients" / "work_location.yml"
    entries = yaml.safe_load(path.read_text())
    work = entries["work_from_home"]
    bands = {"form": "bands", "edges": [0.6, 1.2], "values": [-0.8, 0.0, 0.8]}
    work |= {"constant": -1.0, "income_100k": bands}
    work["person_columns"] = {"age": {"form": "spline", "knots": [40], "values": [0.01, -0.01]}}
    work["hybrid"] = {"some_days": {"commute_probability": 0.6, "constant": -1.5, "income_100k": 0.4}}
    path.write_text(yaml.safe_dump(entries, sort_keys=False))
    model = DemandModel(folder / region.name)
    set_skims(model, SyntheticSupply(folder))
    model.run()
    survey = estimation.Survey(model, *write_survey(model, tmp_path, n_households=10_000))
    work |= {"constant": -2.0, "income_100k": bands | {"values": [0.0, 0.0, 0.3]}}
    work["hybrid"]["some_days"] |= {"constant": -0.5, "income_100k": 0.0}
    path.write_text(yaml.safe_dump(entries, sort_keys=False))
    model.load_coefficients(folder / "coefficients")
    model.run_long_term()
    return survey


def test_estimation_recovers_work_from_home(survey, tmp_path):
    # Without works_from_home, wfh_tier says who works from home full time
    households, persons, tours = (tmp_path / f"survey_{name}.parquet" for name in ("households", "persons", "tours"))
    tiers = pd.read_parquet(persons).drop(columns="works_from_home")
    alone = estimation.Survey(survey.model, households, tiers, tours)
    np.testing.assert_array_equal(alone._context().work_zone, survey._context().work_zone)

    data = estimation.work_from_home(survey)
    assert estimation.check_likelihood(data) < 1e-4
    spec = estimation.Spec(data)
    spec.free(*TRUTH)
    result = estimate_both_ways(data, spec, rows_at_a_time=300)
    estimates = result.estimates.loc[list(TRUTH)]
    error = (estimates.value - np.array(list(TRUTH.values()))) / estimates.robust_std_err
    assert result.converged and np.abs(error).max() < 3, error

    result.write(tmp_path / "estimated")
    work = survey.model._context.coefficients.work_location["work_from_home"]
    assert work["income_100k"]["values"][2] == pytest.approx(estimates.value[f"{HOME}.income_100k.values.2"], 1e-5)
    assert work["income_100k"]["values"][1] == 0 and work["income_100k"]["edges"] == [0.6, 1.2]
    some = work["hybrid"]["some_days"]["income_100k"]
    assert some["value"] == pytest.approx(estimates.value[f"{SOME}.income_100k"], 1e-5)
