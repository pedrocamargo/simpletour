import shutil

import numpy as np
import pandas as pd
import pytest
import yaml
from region import SyntheticSupply, price_parking, set_skims, write_survey

from simpletour import DemandModel, estimation

pytest.importorskip("biogeme")


# Bases of the work tours' hour terms that the 300 hour pairs identify: one hat of each is left out as the reference
def bases() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    out = estimation.hats([2, 4, 6, 10])[:, [0, 2, 3]]
    ret = estimation.hats([9, 13, 17])[:, [0, 2]]
    duration = estimation.hats([4, 9, 14])[:, [0, 2]]
    return out, ret, duration


# The generating values of their columns, in units of time_scale
TRUTH = {"out_hour": [-2.0, -1.0, -2.5], "ret_hour": [-1.5, -1.2], "duration": [-2.0, -1.5]}
SHIFTS = "purpose,person_type,term,hour,value\n" + "".join(
    f"work,part_time_worker,out_hour,{hour},0.6\n" for hour in range(5, 10)
)


# The work tours' hour terms of the files are `share` of the generating values on the bases, times time_scale
def set_hour_terms(folder, share: float) -> None:
    path = folder / "coefficients" / "departure_mode.yml"
    entries = yaml.safe_load(path.read_text())
    scale = share * entries["nesting"]["all"]["time_scale"]
    for (term, values), basis in zip(TRUTH.items(), bases(), strict=True):
        entries["departure"]["work"][term] = (scale * basis @ values).tolist()
    path.write_text(yaml.safe_dump(entries, sort_keys=False))


@pytest.fixture(scope="module")
def survey(region, tmp_path_factory):
    """A survey of a run of the region with transit fare classes, VoT bands, hour shifts by person type and parking by
    the hour, free for some workers, whose files have since moved away from the generating hour terms"""
    folder = shutil.copytree(region.parent, tmp_path_factory.mktemp("hours") / "region")
    price_parking(folder)
    settings = yaml.safe_load((folder / region.name).read_text())
    settings["population"]["income_bands"] = [30_000, 60_000]
    fares = {"part_time_worker": {"base": 1.0}, "school_child": {"base": 0.5}}
    settings["skims"]["fare"]["person_type"] = fares
    (folder / region.name).write_text(yaml.safe_dump(settings, sort_keys=False))
    coefficients = folder / "coefficients"
    entries = yaml.safe_load((coefficients / "departure_mode.yml").read_text())
    entries["utility"]["all"]["cost"] = [-0.35, -0.25, -0.15]
    entries["utility"]["work"]["cost"] = [-0.25, -0.18, -0.1]
    entries["person_type_departure"] = "shifts.csv"
    (coefficients / "shifts.csv").write_text(SHIFTS)
    (coefficients / "departure_mode.yml").write_text(yaml.safe_dump(entries, sort_keys=False))
    set_hour_terms(folder, 1.0)

    model = DemandModel(folder / region.name)
    set_skims(model, SyntheticSupply(folder))
    model.run()
    survey = estimation.Survey(model, *write_survey(model, folder))
    set_hour_terms(folder, 0.5)
    model.read_coefficients(coefficients)
    return survey


def test_the_data_has_the_engines_likelihood(survey):
    data = estimation.departure_time(survey, "work")
    assert estimation.check(data) < 1e-4


def test_estimation_recovers_the_hour_terms(survey):
    data = estimation.departure_time(survey, "work")
    spec = estimation.Spec(data)
    spec.hours("work", *bases())
    result = estimation.estimate(data, spec)
    truth = {f"departure.work.{term}.{k}": value for term, values in TRUTH.items() for k, value in enumerate(values)}
    error = (result.estimates["value"] - pd.Series(truth)) / result.estimates["robust_std_err"]
    assert result.converged and len(error) == len(truth) and error.abs().max() < 3
