import shutil
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import yaml
from region import FILES, SyntheticSupply, set_skims

from simpletour import DemandModel
from simpletour import _terms as terms
from simpletour._data.settings import load_coefficients

RATES_AND_DISTANCES = {
    "tour_rates": {
        "work": 0.42,
        "education": 0.19,
        "escort": 0.3,
        "shopping": 0.33,
        "personal_business": {"retired": 0.6},
        "social": 0.2,
    },
    "tour_distances": {"escort": 2.3, "shopping": 3.0, "personal_business": 3.3, "social": 3.45},
}
MODES_AND_HOURS = {
    "mode_shares": {
        "work": {"car_driver": 0.55, "walk_transit": 0.2, "walk": 0.12, "bike": 0.1},
        "education": {"car_passenger": 0.5, "walk_transit": 0.2},
        "shopping": {"walk_transit": 0.15},
    },
    "departure_hours": {"work": {7: 0.4, 8: 0.45}, "education": {7: 0.3, 8: 0.6}},
}
CARS_COMMUTES_RETURNS_STOPS = {
    "car_ownership": {0: 0.05, 1: 0.25, 2: 0.45, 3: 0.25},
    "work_from_home": {"home": 0.12},
    "tour_distances": {"work": 3.0, "education": 2.7},
    "return_hours": {"work": {16: 0.25, 17: 0.5}},
    "stop_rates": {"work": {"outbound": 0.22, "return": 0.35}, "shopping": {"outbound": 0.18}},
}
ZONE_ARRIVALS = {
    "tour_distances": {"shopping": 3.0},  # which the zone constants move too
    "zone_arrivals": {
        31: 600,  # three times what the zone attracts without a constant
        57: {"trips": 150, "purposes": ["shopping", "personal_business"], "mode": "car_driver", "period": "midday"},
    },
}


@pytest.mark.parametrize(
    ("targets", "tolerance"),
    [
        (RATES_AND_DISTANCES, 0.01),
        (MODES_AND_HOURS, 0.01),
        (CARS_COMMUTES_RETURNS_STOPS, 0.015),  # the car shares are of whole households and can hover just above 1%
        (ZONE_ARRIVALS, 0.01),
    ],
    ids=["rates_distances", "modes_hours", "cars_commutes_returns_stops", "zone_arrivals"],
)
def test_calibration_reaches_the_targets_and_is_written(demand_model, tmp_path, targets, tolerance):
    path = tmp_path / "targets.yml"
    path.write_text(yaml.safe_dump(targets), encoding="utf-8")
    report = demand_model.calibrate(path, tolerance=tolerance)
    error = report[["initial", "final"]].div(report["target"], axis=0).sub(1).abs()
    assert (error["final"] <= tolerance).all() and (error["final"] < error["initial"]).all(), report

    demand_model.write_coefficients(tmp_path / "coefficients")
    ctx = demand_model._context
    written = load_coefficients(replace(ctx.settings, coefficients_folder=tmp_path / "coefficients"), ctx.landuse)
    for name in ("tour_frequency", "tour_destination", "work_location", "school_location", "car_ownership", "detours"):
        assert getattr(written, name) == getattr(ctx.coefficients, name), name
    for name in ("asc", "out_hour", "out_hour_pt", "ret_hour", "ret_hour_pt"):
        np.testing.assert_allclose(
            getattr(written.departure_mode, name), getattr(ctx.coefficients.departure_mode, name), rtol=1e-12
        )
    files = (tmp_path / "coefficients").glob("*.yml")
    assert demand_model.coefficients == {file.stem: yaml.safe_load(file.read_text(encoding="utf-8")) for file in files}


def test_mode_and_hour_shares_are_expected_values(demand_model, tmp_path):
    path = tmp_path / "targets.yml"
    path.write_text(yaml.safe_dump(MODES_AND_HOURS | {"return_hours": {"work": {17: 0.5}}}), encoding="utf-8")
    # probabilities move smoothly with the constants, to a tolerance below one tour of the smaller simulated shares
    report = demand_model.calibrate(path, max_iterations=20, tolerance=0.001)
    assert (report["final"] / report["target"] - 1).abs().max() <= 0.001, report


@pytest.mark.parametrize("constant", [[12.0, -3.5], [-30.0, -33.5]], ids=["saturated", "no_tours"])
def test_tour_rate_recovers_from_a_constant_far_off(demand_model, tmp_path, constant):
    demand_model._context.coefficients.tour_frequency["work"]["constant"] = constant
    path = tmp_path / "targets.yml"
    path.write_text(yaml.safe_dump({"tour_rates": {"work": 0.01}}), encoding="utf-8")
    report = demand_model.calibrate(path, max_iterations=30, tolerance=0.05)
    assert report["final"].item() == pytest.approx(0.01, rel=0.05), report


def test_a_distance_that_overshoots_converges(demand_model, tmp_path):
    # in a region four times as long, the mean distance responds about twice as strongly as the full step assumes
    demand_model.skims.road[:, terms.ROAD_FIELDS.index("distance")] *= 4
    path = tmp_path / "targets.yml"
    path.write_text(yaml.safe_dump({"tour_distances": {"social": 3.2}}), encoding="utf-8")
    report = demand_model.calibrate(path, max_iterations=10, tolerance=0.02)
    assert report["final"].item() == pytest.approx(3.2, rel=0.02), report


def test_shares_are_rescaled_when_no_other_mode_is_available(demand_model, tmp_path):
    ctx = demand_model._context
    enabled = np.array([mode in ("car_driver", "car_passenger", "walk", "bike") for mode in terms.MODES], np.uint8)
    ctx.settings = replace(ctx.settings, modes_enabled=enabled)
    path = tmp_path / "targets.yml"
    shares = {"car_driver": 0.5, "car_passenger": 0.2, "walk": 0.1, "bike": 0.1}  # add up to 0.9
    path.write_text(yaml.safe_dump({"mode_shares": {"shopping": shares}}), encoding="utf-8")
    report = demand_model.calibrate(path)
    np.testing.assert_allclose(report["final"], report["target"] / 0.9, rtol=0.01)


def test_tour_rates_of_the_model_s_person_types(region, tmp_path):
    folder = shutil.copytree(region.parent, tmp_path / "types", ignore=shutil.ignore_patterns("output"))
    data = yaml.safe_load((folder / region.name).read_text())
    rules = [{"type": "child", "max_age": 17}, {"type": "adult"}]
    data["population"]["person_types"] = {"names": ["adult", "child"], "rules": rules}
    (folder / region.name).write_text(yaml.safe_dump(data, sort_keys=False))
    model = DemandModel(folder / region.name)
    set_skims(model, SyntheticSupply(folder))
    path = tmp_path / "targets.yml"
    path.write_text(yaml.safe_dump({"tour_rates": {"shopping": {"child": 0.1, "adult": 0.4}}}), encoding="utf-8")
    report = model.calibrate(path, tolerance=0.02)
    assert (report["final"] / report["target"] - 1).abs().max() <= 0.02, report
    terms_ = model._context.coefficients.tour_frequency["shopping"]["person_type"]  # of the model's types
    written = model.coefficients["tour_frequency"]["shopping"]["person_type"]
    assert {name: written[name] for name in ("adult", "child")} == terms_


def test_calibration_with_fixed_long_term_decisions(demand_model, tmp_path):
    demand_model.run()
    demand_model.write_outputs(tmp_path)
    demand_model.load_long_term_decisions(tmp_path / "household_choices.parquet", tmp_path / "person_choices.parquet")
    households, persons = demand_model.households, demand_model.persons

    path = tmp_path / "targets.yml"
    targets = {"car_ownership": {0: 0.05}, "tour_distances": {"work": 3.0, "education": 2.7, "shopping": 3.0}}
    path.write_text(yaml.safe_dump(targets | {"work_from_home": {"home": 0.1}}), encoding="utf-8")
    long_term = "car_ownership, tour_distances.education, tour_distances.work, work_from_home:"
    with pytest.raises(ValueError, match=long_term):
        demand_model.calibrate(path)

    path.write_text(yaml.safe_dump({"mode_shares": {"work": {"walk": 0.2}}}), encoding="utf-8")
    report = demand_model.calibrate(path)
    assert report["final"].item() == pytest.approx(0.2, rel=0.01)
    pd.testing.assert_frame_equal(demand_model.households, households)
    pd.testing.assert_frame_equal(demand_model.persons, persons)


def test_calibration_on_saved_skims_with_the_region_targets(region, tmp_path):
    base = DemandModel(region)
    set_skims(base, SyntheticSupply(region.parent))
    base.run()
    base.save_state(tmp_path / "base")

    model = DemandModel(region)
    model.load_state(tmp_path / "base")
    report = model.calibrate(FILES / "calibration_targets.yml")
    error = report[["initial", "final"]].div(report["target"], axis=0).sub(1).abs()
    assert error["final"].mean() < 0.2 * error["initial"].mean()
