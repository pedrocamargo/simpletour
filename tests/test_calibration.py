from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import yaml
from region import FILES, SyntheticSupply

from simpletour import calibration, terms
from simpletour.data.settings import load_coefficients
from simpletour.model import entry, feedback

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
    "targets",
    [RATES_AND_DISTANCES, MODES_AND_HOURS, CARS_COMMUTES_RETURNS_STOPS, ZONE_ARRIVALS],
    ids=["rates_distances", "modes_hours", "cars_commutes_returns_stops", "zone_arrivals"],
)
def test_calibration_reaches_the_targets_and_is_written(ctx, tmp_path, targets):
    path = tmp_path / "targets.yml"
    path.write_text(yaml.safe_dump(targets), encoding="utf-8")
    report = calibration.calibrate(ctx, path)
    error = report[["initial", "final"]].div(report["target"], axis=0).sub(1).abs()
    assert (error["final"] <= 0.01).all() and (error["final"] < error["initial"]).all(), report

    calibration.write_coefficients(ctx, tmp_path / "coefficients")
    written = load_coefficients(replace(ctx.settings, coefficients_folder=tmp_path / "coefficients"), ctx.landuse)
    for name in ("tour_frequency", "tour_destination", "work_location", "school_location", "car_ownership", "detours"):
        assert getattr(written, name) == getattr(ctx.coefficients, name), name
    for name in ("asc", "out_hour", "out_hour_pt", "ret_hour", "ret_hour_pt"):
        np.testing.assert_allclose(
            getattr(written.departure_mode, name), getattr(ctx.coefficients.departure_mode, name), rtol=1e-12
        )


def test_mode_and_hour_shares_are_expected_values(ctx, tmp_path):
    path = tmp_path / "targets.yml"
    path.write_text(yaml.safe_dump(MODES_AND_HOURS | {"return_hours": {"work": {17: 0.5}}}), encoding="utf-8")
    # probabilities move smoothly with the constants, to a tolerance below one tour of the smaller simulated shares
    report = calibration.calibrate(ctx, path, max_iterations=20, tolerance=0.001)
    assert (report["final"] / report["target"] - 1).abs().max() <= 0.001, report


@pytest.mark.parametrize("constant", [[12.0, -3.5], [-30.0, -33.5]], ids=["saturated", "no_tours"])
def test_tour_rate_recovers_from_a_constant_far_off(ctx, tmp_path, constant):
    ctx.coefficients.tour_frequency["work"]["constant"] = constant
    path = tmp_path / "targets.yml"
    path.write_text(yaml.safe_dump({"tour_rates": {"work": 0.01}}), encoding="utf-8")
    report = calibration.calibrate(ctx, path, max_iterations=30, tolerance=0.05)
    assert report["final"].item() == pytest.approx(0.01, rel=0.05), report


def test_a_distance_that_overshoots_converges(ctx, tmp_path):
    # in a region four times as long, the mean distance responds about twice as strongly as the full step assumes
    ctx.skims.road[:, terms.ROAD_FIELDS.index("distance")] *= 4
    path = tmp_path / "targets.yml"
    path.write_text(yaml.safe_dump({"tour_distances": {"social": 3.2}}), encoding="utf-8")
    report = calibration.calibrate(ctx, path, max_iterations=10, tolerance=0.02)
    assert report["final"].item() == pytest.approx(3.2, rel=0.02), report


def test_shares_are_rescaled_when_no_other_mode_is_available(ctx, tmp_path):
    enabled = np.array([mode in ("car_driver", "car_passenger", "walk", "bike") for mode in terms.MODES], np.uint8)
    ctx.settings = replace(ctx.settings, modes_enabled=enabled)
    path = tmp_path / "targets.yml"
    shares = {"car_driver": 0.5, "car_passenger": 0.2, "walk": 0.1, "bike": 0.1}  # add up to 0.9
    path.write_text(yaml.safe_dump({"mode_shares": {"shopping": shares}}), encoding="utf-8")
    report = calibration.calibrate(ctx, path)
    np.testing.assert_allclose(report["final"], report["target"] / 0.9, rtol=0.01)


def test_calibration_needs_skims(region, tmp_path):
    with pytest.raises(ValueError, match="needs skims"):
        calibration.calibrate(entry.load(region), tmp_path / "targets.yml")
    with pytest.raises(SystemExit):  # neither --skims nor --project
        calibration.main([str(region), "targets.yml", str(tmp_path)])


def test_command_line_on_saved_skims_with_the_region_targets(region, tmp_path):
    ctx = entry.load(region)
    ctx.settings = replace(ctx.settings, output_folder=tmp_path / "run")
    feedback.run(ctx, SyntheticSupply(region.parent))

    targets = FILES / "calibration_targets.yml"
    calibration.main([str(region), str(targets), str(tmp_path), "--skims", str(tmp_path / "run")])
    report = pd.read_csv(tmp_path / "calibration_report.csv")
    error = report[["initial", "final"]].div(report["target"], axis=0).sub(1).abs()
    assert error["final"].mean() < 0.2 * error["initial"].mean()
    assert (tmp_path / "departure_mode.yml").exists()
