import shutil
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import yaml
from region import SyntheticSupply, set_skims
from test_settings import edit

from simpletour import DemandModel
from simpletour._data.settings import load_coefficients


def model_with(region, tmp_path, keys: list, value) -> DemandModel:
    """A model of the region whose out_of_home.yml has `value` at `keys`, with skims"""
    folder = shutil.copytree(region.parent, tmp_path / "model", ignore=shutil.ignore_patterns("output"))
    edit(folder / "coefficients" / "out_of_home.yml", keys, value)
    model = DemandModel(folder / region.name)
    set_skims(model, SyntheticSupply(folder))
    return model


def test_out_of_home_tours_are_made_during_the_stay_at_the_anchor(region, tmp_path):
    # every mode of the region that may make them
    demand_model = model_with(
        region, tmp_path, ["mode", "allowed", "other"], ["walk", "bike", "walk_transit", "car_passenger"]
    )
    demand_model.run()
    own, tours, trips = demand_model.out_of_home_tours, demand_model.tours, demand_model.trips
    assert len(own) > 200
    assert own["tour_id"].is_unique
    assert not own["tour_id"].isin(tours["tour_id"]).any()
    anchor = tours.set_index("tour_id").loc[own["anchor_tour_id"]].reset_index()
    assert anchor["purpose"].isin(["work", "education"]).all()
    assert (own["anchor_zone_id"].to_numpy() == anchor["destination_id"].to_numpy()).all()
    assert (own["person_id"].to_numpy() == anchor["person_id"].to_numpy()).all()

    # Within the stay, in hours from the start of the model day, and clear of one another
    start = demand_model.settings.day_start
    out, ret = (own["out_hour"].astype(int) - start) % 24, (own["ret_hour"].astype(int) - start) % 24
    assert (out > (anchor["out_hour"].astype(int) - start) % 24).all()
    assert (ret <= (anchor["ret_hour"].astype(int) - start) % 24).all()
    assert (ret - out).between(0, 3).all()
    ordered = own.assign(out=out, ret=ret).sort_values(["anchor_tour_id", "out", "ret"])
    previous = ordered.groupby("anchor_tour_id")["ret"].shift()
    assert previous.notna().any()
    assert not (ordered["out"] < previous).any()
    assert ordered["tour_id"].is_monotonic_increasing  # numbered in time order
    of_anchor = own["purpose"].astype(str).to_numpy() == anchor["purpose"].astype(str).to_numpy()
    assert of_anchor.any()
    assert (own["destination_id"].to_numpy() != own["anchor_zone_id"].to_numpy())[of_anchor].all()

    drivers = anchor["mode"].to_numpy() == "car_driver"
    assert own.loc[drivers, "mode"].isin(["car_driver", "walk"]).all()
    assert own.loc[~drivers, "mode"].isin(["walk", "bike", "walk_transit", "car_passenger"]).all()

    assert trips["trip_id"].is_unique
    of_own = trips[trips["tour_id"].isin(own["tour_id"])]
    assert len(of_own) == 2 * len(own)
    there, back = of_own[of_own["leg"] == 0], of_own[of_own["leg"] == 1]
    for column in ("purpose", "mode", "destination_id"):
        assert (there[column].astype(str).to_numpy() == own[column].astype(str).to_numpy()).all()
    assert (there["origin_id"].to_numpy() == own["anchor_zone_id"].to_numpy()).all()
    assert (back["destination_id"].to_numpy() == own["anchor_zone_id"].to_numpy()).all()
    assert (there["dest_purpose"].astype(str) == there["purpose"].astype(str)).all()
    assert (back["dest_purpose"].astype(str).to_numpy() == anchor["purpose"].astype(str).to_numpy()).all()
    assert demand_model.summary()["trips"].sum() == len(trips)

    demand_model.write_outputs(tmp_path, iteration=2)
    pd.testing.assert_frame_equal(
        pd.read_parquet(tmp_path / "out_of_home_tours_iter_02.parquet"), own, check_categorical=False
    )


def test_out_of_home_tours_move_no_other_choice(demand_model, region, tmp_path):
    demand_model.run()
    without = model_with(region, tmp_path, ["max_per_tour"], 0)
    without.run()
    assert without.out_of_home_tours.empty
    pd.testing.assert_frame_equal(without.tours, demand_model.tours)
    trips = demand_model.trips
    home = trips[trips["tour_id"].isin(demand_model.tours["tour_id"])]
    pd.testing.assert_frame_equal(without.trips, home)


@pytest.mark.parametrize(
    ("keys", "value", "match"),
    [
        (["max_per_tour"], 4, "expected 0 to 3"),
        (["anchors"], ["work", "gym"], "unknown purpose 'gym'"),
        (["mode", "allowed", "other"], ["pnr"], "pnr has station access"),
        (["mode", "allowed"], {"car_driver": ["walk"]}, "no modes for anchor tours by car_passenger"),
        (["departure", "all"], {24: 1.0}, "unknown clock hour 24"),
        (["number", "all"], {}, "number.work.constant: missing"),
        (["destination", "work"], {}, "destination.work.size: stops.yml has no size terms"),
    ],
)
def test_mistakes_of_out_of_home_yml_are_errors(region, tmp_path, keys, value, match):
    with pytest.raises(ValueError, match=match):
        model_with(region, tmp_path, keys, value)


TARGETS = {
    "out_of_home_rates": {"work": 0.3, "education": 0.15},
    "out_of_home_purposes": {"work": {"work": 0.35, "shopping": 0.25}},
    "out_of_home_mode_shares": {"all": {"walk": 0.25, "car_driver": 0.5}},
    "out_of_home_distances": {"all": 2.0},
    "out_of_home_hours": {"all": {12: 0.35, 13: 0.2}},
    "trip_mode_shares": {"all": {"bike": 0.08}},
}


def test_calibration_of_out_of_home_tours(demand_model, tmp_path):
    path = tmp_path / "targets.yml"
    path.write_text(yaml.safe_dump(TARGETS), encoding="utf-8")
    report = demand_model.calibrate(path, max_iterations=20, tolerance=0.02)
    assert (report["final"] / report["target"] - 1).abs().max() <= 0.02, report

    own, tours, trips = demand_model.out_of_home_tours, demand_model.tours, demand_model.trips
    values = report.set_index(["measure", "purpose", "category"])["final"]
    anchors = tours["purpose"] == "work"
    made = own["anchor_tour_id"].isin(tours.loc[anchors, "tour_id"])
    assert made.sum() / anchors.sum() == pytest.approx(values["out_of_home_rates", "work", "all"])
    assert (own["mode"] == "walk").mean() == pytest.approx(values["out_of_home_mode_shares", "all", "walk"])
    assert (own["out_hour"] == 12).mean() == pytest.approx(values["out_of_home_hours", "all", 12])
    # the measures of trips count the out-of-home ones, here as the expected trips of the home-based tours
    bike = values["trip_mode_shares", "all", "bike"]
    assert (trips["mode"] == "bike").mean() == pytest.approx(bike, rel=0.05)

    demand_model.write_coefficients(tmp_path / "coefficients")
    ctx = demand_model._context
    written = load_coefficients(replace(ctx.settings, coefficients_folder=tmp_path / "coefficients"), ctx.landuse)
    found, kept = written.out_of_home, ctx.coefficients.out_of_home
    assert found["number"] == kept["number"]
    np.testing.assert_allclose(found["constant"], kept["constant"])
    for anchor in kept["anchors"]:
        assert found["purpose"][anchor] == pytest.approx(kept["purpose"][anchor])
        np.testing.assert_allclose(found["departure"][anchor], kept["departure"][anchor])
    assert {p: e["distance"] for p, e in found["destination"].items()} == {
        p: e["distance"] for p, e in kept["destination"].items()
    }


def test_targets_of_trips_can_leave_out_of_home_tours_out(demand_model, region, tmp_path):
    sections = {
        "trip_mode_shares": {"all": {"bike": 0.1}, "work": {"walk": 0.1}},
        "trip_distances": {"shopping": 3.0},
        "trip_departure_hours": {"work": {12: 0.02}},
        "trip_dest_purpose_shares": {"all": {"shopping": 0.2}},
        "mode_trip_distances": {"walk": 1.0, "car_driver": 5.0},
    }
    path = tmp_path / "targets.yml"

    def values(model, left_out: bool) -> pd.Series:
        extra = {"out_of_home": "left_out"} if left_out else {}
        path.write_text(yaml.safe_dump({name: section | extra for name, section in sections.items()}), encoding="utf-8")
        return model.calibrate(path, max_iterations=0)["initial"]

    without = values(model_with(region, tmp_path, ["max_per_tour"], 0), False)
    pd.testing.assert_series_equal(values(demand_model, True), without)
    assert (values(demand_model, False) != without).all()


def test_targets_that_no_out_of_home_tour_can_take_move_nothing(demand_model, tmp_path):
    start = demand_model.settings.day_start  # no stay has begun in the first hour of the day
    path = tmp_path / "targets.yml"
    path.write_text(yaml.safe_dump({"out_of_home_hours": {"all": {start: 0.05}}}), encoding="utf-8")
    before = demand_model.coefficients["out_of_home"]
    demand_model.calibrate(path, max_iterations=3)
    assert demand_model.coefficients["out_of_home"] == before


def test_targets_out_of_reach_are_skipped_and_the_others_met(demand_model, tmp_path, caplog):
    # few stays take in hour 4 and few anchor tours are driven, and the listed hours leave nearly nothing to the others
    hours = {4: 0.014, 8: 0.02, 9: 0.05, 10: 0.09, 11: 0.1, 12: 0.28, 13: 0.22, 14: 0.11, 15: 0.07, 16: 0.045}
    modes = {"car_driver": 0.8, "walk": 0.2}
    path = tmp_path / "targets.yml"
    targets = {"out_of_home_hours": {"all": hours}, "out_of_home_mode_shares": {"all": modes}}
    path.write_text(yaml.safe_dump(targets), encoding="utf-8")
    report = demand_model.calibrate(path, max_iterations=10, tolerance=0.02)

    skipped = report["category"].isin([4, "car_driver"])
    assert (report["final"] - report["target"])[~skipped].abs().max() <= 0.01, report  # about 9 of the 900 tours
    warnings = [record.getMessage() for record in caplog.records if "is skipped" in record.getMessage()]
    assert len(warnings) == 2
    assert "out_of_home_hours.all.4: the target of 0.014 is skipped" in warnings[0]
    assert "can go by car_driver" in warnings[1]
    own = demand_model._context.coefficients.out_of_home
    assert max(np.abs(own["departure"][anchor]).max() for anchor in own["anchors"]) <= 10
    assert np.abs(own["constant"]).max() <= 10


def calibrate_hours(region, tmp_path, departure: dict, hours: dict) -> tuple[pd.DataFrame, float]:
    """100 iterations to out-of-home hour targets from the given departure constants: the report and the largest
    constant"""
    model = model_with(region, tmp_path, ["departure", "all"], departure)
    path = tmp_path / "targets.yml"
    path.write_text(yaml.safe_dump({"out_of_home_hours": {"all": hours}}), encoding="utf-8")
    report = model.calibrate(path, max_iterations=100, tolerance=0.0)
    own = model._context.coefficients.out_of_home
    return report, max(np.abs(own["departure"][anchor]).max() for anchor in own["anchors"])


def test_listed_hours_that_add_to_1_leave_some_to_the_others(region, tmp_path):
    # no constant of the listed hours can empty hour 17, so they would rise together to the bound
    hours = {9: 0.1, 10: 0.2, 11: 0.2, 12: 0.2, 14: 0.2, 16: 0.1}
    report, largest = calibrate_hours(region, tmp_path, {12: 2.0, 17: 6.0}, hours)
    assert largest <= 9
    assert 0.9 < report["goal"].sum() < 0.975
    assert report["final"].sum() == pytest.approx(report["goal"].sum(), abs=0.01)
    np.testing.assert_allclose(report["final"], report["goal"], atol=0.005)


def test_a_rare_listed_hour_keeps_the_listed_total(region, tmp_path):
    departure = {10: -6.0, 12: 2.0, 13: 1.6, 17: 3.0}  # about half the tours leave in the listed hours at first
    report, largest = calibrate_hours(region, tmp_path, departure, {10: 0.4, 12: 0.3, 13: 0.3})
    assert report["initial"].sum() < 0.6
    assert report["final"].sum() > 0.9
    np.testing.assert_allclose(report["final"], report["goal"], atol=0.005)
    assert largest <= 9


def test_a_rarely_allowed_unlisted_mode_moves_no_other_constant(region, tmp_path):
    # about 1% of the tours can go by walk_transit, which starts with about 0.75%: holding it there moves no other
    allowed = {
        "car_driver": ["car_driver", "walk"],
        "bike": ["bike", "walk"],
        "walk_transit": ["walk_transit", "walk", "car_passenger"],
        "other": ["walk", "car_passenger"],
    }
    folder = shutil.copytree(region.parent, tmp_path / "model", ignore=shutil.ignore_patterns("output"))
    edit(folder / "coefficients" / "out_of_home.yml", ["mode", "allowed"], allowed)
    edit(folder / "coefficients" / "out_of_home.yml", ["mode", "constant", "walk_transit"], 4.0)
    model = DemandModel(folder / region.name)
    set_skims(model, SyntheticSupply(folder))
    modes = {"car_driver": 0.57, "car_passenger": 0.21, "walk": 0.16, "bike": 0.06}
    path = tmp_path / "targets.yml"
    path.write_text(yaml.safe_dump({"out_of_home_mode_shares": {"all": modes}}), encoding="utf-8")
    before = model._context.coefficients.out_of_home["constant"].copy()
    report = model.calibrate(path, max_iterations=40, tolerance=0.0)
    np.testing.assert_allclose(model._context.coefficients.out_of_home["constant"], before, atol=0.5)
    np.testing.assert_allclose(report["final"], report["goal"].fillna(report["target"]), atol=0.01)


def test_rarely_open_unlisted_hours_move_no_other_constant(region, tmp_path):
    # every hour that a tour can leave in but 4 to 6, which 2% of the tours can
    hours = {7: 0.01, 8: 0.02, 9: 0.04, 10: 0.08, 11: 0.08, 12: 0.28, 13: 0.228, 14: 0.1, 15: 0.06, 16: 0.04, 17: 0.03}
    hours |= {18: 0.01, 19: 0.005, 20: 0.003, 21: 0.002, 22: 0.002, 23: 0.004, 0: 0.002, 1: 0.002, 2: 0.002}
    model = DemandModel(shutil.copytree(region.parent, tmp_path / "model") / region.name)
    set_skims(model, SyntheticSupply(region.parent))
    path = tmp_path / "targets.yml"
    path.write_text(yaml.safe_dump({"out_of_home_hours": {"all": hours}}), encoding="utf-8")
    departure = model._context.coefficients.out_of_home["departure"]["work"]
    before = departure.copy()
    report = model.calibrate(path, max_iterations=40, tolerance=0.0)
    common = range(9, 16)  # the hours of enough tours for their constants to be settled
    np.testing.assert_allclose([departure[h] for h in common], [before[h] for h in common], atol=0.75)
    np.testing.assert_allclose(report["final"], report["goal"].fillna(report["target"]), atol=0.012)


@pytest.mark.parametrize(
    ("targets", "match"),
    [
        ({"out_of_home_rates": {"shopping": 0.1}}, "unknown purpose 'shopping'"),
        ({"out_of_home_purposes": {"work": {"escort": 0.1}}}, "gives the purpose no weight"),
        ({"out_of_home_distances": {"all": 2.0, "work": 3.0}}, "would fight each other"),
        ({"trip_distances": {"out_of_home": "no", "work": 3.0}}, "out_of_home: expected one of counted, left_out"),
        ({"out_of_home_rates": {"work": {"by": "car_sufficiency", "values": {0: 0.1}}}}, "expected a number"),
        ({"out_of_home_mode_shares": {"all": {"pnr": 0.1}}}, "has no such mode"),
    ],
)
def test_mistakes_of_out_of_home_targets_are_errors(demand_model, tmp_path, targets, match):
    path = tmp_path / "targets.yml"
    path.write_text(yaml.safe_dump(targets), encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        demand_model.calibrate(path)
