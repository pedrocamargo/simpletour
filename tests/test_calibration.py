import shutil
from dataclasses import fields, replace
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml
from region import FILES, SyntheticSupply, set_skims
from test_settings import edit

from simpletour import DemandModel, _calibration
from simpletour import _terms as terms
from simpletour._data.containers import OutOfHomeTours, Tours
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
TRIPS = {
    "trip_mode_shares": {
        "all": {"bike": 0.08},
        "work": {"car_driver": 0.55, "walk_transit": 0.2, "walk": 0.12},
        "shopping": {"walk_transit": 0.12, "walk": 0.1},
    },
    "trip_departure_hours": {
        "work": {7: 0.17, 8: 0.22, 16: 0.1, 17: 0.22},
        "shopping": {11: 0.08, 12: 0.1, 13: 0.09},
    },
    "trip_distances": {"social": 3.2, "work": 3.0},
}
# The modes of the design's medium city on one transit group, with walk and the e-bike under the root: three transit
# modes, the three station-access modes and nests three levels deep
MEDIUM_CITY = yaml.safe_load("""
modes:
  car_driver: {kind: car_driver, nest: car, assignment: car}
  car_passenger: {kind: car_passenger, nest: car}
  bus: {kind: transit, code: 11, nest: transit, assignment: transit}
  light_rail: {kind: transit, code: 12, nest: rail_based, assignment: transit}
  rail: {kind: transit, code: 13, nest: rail_based, assignment: transit}
  park_and_ride: {kind: park_and_ride, nest: rail_access, candidates: 3, assignment: transit, access_assignment: car}
  kiss_and_ride: {kind: kiss_and_ride, nest: rail_access, candidates: 3, assignment: transit, access_assignment: car}
  bike_and_ride: {kind: bike_and_ride, nest: rail_access, candidates: 3, assignment: transit, access_assignment: bike}
  walk: {kind: walk, nest: root}
  bike: {kind: bike, nest: active, assignment: bike}
  ebike: {kind: bike, code: 14, nest: root, speed_kmh: 22.0, max_km: 30.0, assignment: bike}
nests:
  car: {}
  transit: {}
  rail_based: {parent: transit, code: 3}
  rail_access: {parent: rail_based, code: 4}
  active: {}
""")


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
    for name in ("tour_frequency", "tour_destination", "work_location", "school_location", "car_ownership", "stops"):
        assert getattr(written, name) == getattr(ctx.coefficients, name), name
    for name in ("asc", "out_hour", "out_hour_pt", "ret_hour", "ret_hour_pt"):
        np.testing.assert_allclose(
            getattr(written.departure_mode, name), getattr(ctx.coefficients.departure_mode, name), rtol=1e-12
        )
    files = (tmp_path / "coefficients").glob("*.yml")
    assert demand_model.coefficients == {file.stem: yaml.safe_load(file.read_text(encoding="utf-8")) for file in files}


# A model of a copy of the region that allows `most` stops on a leg
def with_stops_per_leg(region, tmp_path, most: int) -> DemandModel:
    folder = shutil.copytree(region.parent, tmp_path / "region")
    edit(folder / "coefficients" / "stops.yml", ["max_per_leg"], most)
    model = DemandModel(folder / region.name)
    set_skims(model, SyntheticSupply(folder))
    return model


def test_the_stops_per_leg_are_calibrated_with_the_stop_rates(region, tmp_path):
    model = with_stops_per_leg(region, tmp_path, 3)
    targets = {
        "stop_rates": {"shopping": {"outbound": 0.3, "return": 0.4}},
        "stops_per_leg": {"work": {0: 0.6, 1: 0.25, 2: 0.1, 3: 0.05}, "shopping": {2: 0.25, 3: 0.1}},
    }
    path = tmp_path / "targets.yml"
    path.write_text(yaml.safe_dump(targets), encoding="utf-8")
    report = model.calibrate(path, max_iterations=20, tolerance=0.02)
    assert (report["final"] / report["target"] - 1).abs().max() <= 0.02, report

    model.write_coefficients(tmp_path / "coefficients")
    ctx = model._context
    written = load_coefficients(replace(ctx.settings, coefficients_folder=tmp_path / "coefficients"), ctx.landuse)
    assert written.stops == ctx.coefficients.stops

    model.run()
    tours, trips = model.tours, model.trips
    stops = [c for c in tours if c.startswith("stop_") and c.endswith("zone_id")]
    assert len(stops) == 6
    between = [*stops, "out_station_id", "ret_station_id"]
    home = trips["tour_id"].isin(tours["tour_id"])  # without the out-of-home tours' trips
    assert home.sum() == 2 * len(tours) + int((tours[between] >= 0).sum().sum())

    path.write_text(yaml.safe_dump(targets | {"stop_rates": {"work": {"outbound": 0.3}}}), encoding="utf-8")
    with pytest.raises(ValueError, match="of the same quantity"):
        model.calibrate(path)


def test_number_lists_longer_than_max_per_leg_are_read_and_kept(region, tmp_path):
    folder = shutil.copytree(region.parent, tmp_path / "region", ignore=shutil.ignore_patterns("output"))
    edit(folder / "coefficients" / "stops.yml", ["max_per_leg"], 2)
    edit(folder / "coefficients" / "stops.yml", ["number"], {"all": {"constant": [0.0, -1.0, -9.0]}})
    model = DemandModel(folder / region.name)
    ctx = model._context
    assert ctx.coefficients.stops["number"]["work"]["constant"] == [0.0, -1.0]
    ctx.coefficients.stops["number"]["work"]["constant"][1] = -0.5
    model.write_coefficients(tmp_path / "coefficients")
    assert model.coefficients["stops"]["number"]["work"]["constant"] == [0.0, -0.5, -9.0]

    edit(folder / "coefficients" / "stops.yml", ["max_per_leg"], 1)
    set_skims(model := DemandModel(folder / region.name), SyntheticSupply(folder))
    path = tmp_path / "targets.yml"
    path.write_text(yaml.safe_dump({"stops_per_leg": {"work": {1: 0.3}}}), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown number of stops 1"):
        model.calibrate(path)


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
    demand_model.skims._road[:, terms.ROAD_FIELDS.index("distance")] *= 4
    path = tmp_path / "targets.yml"
    path.write_text(yaml.safe_dump({"tour_distances": {"social": 3.2}}), encoding="utf-8")
    report = demand_model.calibrate(path, max_iterations=10, tolerance=0.02)
    assert report["final"].item() == pytest.approx(3.2, rel=0.02), report


def test_distance_and_time_terms_of_every_form_and_segment_are_scaled_and_written(region, tmp_path):
    folder = shutil.copytree(region.parent, tmp_path / "region", ignore=shutil.ignore_patterns("output"))
    path = folder / "coefficients" / "tour_destination.yml"
    spline = {"form": "spline", "knots": [2.0, 10.0], "values": [-0.5, -0.1, 0.0]}
    segments = {"by": "car_sufficiency", "values": {0: {"distance": spline, "time": -0.02}, 2: {"time": -0.01}}}
    edit(path, ["all", "segments"], segments)  # of every purpose, written where one changes
    edit(path, ["social", "distance"], spline)
    edit(path, ["social", "time"], {"form": "log", "value": -0.3})
    edit(folder / "coefficients" / "work_location.yml", ["commute", "time"], -0.04)
    model = DemandModel(folder / region.name)
    ctx = model._context
    before = model.coefficients
    targets = pd.DataFrame({"measure": "tour_distances", "purpose": ["work", "education", "social"], "category": "all"})
    targets["target"] = 2.0
    # half the mean distance wanted, at a full step: every coefficient doubles
    _calibration._adjust(ctx, targets, {}, targets["target"].to_numpy(), np.full(3, 4.0), np.ones(3), {})

    model.write_coefficients(tmp_path / "coefficients")
    written = load_coefficients(replace(ctx.settings, coefficients_folder=tmp_path / "coefficients"), ctx.landuse)
    for name in ("tour_destination", "work_location", "school_location"):
        assert getattr(written, name) == getattr(ctx.coefficients, name), name
    social = written.tour_destination["social"]
    assert social["distance"]["values"] == pytest.approx([-1.0, -0.2, 0.0])
    assert social["time"]["value"] == pytest.approx(-0.6)
    assert social["segments"]["values"][0]["distance"]["values"] == pytest.approx([-1.0, -0.2, 0.0])
    assert social["segments"]["values"][2]["time"]["value"] == pytest.approx(-0.02)
    assert written.work_location["commute"]["time"]["value"] == pytest.approx(-0.08)
    assert written.tour_destination["shopping"]["segments"]["values"][2]["time"]["value"] == -0.01
    primary = model.coefficients["school_location"]["levels"]["primary"]  # as a file of linear and log terms only
    assert primary == before["school_location"]["levels"]["primary"] | {"distance": {"linear": -0.7, "log": -1.2}}


def test_shares_are_rescaled_when_no_other_mode_is_available(region, tmp_path):
    shares = {"car_driver": 0.5, "car_passenger": 0.2, "walk": 0.1, "bike": 0.1}  # add up to 0.9
    folder = shutil.copytree(region.parent, tmp_path / "no_transit", ignore=shutil.ignore_patterns("output"))
    data = yaml.safe_load((folder / region.name).read_text())  # the region with those four modes only
    data |= {"modes": {name: data["modes"][name] for name in shares}, "nests": {"car": {}, "active": {}}}
    (folder / region.name).write_text(yaml.safe_dump(data, sort_keys=False))
    file = folder / "coefficients" / "departure_mode.yml"
    data = yaml.safe_load(file.read_text())
    del data["nesting"]["all"]["nest_scale"]["transit"]
    for constants in data["constants"].values():
        for mode in set(constants) - set(shares):
            del constants[mode]
    file.write_text(yaml.safe_dump(data, sort_keys=False))
    model = DemandModel(folder / region.name)
    set_skims(model, SyntheticSupply(folder))
    path = tmp_path / "targets.yml"
    path.write_text(yaml.safe_dump({"mode_shares": {"shopping": shares}}), encoding="utf-8")
    report = model.calibrate(path)
    np.testing.assert_allclose(report["final"], report["target"] / 0.9, rtol=0.01)


def test_mode_shares_of_any_tree(region, tmp_path):
    folder = shutil.copytree(region.parent, tmp_path / "tree", ignore=shutil.ignore_patterns("output"))
    data = yaml.safe_load((folder / region.name).read_text())
    (folder / region.name).write_text(yaml.safe_dump(data | MEDIUM_CITY, sort_keys=False))
    file = folder / "coefficients" / "departure_mode.yml"
    data = yaml.safe_load(file.read_text())
    scales = {"car": 0.8, "transit": 0.8, "rail_based": 0.7, "rail_access": 0.6, "active": 0.8}
    data["nesting"]["all"]["nest_scale"] = scales
    del data["constants"]  # of the region's modes
    file.write_text(yaml.safe_dump(data, sort_keys=False))
    centroids = pd.read_csv(folder / "centroids.csv").rename(columns={"pnr": "park_and_ride", "knr": "kiss_and_ride"})
    centroids["capacity"] *= 100  # lots that don't fill, whose prices would hold park-and-ride below its target
    centroids.assign(bike_and_ride=1).to_csv(folder / "centroids.csv", index=False)
    model = DemandModel(folder / region.name)
    set_skims(model, SyntheticSupply(folder))

    work = {"car_driver": 0.5, "bus": 0.08, "light_rail": 0.05, "rail": 0.06, "park_and_ride": 0.04}
    work |= {"kiss_and_ride": 0.02, "bike_and_ride": 0.01, "walk": 0.05, "bike": 0.04, "ebike": 0.03}
    path = tmp_path / "targets.yml"
    targets = {"work": work, "education": {"bus": 0.2, "rail": 0.1, "walk": 0.2}}
    path.write_text(yaml.safe_dump({"mode_shares": targets}), encoding="utf-8")
    report = model.calibrate(path)
    assert (report["final"] / report["target"] - 1).abs().max() <= 0.01, report

    model.write_coefficients(tmp_path / "coefficients")  # the constants by the names of the modes
    ctx = model._context
    written = load_coefficients(replace(ctx.settings, coefficients_folder=tmp_path / "coefficients"), ctx.landuse)
    np.testing.assert_allclose(written.departure_mode.asc, ctx.coefficients.departure_mode.asc, rtol=1e-12)


def test_the_new_targets(region, tmp_path):
    folder = shutil.copytree(region.parent, tmp_path / "hybrid", ignore=shutil.ignore_patterns("output"))
    file = folder / "coefficients" / "work_location.yml"
    data = yaml.safe_load(file.read_text())
    data["work_from_home"]["hybrid"] = {"some_days": data["work_from_home"] | {"commute_probability": 0.6}}
    file.write_text(yaml.safe_dump(data, sort_keys=False))
    model = DemandModel(folder / region.name)
    set_skims(model, SyntheticSupply(folder))

    path = tmp_path / "targets.yml"
    targets = {
        "mode_shares": {"all": {"bike": 0.08, "walk_transit": 0.12}, "work": {"car_driver": 0.6}},
        "work_from_home": {"worked_at_home": 0.15},
        "tour_durations": {"work": {8: 0.2, 9: 0.3}, "education": {7: 0.3}},
    }
    path.write_text(yaml.safe_dump(targets), encoding="utf-8")
    report = model.calibrate(path, max_iterations=20)
    assert (report["final"] / report["target"] - 1).abs().max() <= 0.01, report

    model.write_coefficients(tmp_path / "coefficients")
    ctx = model._context
    written = load_coefficients(replace(ctx.settings, coefficients_folder=tmp_path / "coefficients"), ctx.landuse)
    assert written.work_location == ctx.coefficients.work_location
    for name in ("asc", "duration", "duration_pt"):
        np.testing.assert_allclose(
            getattr(written.departure_mode, name), getattr(ctx.coefficients.departure_mode, name), rtol=1e-12
        )


@pytest.mark.parametrize("given", [False, True], ids=["new_table", "given_table"])
def test_calibration_to_the_hours_of_a_mode(region, tmp_path, given):
    folder = shutil.copytree(region.parent, tmp_path / "region", ignore=shutil.ignore_patterns("output"))
    if given:  # with a shift that calibration doesn't move
        (folder / "coefficients" / "modes.csv").write_text("purpose,mode,term,hour,value\nwork,walk,duration,9,0.2\n")
        edit(folder / "coefficients" / "departure_mode.yml", ["mode_departure"], "modes.csv")
    model = DemandModel(folder / region.name)
    set_skims(model, SyntheticSupply(folder))
    path = tmp_path / "targets.yml"
    targets = {
        "mode_departure_hours": {"work": {"car_driver": {7: 0.4, 8: 0.3}, "walk_transit": {8: 0.5}}},
        "mode_return_hours": {"work": {"car_driver": {17: 0.45}}},
        "mode_shares": {"work": {"car_driver": 0.55}},
    }
    path.write_text(yaml.safe_dump(targets), encoding="utf-8")
    report = model.calibrate(path, max_iterations=20)
    assert (report["final"] / report["target"] - 1).abs().max() <= 0.01, report
    assert set(report["purpose"]) == {"work", "work.car_driver", "work.walk_transit"}

    model.write_coefficients(tmp_path / "coefficients")
    ctx = model._context
    written = load_coefficients(replace(ctx.settings, coefficients_folder=tmp_path / "coefficients"), ctx.landuse)
    for name in ("asc", "out_hour_mode", "ret_hour_mode", "duration_mode"):
        np.testing.assert_allclose(
            getattr(written.departure_mode, name), getattr(ctx.coefficients.departure_mode, name), rtol=1e-12
        )
    table = pd.read_csv(tmp_path / "coefficients" / ("modes.csv" if given else "mode_departure.csv"))
    assert (table["mode"] == "walk").sum() == given
    assert (ctx.coefficients.departure_mode.out_hour_mode[0, 0] != 0).sum() == 2  # the two targeted hours of the car


def test_hours_of_a_mode_take_their_level_from_those_of_the_purpose(demand_model, tmp_path):
    out, ret = {6: 0.1, 7: 0.25, 8: 0.4, 9: 0.15}, {15: 0.1, 16: 0.35, 17: 0.3, 18: 0.15}
    targets = {
        "departure_hours": {"work": out},
        "return_hours": {"work": ret},
        "mode_departure_hours": {"work": {"car_driver": out}},  # most of the tours
        "mode_return_hours": {"work": {"car_driver": ret}},
    }
    path = tmp_path / "targets.yml"
    path.write_text(yaml.safe_dump(targets), encoding="utf-8")
    report = demand_model.calibrate(path)
    assert (report["final"] / report["target"] - 1).abs().max() <= 0.01, report


def test_the_hours_of_a_purpose_are_met_over_those_of_every_mode(demand_model, tmp_path):
    modes = dict.fromkeys(demand_model.settings._mode_table.names, {7: 0.36})
    targets = {"departure_hours": {"work": {7: 0.3}}, "mode_departure_hours": {"work": modes}}
    path = tmp_path / "targets.yml"
    path.write_text(yaml.safe_dump(targets), encoding="utf-8")
    report = demand_model.calibrate(path)
    assert report["final"].iloc[0] == pytest.approx(0.3, rel=0.01), report


def test_a_mode_under_all_and_under_a_purpose_is_an_error(demand_model, tmp_path):
    path = tmp_path / "targets.yml"
    path.write_text(yaml.safe_dump({"mode_shares": {"all": {"bike": 0.1}, "work": {"bike": 0.2}}}), encoding="utf-8")
    with pytest.raises(ValueError, match="bike: under `all` and under a purpose"):
        demand_model.calibrate(path)


@pytest.mark.parametrize(
    ("text", "where"),
    [
        ("mode_shares:", "mode_shares"),
        ("mode_shares: {work: }", "mode_shares.work"),
        ("mode_departure_hours: {work: }", "mode_departure_hours.work"),
    ],
)
def test_an_empty_section_of_targets_is_an_error(demand_model, tmp_path, text, where):
    path = tmp_path / "targets.yml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=f"targets.yml: {where}: no targets"):
        demand_model.calibrate(path)


def test_calibration_to_trips(demand_model, tmp_path):
    path = tmp_path / "targets.yml"
    path.write_text(yaml.safe_dump(TRIPS), encoding="utf-8")
    report = demand_model.calibrate(path, max_iterations=20)
    assert (report["final"] / report["target"] - 1).abs().max() <= 0.01, report

    # The model values are those of the trips table: mode and hour shares to the difference between the expected and the
    # simulated tours, and a leg through a lot or station, which is one trip here, has two rows there
    trips, names = demand_model.trips, demand_model._context.settings.purposes
    values = report.set_index(["measure", "purpose", "category"])["final"]
    of = {purpose: trips[trips["purpose"] == purpose] for purpose in names}
    assert (of["work"]["mode"] == "walk").mean() == pytest.approx(values["trip_mode_shares", "work", "walk"], abs=0.02)
    assert (trips["mode"] == "bike").mean() == pytest.approx(values["trip_mode_shares", "all", "bike"], abs=0.01)
    assert (of["work"]["hour"] == 17).mean() == pytest.approx(values["trip_departure_hours", "work", 17], abs=0.02)
    ctx = demand_model._context
    road_km = ctx.skims._road[ctx.settings._reference_index, terms.ROAD_FIELDS.index("distance")]
    direct = (ctx.tours.out_station < 0) & (ctx.tours.ret_station < 0)
    social = (ctx.trips.purpose == names.index("social")) & direct[ctx.trips.tour_index]
    km = road_km[ctx.trips.origin[social], ctx.trips.destination[social]]
    assert km.mean() == pytest.approx(values["trip_distances", "social", "all"], rel=0.02)


def test_trips_are_counted_by_the_purpose_of_their_destination():
    work, shopping, escort = range(3)
    tours = Tours.empty(3)
    tours.purpose[:] = work, work, shopping
    tours.stop_out_purpose[:] = escort, -1, shopping
    tours.stop_ret_purpose[:] = shopping, -1, escort
    settings = SimpleNamespace(purposes=("work", "shopping", "escort"))
    ctx: Any = SimpleNamespace(tours=tours, settings=settings, out_of_home=OutOfHomeTours.empty(0))
    # by tour purpose, the trips to work, shopping and escort: at a primary destination, and at a stop
    primary, stops = _calibration._dest_purpose_trips(ctx, "left_out")
    np.testing.assert_array_equal(primary, [[2, 0, 0], [0, 1, 0], [0, 0, 0]])
    np.testing.assert_array_equal(stops, [[0, 1, 1], [0, 1, 1], [0, 0, 0]])
    # and with the trips home, of the stop of the return leg or else the primary destination
    primary, stops = _calibration._dest_purpose_trips(ctx, "place_left")
    np.testing.assert_array_equal(primary, [[3, 0, 0], [0, 1, 0], [0, 0, 0]])
    np.testing.assert_array_equal(stops, [[0, 2, 1], [0, 1, 2], [0, 0, 0]])
    # every stop of a leg counts, and the trip home of the first tour leaves its third stop on the way back
    tours.allow_stops(3)
    tours.stops(0)[1][0][:] = shopping, -1, -1
    tours.stops(1)[1][0][:] = work, -1, -1
    tours.stops(1)[2][0][:] = escort, -1, -1
    primary, stops = _calibration._dest_purpose_trips(ctx, "place_left")
    np.testing.assert_array_equal(primary, [[3, 0, 0], [0, 1, 0], [0, 0, 0]])
    np.testing.assert_array_equal(stops, [[1, 2, 3], [0, 1, 2], [0, 0, 0]])


@pytest.mark.parametrize(("home_trips", "most"), [("place_left", 1), ("left_out", 1), ("place_left", 3)])
def test_calibration_to_the_purposes_of_trip_destinations(region, tmp_path, home_trips, most):
    demand_model = with_stops_per_leg(region, tmp_path, most)
    shares = {"all": {"social": 0.15}, "work": {"escort": 0.1, "shopping": 0.06}, "social": {"shopping": 0.1}}
    if home_trips == "left_out":
        shares["home_trips"] = home_trips  # place_left is the default
    path = tmp_path / "targets.yml"
    targets = {"trip_dest_purpose_shares": shares, "stop_rates": {"work": {"outbound": 0.22}}}
    path.write_text(yaml.safe_dump(targets), encoding="utf-8")
    report = demand_model.calibrate(path, max_iterations=20)
    assert (report["final"] / report["target"] - 1).abs().max() <= 0.01, report

    trips = demand_model.trips.sort_values(["tour_id", "trip_id"])
    # a leg through a station is one trip
    trips = trips[trips["destination_id"].isin(demand_model._context.landuse.zone_ids)]
    purpose = trips["dest_purpose"].astype(str)
    if home_trips == "place_left":
        purpose = purpose.where(purpose != "home", purpose.groupby(trips["tour_id"]).shift())
    else:
        trips, purpose = trips[purpose != "home"], purpose[purpose != "home"]
    values = report.set_index(["measure", "purpose", "category"])["final"]
    assert (purpose == "social").mean() == pytest.approx(values["trip_dest_purpose_shares", "all", "social"])
    work = purpose[trips["purpose"] == "work"]
    assert (work == "escort").mean() == pytest.approx(values["trip_dest_purpose_shares", "work", "escort"])

    demand_model.write_coefficients(tmp_path / "coefficients")
    ctx = demand_model._context
    written = load_coefficients(replace(ctx.settings, coefficients_folder=tmp_path / "coefficients"), ctx.landuse)
    assert written.stops == ctx.coefficients.stops


def test_written_stop_purpose_weights_keep_the_purposes_left_out(region, tmp_path):
    folder = shutil.copytree(region.parent, tmp_path / "model")
    data = yaml.safe_load((folder / region.name).read_text(encoding="utf-8"))
    del data["purposes"]["escort"]
    (folder / region.name).write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    model = DemandModel(folder / region.name)
    set_skims(model, SyntheticSupply(folder))
    path = tmp_path / "targets.yml"
    path.write_text(yaml.safe_dump({"trip_dest_purpose_shares": {"work": {"shopping": 0.08}}}), encoding="utf-8")
    model.calibrate(path, max_iterations=2)
    model.write_coefficients(tmp_path / "coefficients")

    ctx = model._context
    written = load_coefficients(replace(ctx.settings, coefficients_folder=tmp_path / "coefficients"), ctx.landuse)
    assert written.stops == ctx.coefficients.stops
    before, after = (
        yaml.safe_load((folder_ / "stops.yml").read_text(encoding="utf-8"))["purpose"]["work"]
        for folder_ in (ctx.settings.coefficients_folder, tmp_path / "coefficients")
    )
    for leg, weights in before.items():
        assert after[leg] != weights and after[leg].keys() == weights.keys()
        kept = sum(w for p, w in weights.items() if p != "escort")
        assert after[leg]["escort"] == pytest.approx(weights["escort"] / kept)


@pytest.mark.parametrize(
    ("shares", "message"),
    [
        ({"all": {"holiday": 0.1}}, "unknown purpose 'holiday'"),
        ({"holiday": {"social": 0.1}}, "unknown purpose 'holiday'"),
        ({"all": {"work": 0.1}}, "stops of any tour no work weight"),
        ({"all": {"social": 0.1}, "work": {"social": 0.1}}, "all.social: also under a tour purpose"),
        ({"home_trips": "home", "all": {"social": 0.1}}, "home_trips: expected one of place_left, left_out"),
        ({"home_trips": "left_out"}, "trip_dest_purpose_shares: no targets"),
    ],
)
def test_destination_purpose_targets_that_are_refused(demand_model, tmp_path, shares, message):
    path = tmp_path / "targets.yml"
    path.write_text(yaml.safe_dump({"trip_dest_purpose_shares": shares}), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        demand_model.calibrate(path)


@pytest.mark.parametrize(
    ("targets", "message"),
    [
        (
            {"mode_shares": {"work": {"walk": 0.1}}, "trip_mode_shares": {"work": {"bike": 0.1}}},
            "trip_mode_shares.work and mode_shares.work",
        ),
        (
            {"return_hours": {"work": {17: 0.5}}, "trip_departure_hours": {"work": {8: 0.2}}},
            "trip_departure_hours.work and return_hours.work",
        ),
        (
            {"tour_distances": {"social": 3.0}, "trip_distances": {"social": 3.0}},
            "trip_distances.social and tour_distances.social",
        ),
        (
            {"mode_shares": {"all": {"bike": 0.1}}, "trip_mode_shares": {"work": {"bike": 0.2}}},
            "bike: under `all` and under a purpose",
        ),
    ],
)
def test_a_quantity_by_tours_and_by_trips_is_an_error(demand_model, tmp_path, targets, message):
    path = tmp_path / "targets.yml"
    path.write_text(yaml.safe_dump(targets), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        demand_model.calibrate(path)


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
    base.save_state(tmp_path / "state.npz")
    base.skims.save(tmp_path / "skims")

    model = DemandModel(region)
    model.skims.load(tmp_path / "skims")
    model.load_state(tmp_path / "state.npz")
    report = model.calibrate(FILES / "calibration_targets.yml")
    error = report[["initial", "final"]].div(report["target"], axis=0).sub(1).abs()
    assert error["final"].mean() < 0.2 * error["initial"].mean()


def _with_districts(region, tmp_path):
    """A model of the region whose land use has three districts from west to east, and the persons living in each"""
    folder = shutil.copytree(region.parent, tmp_path / "districts", ignore=shutil.ignore_patterns("output"))
    land = pd.read_parquet(folder / "landuse.parquet")
    land["district"] = np.digitize(land["x"], np.quantile(land["x"], [1 / 3, 2 / 3])) + 1
    land.to_parquet(folder / "landuse.parquet", index=False)
    households = pd.read_parquet(folder / "households.parquet")
    home = households.set_index("household_id").home_zone_id.map(land.set_index("zone_id").district)
    persons = pd.read_parquet(folder / "persons.parquet").household_id.map(home).value_counts()
    model = DemandModel(folder / region.name)
    set_skims(model, SyntheticSupply(folder))
    return model, persons


def test_tour_rates_by_home_district(region, tmp_path):
    model, persons = _with_districts(region, tmp_path)
    every, some = {1: 0.45, 2: 0.3, 3: 0.36}, {1: 0.25, 2: 0.16}
    overall = sum(persons[d] * rate for d, rate in every.items()) / persons.sum()
    targets = {
        # with every district, which leaves the level to `all`; and with one district left to make up `all`
        "shopping": {"all": float(overall), "districts": {"column": "district", "rates": every}},
        "social": {"all": 0.2, "districts": {"column": "district", "rates": some}},
        # one person type doesn't set the level, so the districts take it
        "personal_business": {"retired": 0.6, "districts": {"column": "district", "rates": {1: 0.2, 2: 0.12, 3: 0.15}}},
    }
    path = tmp_path / "targets.yml"
    path.write_text(yaml.safe_dump({"tour_rates": targets}), encoding="utf-8")
    report = model.calibrate(path, max_iterations=20, tolerance=0.02)
    assert (report["final"] / report["target"] - 1).abs().max() <= 0.02, report
    assert "district=3" in set(report["category"])

    model.write_coefficients(tmp_path / "coefficients")
    ctx = model._context
    written = load_coefficients(replace(ctx.settings, coefficients_folder=tmp_path / "coefficients"), ctx.landuse)
    assert written.tour_frequency == ctx.coefficients.tour_frequency
    shopping, social = (written.tour_frequency[p]["zone_columns"]["district"] for p in ("shopping", "social"))
    mean = sum(persons[d] * shopping["values"][d] for d in every) / persons.sum()
    assert mean == pytest.approx(0, abs=1e-9)
    assert list(social["values"]) == [1, 2]


@pytest.mark.parametrize(
    ("districts", "message"),
    [
        ({"column": "county", "rates": {1: 0.4}}, "land use has no numeric column 'county'"),
        ({"column": "district", "rates": {9: 0.4}}, "no household lives in a zone with district 9"),
    ],
    ids=["column", "district"],
)
def test_unknown_districts_are_refused(region, tmp_path, districts, message):
    model, _ = _with_districts(region, tmp_path)
    path = tmp_path / "targets.yml"
    path.write_text(yaml.safe_dump({"tour_rates": {"shopping": {"districts": districts}}}), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        model.calibrate(path)


def _with_groups(region, tmp_path, income_bands=(40_000, 80_000)):
    """A model of the region with districts, income bands, distance terms by segment in one form or the other, and
    departure shifts by car sufficiency"""
    folder = shutil.copytree(region.parent, tmp_path / "groups", ignore=shutil.ignore_patterns("output"))
    land = pd.read_parquet(folder / "landuse.parquet")
    land["district"] = np.digitize(land["x"], np.quantile(land["x"], [1 / 3, 2 / 3])) + 1
    land.to_parquet(folder / "landuse.parquet", index=False)
    edit(folder / region.name, ["districts"], "district")
    edit(folder / region.name, ["population", "income_bands"], list(income_bands))
    files = folder / "coefficients"
    by = {"linear": -0.08, "log": -0.35, "by": "car_sufficiency", "values": {0: {"log": -0.7}}}
    edit(files / "tour_destination.yml", ["social", "distance"], by)
    segments = {"by": "car_sufficiency", "values": {0: {"distance": {"linear": -0.1, "log": -0.5}}}}
    edit(files / "tour_destination.yml", ["personal_business", "segments"], segments)
    (files / "segment.csv").write_text("purpose,segment,term,hour,value\nwork,1,duration,9,0.2\n")
    edit(files / "departure_mode.yml", ["segment_departure"], {"by": "car_sufficiency", "file": "segment.csv"})
    model = DemandModel(folder / region.name)
    set_skims(model, SyntheticSupply(folder))
    return model


def _calibrate_and_write(model, tmp_path, targets, tolerance):
    """Calibrate to targets that the model is off, and check that what is written loads as the model has it"""
    path = tmp_path / "targets.yml"
    path.write_text(yaml.safe_dump(targets), encoding="utf-8")
    report = model.calibrate(path, max_iterations=20, tolerance=tolerance)
    error = report[["initial", "final"]].div(report["target"], axis=0).sub(1).abs()
    assert (error["final"] <= tolerance).all() and error["initial"].max() > 0.2, report

    model.write_coefficients(tmp_path / "coefficients")
    ctx = model._context
    written = load_coefficients(replace(ctx.settings, coefficients_folder=tmp_path / "coefficients"), ctx.landuse)
    for name in ("tour_frequency", "tour_destination", "work_location", "school_location", "car_ownership", "stops"):
        assert getattr(written, name) == getattr(ctx.coefficients, name), name
    for field in fields(written.departure_mode):
        value, expected = (
            getattr(written.departure_mode, field.name),
            getattr(ctx.coefficients.departure_mode, field.name),
        )
        if isinstance(expected, np.ndarray):
            np.testing.assert_allclose(value, expected, rtol=1e-12, err_msg=field.name)
        else:
            assert value == expected, field.name
    return report


def test_distances_and_same_district_shares_by_segment(region, tmp_path):
    model = _with_groups(region, tmp_path)
    targets = {
        "tour_distances": {
            "shopping": {"all": 3.2, "by": "income_band", "values": {1: 2.7, 3: 3.6}},
            "social": {"by": "car_sufficiency", "values": {0: 2.6, 2: 3.8}},
            "personal_business": {"by": "income_band", "values": {1: 3.0, 3: 3.6}},
            "work": {"all": 3.6, "by": "person_type", "values": {"full_time_worker": 3.8, "part_time_worker": 3.0}},
        },
        "trip_distances": {"education": {"by": "sex", "values": {0: 2.4, 1: 3.0}}},
        "same_district_shares": {"work": {"by": "person_type", "values": {"part_time_worker": 0.65}}},
    }
    _calibrate_and_write(model, tmp_path, targets, tolerance=0.03)

    files = model.coefficients["tour_destination"]
    shopping = files["shopping"]["segments"]  # created from the entry's terms
    assert shopping["by"] == "income_band" and list(shopping["values"]) == [1, 3]
    assert files["social"]["distance"]["by"] == "car_sufficiency"  # a code added to the `by` term
    assert list(files["social"]["distance"]["values"]) == [0, 2]
    # an entry with segments by another `by` gets terms by the targets' in them and in its own
    business = files["personal_business"]
    assert business["distance"]["by"] == business["segments"]["values"][0]["distance"]["by"] == "income_band"
    worker = model.coefficients["work_location"]["commute"]["segments"]["values"]["part_time_worker"]
    assert set(worker) == {"distance", "same_district"}


def test_hour_targets_by_segment_move_its_shifts(region, tmp_path):
    model = _with_groups(region, tmp_path)
    before = model._context.coefficients.departure_mode.out_hour.copy()
    targets = {
        "departure_hours": {
            "work": {"all": {8: 0.4}, "by": "car_sufficiency", "values": {0: {7: 0.45}, 2: {7: 0.2}}},
            "shopping": {"by": "car_sufficiency", "values": {0: {12: 0.3}, 1: {12: 0.2}, 2: {12: 0.1}}},
        },
        "return_hours": {"work": {"by": "car_sufficiency", "values": {0: {17: 0.3}}}},
        "trip_departure_hours": {"education": {"by": "car_sufficiency", "values": {2: {7: 0.3}}}},
        "tour_durations": {"social": {"by": "car_sufficiency", "values": {1: {3: 0.5}}}},
    }
    _calibrate_and_write(model, tmp_path, targets, tolerance=0.01)

    departure = model._context.coefficients.departure_mode
    names = model.settings.purposes
    np.testing.assert_array_equal(departure.out_hour[names.index("shopping")], before[names.index("shopping")])
    assert np.count_nonzero(departure.out_hour_seg[names.index("shopping")][1:]) == 3
    table = pd.read_csv(tmp_path / "coefficients" / "segment.csv")
    assert set(table["segment"]) == {0, 1, 2}


def test_rates_and_shares_by_population_column_and_district(region, tmp_path):
    model = _with_groups(region, tmp_path)
    targets = {
        "tour_rates": {
            "shopping": {"all": 0.3, "by": "sex", "values": {0: 0.36, 1: 0.24}},
            "social": {"by": "car_sufficiency", "values": {1: 0.3, 2: 0.15}},
            "personal_business": {"by": "income_band", "values": {1: 0.3, 3: 0.2}},
        },
        "car_ownership": {
            "all": {0: 0.05},
            "by": "income_band",
            "values": {1: {0: 0.12}, 3: {3: 0.35}},
            "districts": {"column": "district", "shares": {1: {2: 0.5}}},
        },
        "work_from_home": {
            "all": {"home": 0.1},
            "by": "sex",
            "values": {0: {"home": 0.07}, 1: {"home": 0.13}},
            "districts": {"column": "district", "shares": {1: {"home": 0.15}}},
        },
    }
    _calibrate_and_write(model, tmp_path, targets, tolerance=0.03)

    ctx = model._context
    frequency = ctx.coefficients.tour_frequency
    assert list(frequency["social"]["household_columns"]["car_sufficiency"]["values"]) == [1, 2]
    assert frequency["personal_business"]["household_columns"]["income"]["edges"] == [40_000, 80_000]
    # every person has a code with a target, so `all` sets the level and the codes the differences
    values = frequency["shopping"]["person_columns"]["sex"]["values"]
    persons = pd.Series(ctx.population.person_columns["sex"]).value_counts()
    assert sum(persons[code] * value for code, value in values.items()) == pytest.approx(0, abs=1e-6)


def test_a_car_ownership_code_shares_the_target_of_every_household(region, tmp_path):
    model = _with_groups(region, tmp_path)
    # households of one person have a target for one car alone, and so are part of that of no car
    targets = {"car_ownership": {"all": {0: 0.1}, "by": "hh_size", "values": {1: {1: 0.33}}}}
    _calibrate_and_write(model, tmp_path, targets, tolerance=0.02)
    ctx = model._context
    assert np.mean(ctx.cars[ctx.population.hh_columns["hh_size"] == 1] == 0) > 0.1


def test_codes_under_all_leave_the_level_to_the_targets_by_purpose(region, tmp_path):
    model = _with_groups(region, tmp_path)
    purposes = model.settings.purposes

    def targets(share):
        """car_driver by purpose and by income band, `share` giving each from its purpose in the report"""
        bands = {band: {"car_driver": share(f"all.income_band={band}")} for band in (1, 2, 3)}
        by_purpose = {name: {"car_driver": share(name)} for name in purposes}
        return {"mode_shares": by_purpose | {"all": {"by": "income_band", "values": bands}}}

    path = tmp_path / "targets.yml"
    path.write_text(yaml.safe_dump(targets(lambda _: 0.5)), encoding="utf-8")
    initial = model.calibrate(path, max_iterations=0).set_index("purpose")["initial"]

    # targets 1.25 times the model's shares, which agree with each other: a step of both would overshoot
    path.write_text(yaml.safe_dump(targets(lambda name: float(min(1.25 * initial[name], 0.95)))), encoding="utf-8")
    report = _with_groups(region, tmp_path / "again").calibrate(path, max_iterations=1)
    error = report[["initial", "final"]].div(report["target"], axis=0).sub(1).abs().max()
    assert error["final"] < 0.6 * error["initial"], report


def test_a_code_without_households_is_refused(region, tmp_path):
    model = _with_groups(region, tmp_path, income_bands=(40_000, 1e9))
    path = tmp_path / "targets.yml"
    targets = {"car_ownership": {"by": "income_band", "values": {3: {0: 0.1}}}}
    path.write_text(yaml.safe_dump(targets), encoding="utf-8")
    with pytest.raises(ValueError, match="no household has income_band 3"):
        model.calibrate(path)


def test_mode_shares_by_car_sufficiency_income_band_and_column(region, tmp_path):
    model = _with_groups(region, tmp_path)
    constants = model._context.coefficients.departure_mode.asc.copy()
    targets = {
        "mode_shares": {
            "work": {"by": "car_sufficiency", "values": {2: {"car_driver": 0.65, "bike": 0.06}}},
            "all": {"by": "income_band", "values": {1: {"walk": 0.2}, 3: {"walk": 0.06}}},
        },
        "trip_mode_shares": {"shopping": {"by": "car_sufficiency", "values": {1: {"bike": 0.1}}}},
    }
    _calibrate_and_write(model, tmp_path, targets, tolerance=0.01)

    ctx = model._context
    moved = np.argwhere(ctx.coefficients.departure_mode.asc != constants)  # purpose, car sufficiency, mode
    modes, purposes = list(ctx.settings._mode_table.names), ctx.settings.purposes
    expected = [("work", 2, "car_driver"), ("work", 2, "bike"), ("shopping", 1, "bike")]
    assert sorted(map(tuple, moved)) == sorted((purposes.index(p), s, modes.index(m)) for p, s, m in expected)
    assert model.coefficients["departure_mode"]["person_columns"]["walk"]["income"]["form"] == "bands"

    path = tmp_path / "column.yml"
    shares = {"by": "sex", "values": {0: {"bike": 0.11}, 1: {"bike": 0.05}}}
    path.write_text(yaml.safe_dump({"mode_shares": {"all": shares}}), encoding="utf-8")
    report = model.calibrate(path, max_iterations=20)
    assert (report["final"] / report["target"] - 1).abs().max() <= 0.01, report
    assert list(model.coefficients["departure_mode"]["person_columns"]["bike"]["sex"]["values"]) == [0, 1]


@pytest.mark.parametrize(
    ("targets", "message"),
    [
        ({"departure_hours": {"work": {"by": "income_band", "values": {1: {8: 0.4}}}}}, "segment_departure"),
        ({"departure_hours": {"work": {"by": "car_sufficiency", "values": {3: {8: 0.4}}}}}, "no car_sufficiency 3"),
        ({"tour_distances": {"social": {"by": "person_type", "values": {"alien": 3.0}}}}, "no person_type 'alien'"),
        ({"tour_distances": {"social": {"by": "income_band", "values": {4: 3.0}}}}, "no income_band 4"),
        ({"tour_distances": {"social": {"by": "nope", "values": {1: 3.0}}}}, "no integer column 'nope'"),
        ({"tour_rates": {"social": {"by": "sex", "values": {2: 0.3}}}}, "no sex 2"),
        ({"tour_distances": {"work": {"by": "person_type", "values": {"retired": 3.0}}}}, "no tour has person_type"),
        ({"car_ownership": {"by": "car_sufficiency", "values": {0: {0: 0.1}}}}, "cars are not chosen before"),
        ({"mode_shares": {"work": {"by": "sex", "values": {0: {"walk": 0.1}}}}}, "give sex under all"),
        (
            {
                "tour_distances": {"work": {"by": "sex", "values": {0: 3.0}}},
                "same_district_shares": {"work": {"by": "income_band", "values": {1: 0.5}}},
            },
            "one `by` of segments",
        ),
    ],
)
def test_unknown_segments_and_codes_are_refused(region, tmp_path, targets, message):
    model = _with_groups(region, tmp_path)
    path = tmp_path / "targets.yml"
    path.write_text(yaml.safe_dump(targets), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        model.calibrate(path)
