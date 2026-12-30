"""The `distance` terms of `departure_mode.yml`: forms of the road km of each leg, by mode."""

import shutil

import numpy as np
import pytest
import yaml
from region import SyntheticSupply, four_periods, set_skims, write_survey
from test_settings import edit

from simpletour import DemandModel, _forms, estimation
from simpletour._data.settings import load_coefficients
from simpletour._steps.departure_mode import distance_terms

WALK = {"form": "spline", "knots": [1], "values": [0.0, -1.2]}
TRANSIT = {"form": "bands", "edges": [2, 4], "values": [0.0, 0.4, 0.8]}


def model_with(region, folder, distance, estimating=False) -> DemandModel:
    folder = shutil.copytree(region.parent, folder, ignore=shutil.ignore_patterns("output"))
    if estimating:
        four_periods(folder / region.name)
    if distance:
        edit(folder / "coefficients" / "departure_mode.yml", ["distance"], distance)
    model = DemandModel(folder / region.name)
    set_skims(model, SyntheticSupply(folder))
    return model


def road_km(model):
    ctx = model._context
    return ctx.skims._road[ctx.settings._reference_index, 1]


def shares_beyond(model, mode, km):
    """The mode's share of the tours shorter and longer than `km`"""
    tours = model._context.tours
    far = road_km(model)[tours.origin, tours.destination] > km
    of_mode = tours.mode == model.settings._mode_table.names.index(mode)
    return of_mode[~far].mean(), of_mode[far].mean()


def test_distance_terms_shift_the_shares_by_distance(region, tmp_path):
    plain = model_with(region, tmp_path / "plain", None)
    formed = model_with(region, tmp_path / "formed", {"walk": WALK, "walk_transit": TRANSIT})
    plain.run()
    formed.run()
    for mode, km, sign in (("walk", 1.5, -1), ("walk_transit", 3.0, 1)):
        (_, before), (_, after) = shares_beyond(plain, mode, km), shares_beyond(formed, mode, km)
        assert sign * (after - before) > 0.3 * before, mode

    # one pair of zones, there and back
    ctx = formed._context
    km, m = road_km(formed), formed.settings._mode_table.names.index("walk")
    o, d = 3, 40
    added = -1.2 * (max(km[o, d] - 1, 0) + max(km[d, o] - 1, 0))
    assert distance_terms(ctx)[m][o, d] == pytest.approx(added, rel=1e-6)


@pytest.mark.parametrize(
    ("distance", "message"),
    [
        ({"walk": {"form": "categories", "values": {1: 0.5}}}, r"distance\.walk: unknown form 'categories'"),
        ({"hovercraft": -0.1}, "hovercraft"),
    ],
)
def test_wrong_distance_terms_are_refused(region, tmp_path, distance, message):
    with pytest.raises(ValueError, match=message):
        model_with(region, tmp_path / "model", distance)


def test_estimation_recovers_a_spline_of_distance(region, tmp_path):
    pytest.importorskip("biogeme")
    model = model_with(region, tmp_path / "model", {"walk": WALK, "walk_transit": TRANSIT}, estimating=True)
    model.run()
    survey = estimation.Survey(model, *write_survey(model, tmp_path, n_households=2_500))
    path = model.settings.coefficients_folder / "departure_mode.yml"
    edit(path, ["distance", "walk", "values"], [0.0, 0.0])
    model.load_coefficients(path.parent)

    data = estimation.mode_choice(survey)
    assert estimation.check_likelihood(data) < 1e-4
    places = ["distance.walk.values.0", "distance.walk.values.1", "distance.walk_transit.values.2"]
    spec = estimation.Spec(data)
    spec.free(*places, start=0.0)
    spec.free("constants.all.walk", "constants.all.walk_transit")
    result = estimation.estimate(data, spec)
    assert result.converged
    estimates = result.estimates.loc[places]
    errors = (estimates["value"] - [0.0, -1.2, 0.8]) / estimates["robust_std_err"]
    assert (errors.abs() < 3).all(), errors

    result.write(tmp_path / "estimated")
    distance = model._context.coefficients.departure_mode.distance
    assert distance["walk"]["knots"] == [1.0]
    np.testing.assert_allclose(distance["walk"]["values"], [result.values[p] for p in places[:2]], rtol=1e-5)


def test_calibration_to_the_trip_lengths_of_modes(region, tmp_path):
    model = model_with(region, tmp_path / "model", {"walk_transit": TRANSIT})
    targets = {
        "mode_shares": {"work": {"walk": 0.12, "walk_transit": 0.2}},
        "mode_trip_distances": {"walk": 1.1, "walk_transit": 4.1, "bike": 2.0},
    }
    path = tmp_path / "targets.yml"
    path.write_text(yaml.safe_dump(targets), encoding="utf-8")
    report = model.calibrate(path, max_iterations=30, tolerance=0.02)
    error = report[["initial", "final"]].div(report["target"], axis=0).sub(1).abs()
    assert (error["final"] <= 0.02).all(), report

    model.write_coefficients(tmp_path / "calibrated")
    ctx = model._context
    settings = ctx.settings.__class__(**vars(ctx.settings) | {"coefficients_folder": tmp_path / "calibrated"})
    written = load_coefficients(settings, ctx.landuse).departure_mode
    distance = ctx.coefficients.departure_mode.distance
    assert {mode: term["form"] for mode, term in distance.items()} == {
        "walk_transit": "bands",
        "walk": "linear",
        "bike": "linear",
    }
    assert {m: _forms.plain(t) for m, t in written.distance.items()} == {
        m: _forms.plain(t) for m, t in distance.items()
    }
    np.testing.assert_allclose(written.asc, ctx.coefficients.departure_mode.asc, rtol=1e-12)


def test_calibration_refuses_a_term_that_takes_no_slope(region, tmp_path):
    model = model_with(region, tmp_path / "model", {"walk": {"form": "log", "value": -1.0}})
    path = tmp_path / "targets.yml"
    path.write_text(yaml.safe_dump({"mode_trip_distances": {"walk": 1.1}}), encoding="utf-8")
    with pytest.raises(ValueError, match="needs linear, linear_log, spline or bands"):
        model.calibrate(path)


@pytest.mark.parametrize("measure", ["tour_distances", "trip_distances"])
def test_trip_lengths_of_every_mode_and_of_a_purpose_are_refused(demand_model, tmp_path, measure):
    modes = demand_model.settings._mode_table.names
    targets = {"mode_trip_distances": dict.fromkeys(modes, 3.0), measure: {"work": 3.0}}
    path = tmp_path / "targets.yml"
    path.write_text(yaml.safe_dump(targets), encoding="utf-8")
    with pytest.raises(ValueError, match=f"of every mode and {measure}: .* would fight each other"):
        demand_model.calibrate(path)
