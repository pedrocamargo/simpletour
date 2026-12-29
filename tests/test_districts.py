"""The district terms of the location choices: `same_district` and `district_pairs`."""

import shutil

import numpy as np
import pandas as pd
import pytest
import yaml
from region import SyntheticSupply, set_skims, write_survey
from test_settings import edit

from simpletour import DemandModel, check_model, estimation
from simpletour._steps import destination


@pytest.fixture
def folder(region, tmp_path):
    """A copy of the region with four districts, the quarters of its zones"""
    folder = shutil.copytree(region.parent, tmp_path / "region", ignore=shutil.ignore_patterns("output"))
    land = pd.read_parquet(folder / "landuse.parquet")
    land["district"] = 1 + (land.x > land.x.median()) + 2 * (land.y > land.y.median())
    land.to_parquet(folder / "landuse.parquet", index=False)
    edit(folder / "settings.yml", ["districts"], "district")
    return folder


def load(folder) -> DemandModel:
    model = DemandModel(folder / "settings.yml")
    set_skims(model, SyntheticSupply(folder))
    return model


def test_district_terms_move_the_destinations(folder):
    model = load(folder)
    model._prepare()
    ctx = model._context
    purposes, population = ctx.settings.purposes, ctx.population
    social = purposes.index("social")
    n_zones, n = len(ctx.landuse.zone_ids), len(population.person_id)
    ctx.logsums = np.zeros((n_zones, 1, 5, n_zones), np.float32)
    ctx.logsum_purposes = (social,)
    ctx.segment = ctx.population.car_sufficiency(ctx.population.cars_synthetic)
    district = ctx.landuse.column("district")
    origin = district[population.home_zone[population.household_index]]
    entry = ctx.coefficients.tour_destination["social"]

    def chosen(same=0.0, pairs=(), segments=None):
        entry["same_district"], entry["district_pairs"] = same, pairs
        entry["segments"] = segments or {"by": None, "values": {}}
        zone = destination.run(ctx, np.arange(n), np.full(n, social, np.int8), np.ones(n, np.int8))
        return district[zone]

    base = chosen()
    assert np.mean(chosen(same=1.0) == origin) > np.mean(base == origin) + 0.05

    # a pair changes the choices of its origin district only, and only towards its destination district
    paired = chosen(pairs=((1, 2, 0.7), (1, 2, 0.8)))
    moved = paired != base
    assert moved.any() and (origin[moved] == 1).all() and (paired[moved] == 2).all()
    np.testing.assert_array_equal(paired, chosen(pairs=((1, 2, 1.5),)))

    without_car = ctx.segment[population.household_index] == 0
    segments = {"by": "car_sufficiency", "values": {0: {"same_district": 2.0}}}
    own = chosen(segments=segments)
    np.testing.assert_array_equal(own[~without_car], base[~without_car])
    np.testing.assert_array_equal(own[without_car], chosen(same=2.0)[without_car])


def test_calibration_reaches_same_district_shares(folder, tmp_path):
    files = folder / "coefficients"
    edit(files / "tour_destination.yml", ["social", "district_pairs"], [{"from": 1, "to": 2, "value": 0.3}])
    segments = {"by": "car_sufficiency", "values": {0: {"same_district": 0.5}}}
    edit(files / "tour_destination.yml", ["social", "segments"], segments)
    model = load(folder)
    path = tmp_path / "targets.yml"
    targets = {"same_district_shares": {"social": 0.7, "shopping": 0.3, "work": 0.45}}
    path.write_text(yaml.safe_dump(targets), encoding="utf-8")
    report = model.calibrate(path, max_iterations=20, tolerance=0.02)
    assert (report["final"] / report["target"] - 1).abs().max() <= 0.02, report

    model.write_coefficients(tmp_path / "coefficients")
    before = model.coefficients
    social = before["tour_destination"]["social"]
    assert social["same_district"] != 0
    assert social["segments"]["values"][0]["same_district"] == pytest.approx(0.5 + social["same_district"])
    assert before["work_location"]["commute"]["same_district"] != 0
    model.load_coefficients(tmp_path / "coefficients")
    assert model.coefficients == before


def test_calibration_reaches_district_pair_shares(folder, tmp_path):
    files = folder / "coefficients"
    edit(files / "tour_destination.yml", ["social", "district_pairs"], [{"from": 1, "to": 2, "value": 0.3}])
    model = load(folder)
    path = tmp_path / "targets.yml"
    pairs = {
        "social": [{"from": 1, "to": 2, "value": 0.25}, {"from": 4, "to": 3, "value": 0.15}],
        "work": [{"from": 2, "to": 1, "value": 0.2}],
    }
    targets = {"district_pair_shares": pairs, "same_district_shares": {"social": 0.55}}
    path.write_text(yaml.safe_dump(targets), encoding="utf-8")
    report = model.calibrate(path, max_iterations=20, tolerance=0.03)
    print(report)
    assert (report["final"] / report["target"] - 1).abs().max() <= 0.03, report
    assert list(report["category"][:3]) == ["1->2", "4->3", "2->1"]

    model.write_coefficients(tmp_path / "coefficients")
    before = model.coefficients
    social = before["tour_destination"]["social"]["district_pairs"]
    assert [(pair["from"], pair["to"]) for pair in social] == [(1, 2), (4, 3)]
    assert social[0]["value"] != 0.3 and social[1]["value"] != 0
    commute = before["work_location"]["commute"]["district_pairs"]
    assert [(pair["from"], pair["to"]) for pair in commute] == [(2, 1)]
    model.load_coefficients(tmp_path / "coefficients")
    assert model.coefficients == before


@pytest.mark.parametrize(
    ("pairs", "message"),
    [
        ([{"from": 1, "to": 1, "value": 0.3}], "from 1 to 1: .* a same_district_shares target"),
        ([{"from": 1, "to": 9, "value": 0.3}], "from 1 to 9: no zone of district 9"),
        ([{"from": 1, "to": 2, "value": 0.3}] * 2, "given twice"),
        ([{"from": 1, "to": 2, "value": 0.7}, {"from": 1, "to": 3, "value": 0.3}], "district 1 leave none staying"),
    ],
)
def test_wrong_district_pair_shares_are_refused(folder, tmp_path, pairs, message):
    path = tmp_path / "targets.yml"
    path.write_text(yaml.safe_dump({"district_pair_shares": {"social": pairs}}), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load(folder).calibrate(path)


def test_same_district_share_beside_every_pair_is_refused(folder, tmp_path):
    pairs = [{"from": a, "to": b, "value": 0.1} for a in range(1, 5) for b in range(1, 5) if a != b]
    path = tmp_path / "targets.yml"
    targets = {"district_pair_shares": {"social": pairs}, "same_district_shares": {"social": 0.7}}
    path.write_text(yaml.safe_dump(targets), encoding="utf-8")
    with pytest.raises(ValueError, match="the pairs name every other district"):
        load(folder).calibrate(path)


def test_district_terms_are_checked(folder):
    path = folder / "coefficients" / "tour_destination.yml"
    edit(path, ["social", "same_district"], 4.0)
    warnings = check_model(folder / "settings.yml").set_index("key").message
    assert "home district" in warnings["social.same_district"]

    edit(path, ["social", "district_pairs"], [{"from": 1, "to": 2, "value": -4.0}])
    assert "from district 1" in check_model(folder / "settings.yml").set_index("key").message["social.district_pairs"]

    edit(path, ["social", "district_pairs"], [{"from": 1, "to": 9, "value": 0.3}])
    with pytest.raises(ValueError, match=r"social.district_pairs: no zone of district 9"):
        DemandModel(folder / "settings.yml")

    settings = folder / "settings.yml"
    edit(settings, ["districts"], "lga")
    with pytest.raises(ValueError, match="settings.yml: districts: land use has no numeric column 'lga'"):
        DemandModel(settings)
    data = yaml.safe_load(settings.read_text())
    del data["districts"]
    settings.write_text(yaml.safe_dump(data, sort_keys=False))
    with pytest.raises(ValueError, match="social: same_district and district_pairs need districts in settings.yml"):
        DemandModel(settings)


def test_same_district_shares_need_districts(region, tmp_path):
    model = load(region.parent)
    path = tmp_path / "targets.yml"
    path.write_text("same_district_shares: {social: 0.4}", encoding="utf-8")
    with pytest.raises(ValueError, match="same_district_shares.social: needs districts"):
        model.calibrate(path)


def test_estimation_recovers_same_district(folder, tmp_path):
    pytest.importorskip("biogeme")
    path = folder / "coefficients" / "tour_destination.yml"
    edit(path, ["shopping", "same_district"], 0.8)
    edit(path, ["shopping", "district_pairs"], [{"from": 1, "to": 2, "value": 0.5}])
    edit(path, ["shopping", "segments"], {"by": "car_sufficiency", "values": {0: {"same_district": 1.6}}})
    model = load(folder)
    model.run()
    model._context.stations.shadow_price[:] = 0  # the run chose its destinations at these lot prices
    survey = estimation.Survey(model, *write_survey(model, tmp_path, n_households=10_000))

    data = estimation.tour_destination(survey, "shopping", alternatives=20)
    assert estimation.check_likelihood(data) < 1e-4
    spec = estimation.Spec(data)
    spec.free("shopping.same_district", "shopping.segments.0.same_district")
    result = estimation.estimate(data, spec)
    for place, truth in (("shopping.same_district", 0.8), ("shopping.segments.0.same_district", 1.6)):
        estimate = result.estimates.loc[place]
        assert abs(estimate["value"] - truth) <= 3 * estimate["robust_std_err"], result.estimates
    result.write(tmp_path / "estimated")
    entry = model.coefficients["tour_destination"]["shopping"]
    assert entry["same_district"] == pytest.approx(result.values["shopping.same_district"], 1e-5)
    own = entry["segments"]["values"][0]["same_district"]
    assert own == pytest.approx(result.values["shopping.segments.0.same_district"], 1e-5)
