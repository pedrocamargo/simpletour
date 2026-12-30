import shutil

import numpy as np
import pytest
import yaml
from region import SyntheticSupply, set_skims, write_survey

from simpletour import DemandModel, estimation
from simpletour._data.settings import load_coefficients, load_settings
from simpletour._steps import logsums, measures

MEASURES = {
    "jobs_car": {"column": "emp_service", "minutes": 8, "mode": "car", "period": "am2"},
    "jobs_transit": {"column": "emp_service", "minutes": 30, "mode": "transit"},
    "jobs_walk": {"column": "emp_service", "minutes": 15, "mode": "walk"},
    "shops": {"logsum": "shopping", "car_sufficiency": 0},
}


def add(folder, file, keys, value):
    path = folder / "coefficients" / file if file != "settings.yml" else folder / file
    data = yaml.safe_load(path.read_text())
    node = data
    for key in keys[:-1]:
        node = node.setdefault(key, {})
    node[keys[-1]] = value
    path.write_text(yaml.safe_dump(data, sort_keys=False))


@pytest.fixture
def folder(region, tmp_path):
    folder = shutil.copytree(region.parent, tmp_path / "region")
    add(folder, "settings.yml", ["accessibility"], MEASURES)
    return folder


def model_of(folder):
    model = DemandModel(folder / "settings.yml")
    set_skims(model, SyntheticSupply(folder))
    model._prepare()
    return model


def test_measures_are_sums_within_minutes_and_logsums(folder):
    model = model_of(folder)
    ctx, skims = model._context, model.skims
    jobs = ctx.landuse.column("emp_service")
    am2 = skims.periods.index("am2")
    car = measures.zone_column(ctx, "jobs_car")
    assert car == pytest.approx((skims._road[am2, 0] <= 8) @ jobs) and 0 < car.min() < car.max()
    ivt, wait, walk, boardings = skims._transit[skims._transit_period_of[ctx.settings._reference_index]]
    within = (boardings > 0) & (ivt + wait + walk <= 30)
    assert measures.zone_column(ctx, "jobs_transit") == pytest.approx(within @ jobs)
    speed = ctx.settings._los_params[1]
    assert measures.zone_column(ctx, "jobs_walk") == pytest.approx((skims._active[0] <= 15 * speed / 60) @ jobs)
    shopping = ctx.settings.purposes.index("shopping")
    assert np.array_equal(measures.zone_column(ctx, "shops"), logsums.accessibility(ctx, shopping)[:, 0])


@pytest.mark.parametrize(
    ("file", "keys", "value", "error"),
    [
        ("settings.yml", ["accessibility", "shops", "logsum"], "work", "without a usual location"),
        ("settings.yml", ["accessibility", "jobs_car", "column"], "nothing", "no numeric column 'nothing'"),
        ("settings.yml", ["accessibility", "density"], MEASURES["jobs_car"], "has a column of this name"),
        ("settings.yml", ["accessibility", "jobs_walk", "period"], "am2", "have no periods"),
        ("settings.yml", ["accessibility", "jobs_car", "minutes"], 0, "must be positive"),
        ("car_ownership.yml", ["zone_columns", "shops"], {"form": "log", "value": [0.0] * 4}, "may be negative"),
        ("tour_destination.yml", ["all", "zone_columns", "shops"], 0.1, "unknown numeric land-use column"),
    ],
)
def test_measure_errors(folder, file, keys, value, error):
    add(folder, file, keys, value)
    with pytest.raises(ValueError, match=error):
        settings = load_settings(folder / "settings.yml")
        load_coefficients(settings, model_of(folder)._context.landuse)


def test_logsum_measures_are_renewed_after_a_departure_choice(folder):
    model = model_of(folder)
    model.run_long_term()
    measured = model._context.measures
    first = measured["shops"]
    model.choose_tours()
    model.choose_departure_and_mode()
    model.choose_stops()
    assert measured["shops"] is first
    model.choose_tours()
    assert measured["shops"] is not first


def test_measures_change_choices_and_estimate(folder, tmp_path):
    base = model_of(folder)
    base.run()
    add(folder, "car_ownership.yml", ["zone_columns", "jobs_car"], {"form": "log", "value": [0.0, 0.3, 0.6, 0.9]})
    add(folder, "car_ownership.yml", ["zone_columns", "shops"], [0.0, 0.1, 0.2, 0.3])
    add(folder, "work_location.yml", ["work_from_home", "zone_columns", "jobs_transit"], -0.002)
    add(folder, "tour_frequency.yml", ["all", "zone_columns", "shops"], 0.3)
    add(folder, "tour_destination.yml", ["all", "zone_columns", "jobs_walk"], 0.001)
    add(folder, "stops.yml", ["frequency", "all", "zone_columns", "jobs_car"], [0.0, 0.001, 0.001, 0.002])
    model = model_of(folder)
    model.run()
    assert model.households.cars.sum() > base.households.cars.sum()
    assert model.persons.works_from_home.sum() < base.persons.works_from_home.sum()
    assert len(model.tours) != len(base.tours)

    pytest.importorskip("biogeme")
    survey = estimation.Survey(model, *write_survey(model, tmp_path))
    model.run_long_term()
    for data in (
        estimation.car_ownership(survey),
        estimation.work_from_home(survey),
        estimation.tour_frequency(survey, "shopping"),
        estimation.tour_destination(survey, "shopping"),
    ):
        assert estimation.check_likelihood(data) < 1e-4
    data = estimation.car_ownership(survey)
    assert data.values["zone_columns.jobs_car.value[3]"] == 0.9 and data.values["zone_columns.shops[3]"] == 0.3
    assert "work_from_home.zone_columns.jobs_transit" in estimation.work_from_home(survey).values
