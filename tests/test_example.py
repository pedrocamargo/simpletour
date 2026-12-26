"""The example model that ships with the package."""

import sqlite3
from contextlib import closing

import pytest
import yaml

from simpletour import DemandModel
from simpletour.examples import create_example, create_medium_city


def test_project_periods_are_those_of_the_settings(tmp_path):
    folder = create_example(tmp_path)
    settings = yaml.safe_load((folder / "demand_model/settings.yml").read_text(encoding="utf-8"))
    names, starts = zip(*((period["name"], period["start"]) for period in settings["periods"]), strict=True)
    ends = [*starts[1:], settings["day_start"] + 24]
    expected = [(1, 0, 86400, "Default time period, whole day")]
    for period_id, (name, start, end) in enumerate(zip(names, starts, ends, strict=True), 2):
        expected.append((period_id, start * 3600, end * 3600, f"{name} ({start}:00 to {end % 24}:00)"))
    with closing(sqlite3.connect(folder / "project_database.sqlite")) as connection:
        columns = "period_id, period_start, period_end, period_description"
        assert connection.execute(f"SELECT {columns} FROM periods ORDER BY period_id").fetchall() == expected


def test_the_model_declares_its_four_modes(tmp_path):
    model = DemandModel(create_example(tmp_path) / "demand_model" / "settings.yml")
    assert model.modes.code.to_dict() == {"car_driver": 1, "car_passenger": 2, "walk": 6, "bike": 7}


def test_the_run_module_needs_a_capacity_factor_for_every_period(tmp_path, monkeypatch):
    folder = create_example(tmp_path)
    monkeypatch.syspath_prepend(str(folder))
    from run.simpletour_aequilibrae import check_capacity_factors  # ty: ignore

    model = DemandModel(folder / "demand_model" / "settings.yml")
    assignment = yaml.safe_load((folder / "demand_model/assignment.yml").read_text(encoding="utf-8"))
    factors = assignment["road"]["capacity_factors"]
    check_capacity_factors(factors, model.settings)
    del factors["night"]
    with pytest.raises(ValueError, match=r"no factor for the periods \['night'\]"):
        check_capacity_factors(factors, model.settings)


def test_the_medium_city_runs_on_its_own_skims(tmp_path):
    settings = create_medium_city(tmp_path)
    model = DemandModel(settings)
    model.skims.load(settings.parent / "skims")
    model.run()
    modes = set(model.trips["mode"].unique())
    assert {"bus", "light_rail", "rail", "park_and_ride", "ebike"} <= modes
