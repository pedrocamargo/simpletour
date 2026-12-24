"""The example model that ships with the package."""

import sqlite3
from contextlib import closing

import yaml

from simpletour.examples import create_example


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
