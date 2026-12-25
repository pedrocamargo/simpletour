import shutil

import numpy as np
import pandas as pd
import pytest
import yaml
from region import FILES, LANDUSE_COLUMNS

from simpletour import _terms as terms
from simpletour._data.landuse import LandUse
from simpletour._data.settings import load_coefficients, load_settings


@pytest.fixture
def folder(tmp_path):
    folder = shutil.copytree(FILES, tmp_path / "model")
    table = pd.DataFrame({"zone_id": [1, 2, 3]} | {name: [1.0, 2.0, 3.0] for name in LANDUSE_COLUMNS})
    table.to_parquet(folder / "landuse.parquet")
    return folder


def load(folder):
    settings = load_settings(folder / "settings.yml")
    return settings, load_coefficients(settings, LandUse.read(settings.landuse_path))


def edit(path, keys, value):
    data = yaml.safe_load(path.read_text())
    node = data
    for key in keys[:-1]:
        node = node[key]
    node[keys[-1]] = value
    path.write_text(yaml.safe_dump(data, sort_keys=False))


def test_paths_written_on_windows_read_everywhere(folder):
    (folder / "inputs").mkdir()
    (folder / "landuse.parquet").rename(folder / "inputs" / "landuse.parquet")
    edit(folder / "settings.yml", ["inputs", "landuse"], "inputs\\landuse.parquet")
    assert load_settings(folder / "settings.yml").landuse_path.is_file()


def test_long_term_decisions_need_both_files(folder):
    assert load_settings(folder / "settings.yml").long_term_paths is None
    edit(folder / "settings.yml", ["long_term_decisions"], {"households": "base/h.parquet"})
    with pytest.raises(ValueError, match="settings.yml: long_term_decisions: missing key 'persons'"):
        load_settings(folder / "settings.yml")
    edit(folder / "settings.yml", ["long_term_decisions", "persons"], "base\\p.parquet")
    paths = load_settings(folder / "settings.yml").long_term_paths
    assert paths == (folder.resolve() / "base/h.parquet", folder.resolve() / "base/p.parquet")


def test_periods_and_derived_arrays(folder):
    settings = load_settings(folder / "settings.yml")
    np.testing.assert_array_equal(settings.hour_period, np.repeat(np.arange(8), [3, 1, 1, 1, 6, 2, 2, 8]))
    assert len(settings.pairs) == 36
    assert settings.pairs[:9].tolist() == [[0, q] for q in range(8)] + [[1, 1]]
    assert settings.transit_period_of.tolist() == [3, 0, 0, 0, 1, 2, 2, 3]


def test_defaults_of_purposes_types_and_bands(folder):
    settings = load_settings(folder / "settings.yml")
    assert settings.usual_location == ("work", "school", None, None, None, None)
    assert settings.purposes[settings.accessibility_purpose] == "shopping"
    assert settings.person_types == terms.PERSON_TYPES
    assert settings.logsum_memory == 1.0 and settings.income_bands == ()


def test_bad_periods(folder):
    edit(folder / "settings.yml", ["periods", 2, "start"], 6)
    with pytest.raises(ValueError, match="settings.yml: periods"):
        load_settings(folder / "settings.yml")


def test_keys_that_dont_apply_are_optional(folder):
    data = yaml.safe_load((folder / "settings.yml").read_text())
    del data["transit_periods"], data["transit_access"], data["skims"]["fare"], data["inputs"]["centroids"]
    data["modes"] = ["car_driver", "walk"]
    for period in data["periods"]:
        del period["transit_period"]
    (folder / "settings.yml").write_text(yaml.safe_dump(data, sort_keys=False))
    settings = load_settings(folder / "settings.yml")
    assert settings.transit_periods == ("all",) and not settings.transit_period_of.any()


def test_fares_by_person_type(folder):
    path = folder / "settings.yml"
    settings = load_settings(path)
    assert settings.fares.tolist() == [[2.0, 0.5, 0.05]] and not settings.fare_class.any()

    student = {"base": 1.0, "per_km": 0.0}
    by_type = {"school_child": student, "retired": {"base": 0.5}, "driving_age_student": student, "preschool": {}}
    edit(path, ["skims", "fare", "person_type"], by_type)
    settings = load_settings(path)
    assert settings.fares.tolist() == [[2.0, 0.5, 0.05], [1.0, 0.5, 0.0], [0.5, 0.5, 0.05]]  # each distinct one once
    classes = dict(zip(terms.PERSON_TYPES, settings.fare_class.tolist(), strict=True))
    assert {name: c for name, c in classes.items() if c} == {"school_child": 1, "driving_age_student": 1, "retired": 2}
    edit(path, ["modes"], ["car_driver", "car_passenger", "walk", "bike"])
    assert load_settings(path).fares.shape == (1, 3)  # without transit the fares change nothing

    edit(path, ["skims", "fare", "person_type"], {"pensioner": student})
    with pytest.raises(ValueError, match="skims.fare.person_type: unknown person type 'pensioner'"):
        load_settings(path)


def test_fare_tables_by_person_type(folder):
    path = folder / "settings.yml"
    (folder / "fares.csv").write_text("from,to,fare\n1,1,2.5\n")
    edit(path, ["skims", "fare", "zones"], "fares.csv")
    same, own = {"zones": {1: {1: 2.5}}}, {"zones": {1: {1: 1.0}}}
    edit(path, ["skims", "fare", "person_type"], {"retired": same, "school_child": own, "preschool": {}})
    settings = load_settings(path)
    assert [table.fares for table in settings.fare_tables if table] == [{(1, 1): 2.5}, {(1, 1): 1.0}]
    assert settings.fare_class.tolist() == [name == "school_child" for name in terms.PERSON_TYPES]


def test_departure_mode_arrays(folder):
    edit(folder / "coefficients" / "departure_mode.yml", ["person_type_departure"], "shifts.csv")
    (folder / "coefficients" / "shifts.csv").write_text(
        "purpose,person_type,term,hour,value\nwork,retired,out_hour,4,1.5\n"
    )
    settings, coefficients = load(folder)
    dm = coefficients.departure_mode
    work, education, shopping = (settings.purposes.index(p) for p in ("work", "education", "shopping"))
    cost, parking = terms.MODE_TERMS.index("cost"), terms.MODE_TERMS.index("parking_share")
    assert dm.mode_terms.shape == (6, len(terms.MODE_TERMS))
    assert dm.mode_terms[[work, shopping]][:, [cost, parking]].tolist() == [[-0.18, 1.0], [-0.25, 0.5]]
    assert dm.asc.shape == (6, 3, 7)
    assert dm.asc[education, :, terms.WALK_TRANSIT].tolist() == [1.6, 0.8, 0.0]
    assert dm.asc[education, :, terms.BIKE].tolist() == [-0.4, -1.2, -1.8]
    np.testing.assert_allclose(dm.nest_scale[work], [0.8, 0.7, 0.8])
    assert dm.out_hour[work, 4] == 0.335 and dm.duration[shopping, 1] == 0.25
    retired = terms.PERSON_TYPES.index("retired")
    shift = dm.out_hour_pt - dm.out_hour[:, None, :]
    assert shift[work, retired, 4] == pytest.approx(1.5) and np.count_nonzero(shift) == 1
    np.testing.assert_array_equal(dm.ret_hour_pt, np.repeat(dm.ret_hour[:, None, :], 8, axis=1))


def test_sections_merge_one_level_deep(folder):
    edit(folder / "coefficients" / "tour_destination.yml", ["shopping", "distance"], {"linear": -0.12})
    _, coefficients = load(folder)
    destination = coefficients.tour_destination
    assert set(destination) == {"escort", "shopping", "personal_business", "social"}
    assert destination["shopping"]["distance"] == {"linear": -0.12, "log": -0.35}
    assert destination["escort"]["distance"] == {"linear": -0.25, "log": -0.4}
    assert destination["escort"]["logsum"] == 0.6
    frequency = coefficients.tour_frequency
    assert frequency["work"]["constant"] == [2.6, -3.5] and frequency["work"]["log_income"] == 0.05
    assert frequency["work"]["person_type"]["part_time_worker"] == -0.8
    assert frequency["work"]["person_type"]["retired"] == 0.0
    assert coefficients.detours["frequency"]["work"]["constant"] == [0.0, -2.2, -1.4, -3.2]
    assert coefficients.detours["frequency"]["work"]["duration"] == [0.0, 0.05, 0.05, 0.1]
    assert sum(coefficients.detours["purpose"]["work"]["outbound"].values()) == pytest.approx(1.0)


def test_disabled_purpose_is_ignored(folder):
    data = yaml.safe_load((folder / "settings.yml").read_text())
    del data["purposes"]["escort"]
    (folder / "settings.yml").write_text(yaml.safe_dump(data, sort_keys=False))
    _, coefficients = load(folder)
    assert "escort" not in coefficients.tour_destination
    assert coefficients.detours["purpose"]["work"]["outbound"]["shopping"] == pytest.approx(0.1 / 0.6)


def test_population_columns_are_checked_at_load(folder):
    households = {"household_id": [1, 2], "home_zone": [1, 2], "tenure": [1.0, np.nan]}
    persons = {"person_id": [1, 2], "household_id": [1, 2], "licence": [1, 0]}
    pd.DataFrame(households).to_parquet(folder / "households.parquet")
    pd.DataFrame(persons).to_parquet(folder / "persons.parquet")
    edit(folder / "coefficients" / "departure_mode.yml", ["person_columns"], {"walk": {"tenure": 1.0}})
    with pytest.raises(ValueError, match="households.parquet: column 'tenure', named in departure_mode.yml"):
        load(folder)


def test_complete_population_columns_load(folder):
    households = {"household_id": [1, 2], "home_zone": [1, 2]}
    pd.DataFrame(households).to_parquet(folder / "households.parquet")
    persons = {"person_id": [1, 2], "household_id": [1, 2], "licence": [1, 0]}
    pd.DataFrame(persons).to_parquet(folder / "persons.parquet")
    columns = {"walk": {"licence": 1.0, "hh_size": 1.0}}  # a person column, and one counted from the persons
    edit(folder / "coefficients" / "departure_mode.yml", ["person_columns"], columns)
    assert load(folder)[1].departure_mode.person_columns == columns
