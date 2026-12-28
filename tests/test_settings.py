import re
import shutil
import sqlite3
from contextlib import closing

import numpy as np
import pandas as pd
import pytest
import yaml
from region import BIKE, FILES, LANDUSE_COLUMNS, WALK_TRANSIT
from test_modes import MEDIUM_CITY

from simpletour import _forms
from simpletour import _terms as terms
from simpletour._data.centroids import Stations
from simpletour._data.landuse import LandUse
from simpletour._data.settings import PersonTypeRule, load_coefficients, load_settings, load_zone_fares

TWO_TYPES = {"names": ["adult", "child"], "rules": [{"type": "child", "max_age": 17}, {"type": "adult"}]}
# The departure_mode.yml entries of the medium city of test_modes
CITY_NESTING = {
    "all": {
        "nest_scale": {"car": 0.6, "transit": 0.8, "rail_based": 0.7, "rail_access": 0.6, "active": 0.9},
        "time_scale": 0.4,
        "lot_scale": 0.3,
    }
}
CITY_CONSTANTS = {"all": {"car_driver": [0.0] * 3, "bus": [1.0, -0.4, -1.2], "rail": [0.5, -0.2, -0.8]}}


@pytest.fixture
def folder(tmp_path):
    folder = shutil.copytree(FILES, tmp_path / "model")
    table = pd.DataFrame({"zone_id": [1, 2, 3]} | {name: [1.0, 2.0, 3.0] for name in LANDUSE_COLUMNS})
    table.to_parquet(folder / "landuse.parquet")
    return folder


def load(folder):
    settings = load_settings(folder / "settings.yml")
    return settings, load_coefficients(settings, LandUse.read(settings.landuse_sources))


def edit(path, keys, value):
    data = yaml.safe_load(path.read_text())
    node = data
    for key in keys[:-1]:
        node = node[key]
    node[keys[-1]] = value
    path.write_text(yaml.safe_dump(data, sort_keys=False))


def copy_purpose(folder, purpose, new):
    """Give `new` the entries of `purpose` in the coefficient sections that need an entry for every purpose"""
    for file, section in (("departure_mode.yml", "departure"), ("stops.yml", "purpose")):
        path = folder / "coefficients" / file
        edit(path, [section, new], yaml.safe_load(path.read_text())[section][purpose])


def rename_work(folder):
    """The model of the folder with work named job, still going to the usual work zone"""
    path = folder / "settings.yml"
    others = {name: entry for name, entry in yaml.safe_load(path.read_text())["purposes"].items() if name != "work"}
    edit(path, ["purposes"], {"job": {"max_tours": 2, "code": 7, "usual_location": "work"}} | others)
    copy_purpose(folder, "work", "job")


def test_paths_written_on_windows_read_everywhere(folder):
    (folder / "inputs").mkdir()
    (folder / "landuse.parquet").rename(folder / "inputs" / "landuse.parquet")
    edit(folder / "settings.yml", ["inputs", "landuse"], "inputs\\landuse.parquet")
    assert load_settings(folder / "settings.yml").landuse_sources[0].path.is_file()


def test_landuse_from_a_database_and_a_file(folder):
    table = pd.read_parquet(folder / "landuse.parquet")
    with sqlite3.connect(folder / "project_database.sqlite") as connection:
        table.drop(columns="households").to_sql("zones", connection, index=False)
    table[["zone_id", "households"]].to_csv(folder / "households.csv", index=False)
    sources = [{"database": "project_database.sqlite", "table": "zones"}, "households.csv"]
    edit(folder / "settings.yml", ["inputs", "landuse"], sources)
    joined = LandUse.read(load_settings(folder / "settings.yml").landuse_sources)
    edit(folder / "settings.yml", ["inputs", "landuse"], "landuse.parquet")
    alone = LandUse.read(load_settings(folder / "settings.yml").landuse_sources)
    assert joined.zone_ids.tolist() == alone.zone_ids.tolist()
    assert {name: values.tolist() for name, values in joined.columns.items()} == {
        name: values.tolist() for name, values in alone.columns.items()
    }
    edit(folder / "settings.yml", ["inputs", "landuse"], [{"database": "project_database.sqlite"}])
    with pytest.raises(ValueError, match="inputs.landuse: missing key 'table'"):
        load_settings(folder / "settings.yml")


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
    np.testing.assert_array_equal(settings._hour_period, np.repeat(np.arange(8), [3, 1, 1, 1, 6, 2, 2, 8]))
    assert len(settings._pairs) == 36
    assert settings._pairs[:9].tolist() == [[0, q] for q in range(8)] + [[1, 1]]
    assert settings._transit_period_of.tolist() == [3, 0, 0, 0, 1, 2, 2, 3]


def test_defaults_of_purposes_types_and_bands(folder):
    settings = load_settings(folder / "settings.yml")
    assert settings.usual_location == ("work", "school", None, None, None, None)
    assert settings.purposes[settings._accessibility_purpose] == "shopping"
    assert settings.person_types == terms.PERSON_TYPES and settings._person_type_column is None
    assert len(settings._person_type_rules) == 8 and settings._person_type_rules[4] == PersonTypeRule(2, student=3)
    assert settings.logsum_memory == 2.0 and settings.income_bands == () and settings._population_columns == {}

    edit(folder / "settings.yml", ["population", "school_levels"], ["primary", "secondary", "college"])
    rules = load_settings(folder / "settings.yml")._person_type_rules  # no level named tertiary: no university students
    assert [rule.person_type for rule in rules] == [7, 6, 5, 0, 1, 4, 3]


def test_a_seventh_purpose(folder):
    edit(folder / "settings.yml", ["purposes", "recreation"], {"max_tours": 2, "code": 7})
    copy_purpose(folder, "social", "recreation")
    edit(folder / "coefficients" / "tour_destination.yml", ["recreation"], {"size": {"households": 1.0}})
    settings, coefficients = load(folder)
    assert settings.purposes[-1] == "recreation" and settings._purpose_codes.tolist() == [1, 2, 3, 4, 5, 6, 7]
    assert settings.usual_location[-1] is None and coefficients.tour_destination["recreation"]["logsum"] == 0.6
    assert coefficients.departure_mode.mode_terms.shape[0] == 7
    assert coefficients.stops["purpose"]["recreation"]["outbound"]["social"] == pytest.approx(0.3)


def test_a_purpose_of_another_name_goes_to_the_usual_work_zone(folder):
    rename_work(folder)
    data = yaml.safe_load((folder / "settings.yml").read_text())
    del data["purposes"]["shopping"]
    (folder / "settings.yml").write_text(yaml.safe_dump(data, sort_keys=False))
    settings, coefficients = load(folder)
    assert settings.purposes[0] == "job" and settings.usual_location[:2] == ("work", "school")
    assert settings._purpose_codes.tolist() == [7, 2, 3, 5, 6] and settings._accessibility_purpose == -1
    assert "job" not in coefficients.tour_destination and coefficients.departure_mode.out_hour[0, 4] == 0.335


def test_person_types_of_the_model(folder):
    path = folder / "settings.yml"
    rules = [
        {"type": "child", "max_age": 17},
        {"type": "worker", "worker": 1},
        {"type": "student", "min_age": 18, "student": "tertiary"},
        {"type": "other"},
    ]
    edit(path, ["population", "person_types"], {"names": ["worker", "student", "child", "other"], "rules": rules})
    edit(path, ["skims", "fare", "person_type"], {"child": {"base": 1.0}, "retired": {"base": 0.5}})
    edit(folder / "coefficients" / "tour_frequency.yml", ["escort", "person_type", "child"], -3.0)
    settings, coefficients = load(folder)
    assert settings.person_types == ("worker", "student", "child", "other")
    expected = (PersonTypeRule(2, max_age=17), PersonTypeRule(0, worker=1), PersonTypeRule(1, 18, student=3))
    assert settings._person_type_rules == (*expected, PersonTypeRule(3))
    # retired, preschool and the other known types that the model doesn't have are checked and ignored
    assert settings._fares.tolist() == [[[2.0, 0.5, 0.05]], [[1.0, 0.5, 0.05]]]  # fare class, transit group
    assert settings._fare_class.tolist() == [0, 0, 1, 0]
    escort = coefficients.tour_frequency["escort"]["person_type"]
    assert escort == {"worker": 0.0, "student": 0.0, "child": -3.0, "other": 0.0}
    assert coefficients.departure_mode.out_hour_pt.shape == (6, 4, terms.HOURS)

    edit(folder / "coefficients" / "tour_frequency.yml", ["escort", "person_type", "pensioner"], 1.0)
    with pytest.raises(ValueError, match="tour_frequency.yml: escort.person_type: unknown key 'pensioner'"):
        load(folder)


def test_person_types_from_a_column(folder):
    edit(folder / "settings.yml", ["population", "person_types"], {"names": ["adult", "child"], "column": "kind"})
    settings = load_settings(folder / "settings.yml")
    assert settings.person_types == ("adult", "child") and settings._person_type_column == "kind"
    assert settings._person_type_rules == ()
    edit(folder / "settings.yml", ["population", "person_types"], {"column": "ptype"})  # as ActivitySim's ptype
    assert load_settings(folder / "settings.yml").person_types == terms.PERSON_TYPES


def test_income_bands_and_logsum_memory(folder):
    edit(folder / "settings.yml", ["population", "income_bands"], [52_000, 104_000])
    edit(folder / "settings.yml", ["logsum_memory"], 0.05)
    settings = load_settings(folder / "settings.yml")
    assert settings.income_bands == (52_000.0, 104_000.0) and settings.logsum_memory == 0.05


@pytest.mark.parametrize(
    ("keys", "value", "message"),
    [
        (["purposes", "recreation"], {"max_tours": 2}, "purposes.recreation: needs a code"),
        (["purposes", "recreation"], {"max_tours": 2, "code": 3}, "recreation.code: 3 is the code of escort"),
        (["purposes", "recreation"], {"max_tours": 2, "code": 10}, "recreation.code: must be between 1 and 9"),
        (["purposes", "escort"], {"max_tours": 2, "code": 7}, "escort.code: the code of escort is 3"),
        (["purposes", "education"], {"max_tours": 1, "usual_location": "work"}, "education has school"),
        (["purposes", "recreation"], {"max_tours": 1, "code": 7, "usual_location": "school"}, "of no other purpose"),
        (["purposes", "all"], {"max_tours": 1, "code": 7}, "a purpose is named with text other than all"),
        (["population", "person_types"], {"names": ["a", "a"], "column": "kind"}, "expected distinct names"),
        (["population", "person_types"], {"names": ["a"]}, "person_types: expected rules or a column, one of the two"),
        (["population", "person_types"], {"names": ["a"], "rules": [{"type": "b"}]}, "unknown person type 'b'"),
        (["population", "person_types"], TWO_TYPES | {"rules": TWO_TYPES["rules"][::-1]}, "every rule but the last"),
        (
            ["population", "person_types"],
            {"names": ["a"], "rules": [{"type": "a", "student": "college"}, {"type": "a"}]},
            r"rules\[0\].student: expected none or a school level",
        ),
        (["population", "income_bands"], [104_000, 52_000], "income_bands: expected at most two limits, in increasing"),
        (["population", "columns"], {"home_zone": "TAZ"}, "population.columns: unknown column 'home_zone'"),
        (["population", "columns"], {"PNUM": "n", "age": "n"}, "population.columns: expected the files' name of each"),
        (["logsum_memory"], -1.0, "logsum_memory: must not be negative"),
        (["modes"], ["car_driver", "walk"], "settings.yml: modes: expected a mapping"),  # not a list of names
    ],
)
def test_bad_settings(folder, keys, value, message):
    edit(folder / "settings.yml", keys, value)
    with pytest.raises(ValueError, match=message):
        load_settings(folder / "settings.yml")


def test_bad_periods(folder):
    edit(folder / "settings.yml", ["periods", 2, "start"], 6)
    with pytest.raises(ValueError, match="settings.yml: periods"):
        load_settings(folder / "settings.yml")


def test_keys_that_dont_apply_are_optional(folder):
    data = yaml.safe_load((folder / "settings.yml").read_text())
    del data["transit_periods"], data["nests"], data["skims"]["fare"], data["inputs"]["centroids"]
    data["modes"] = {"car_driver": {"kind": "car_driver", "nest": "root"}, "walk": {"kind": "walk", "nest": "root"}}
    for period in data["periods"]:
        del period["transit_period"]
    (folder / "settings.yml").write_text(yaml.safe_dump(data, sort_keys=False))
    settings = load_settings(folder / "settings.yml")
    assert settings.transit_periods == ("all",) and not settings._transit_period_of.any()


def test_fares_by_person_type(folder):
    path = folder / "settings.yml"
    settings = load_settings(path)
    assert settings._fares.tolist() == [[[2.0, 0.5, 0.05]]] and not settings._fare_class.any()

    student = {"base": 1.0, "per_km": 0.0}
    by_type = {"school_child": student, "retired": {"base": 0.5}, "driving_age_student": student, "preschool": {}}
    edit(path, ["skims", "fare", "person_type"], by_type)
    settings = load_settings(path)
    assert settings._fares.tolist() == [[[2.0, 0.5, 0.05]], [[1.0, 0.5, 0.0]], [[0.5, 0.5, 0.05]]]  # each one once
    classes = dict(zip(terms.PERSON_TYPES, settings._fare_class.tolist(), strict=True))
    assert {name: c for name, c in classes.items() if c} == {"school_child": 1, "driving_age_student": 1, "retired": 2}
    no_transit = ("car_driver", "car_passenger", "walk", "bike")
    edit(path, ["modes"], {mode: {"kind": mode, "nest": "root"} for mode in no_transit})
    edit(path, ["nests"], {})
    assert load_settings(path)._fares.shape == (1, 1, 3)  # without transit the fares change nothing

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
    assert [table.fares for (table,) in settings._fare_tables if table] == [{(1, 1): 2.5}, {(1, 1): 1.0}]
    assert settings._fare_class.tolist() == [name == "school_child" for name in terms.PERSON_TYPES]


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
    assert dm.asc[education, :, WALK_TRANSIT].tolist() == [1.6, 0.8, 0.0]
    assert dm.asc[education, :, BIKE].tolist() == [-0.4, -1.2, -1.8]
    np.testing.assert_allclose(dm.nest_scale[work], [0.8, 0.7, 0.8])
    assert dm.out_hour[work, 4] == 0.335 and dm.duration[shopping, 1] == 0.25
    retired = terms.PERSON_TYPES.index("retired")
    shift = dm.out_hour_pt - dm.out_hour[:, None, :]
    assert shift[work, retired, 4] == pytest.approx(1.5) and np.count_nonzero(shift) == 1
    np.testing.assert_array_equal(dm.ret_hour_pt, np.repeat(dm.ret_hour[:, None, :], 8, axis=1))
    assert not dm.out_hour_mode.any() and dm.out_hour_mode.shape == (6, 7, 24)


def test_shifts_by_segment(folder):
    path = folder / "coefficients" / "departure_mode.yml"
    table = folder / "coefficients" / "segments.csv"
    edit(path, ["segment_departure"], {"by": "car_sufficiency", "file": "segments.csv"})
    rows = "purpose,segment,term,hour,value\nwork,2,ret_hour,4,1.5\n"
    table.write_text(rows)
    settings, coefficients = load(folder)
    dm = coefficients.departure_mode
    assert dm.segment_values == (0, 1, 2) and dm.ret_hour_seg.shape == (6, 4, 24)
    assert dm.ret_hour_seg[settings.purposes.index("work"), 3, 4] == 1.5 and np.count_nonzero(dm.ret_hour_seg) == 1
    table.write_text(rows.replace(",2,", ",3,"))
    with pytest.raises(ValueError, match="segments.csv: unknown segment '3'"):
        load(folder)
    edit(path, ["segment_departure", "by"], "hh_size")  # a population column: the segments are the table's codes
    pd.DataFrame({"person_id": [1], "household_id": [1]}).to_parquet(folder / "persons.parquet")
    assert load(folder)[1].departure_mode.segment_values == (3,)


def test_shifts_by_mode(folder):
    edit(folder / "coefficients" / "departure_mode.yml", ["mode_departure"], "modes.csv")
    path = folder / "coefficients" / "modes.csv"
    rows = "purpose,mode,term,hour,value\nwork,bike,duration,4,1.5\n"
    path.write_text(rows)
    settings, coefficients = load(folder)
    shift = coefficients.departure_mode.duration_mode
    assert shift[settings.purposes.index("work"), BIKE, 4] == 1.5 and np.count_nonzero(shift) == 1
    assert not coefficients.departure_mode.out_hour_mode.any()
    path.write_text(rows.replace("bike", "tram"))
    with pytest.raises(ValueError, match="modes.csv: unknown mode 'tram'"):
        load(folder)


def test_sections_merge_one_level_deep(folder):
    edit(folder / "coefficients" / "tour_destination.yml", ["shopping", "distance"], {"linear": -0.12})
    _, coefficients = load(folder)
    destination = coefficients.tour_destination
    assert set(destination) == {"escort", "shopping", "personal_business", "social"}
    assert destination["shopping"]["distance"] == {"form": "linear_log", "linear": -0.12, "log": -0.35}
    assert destination["escort"]["distance"] == {"form": "linear_log", "linear": -0.25, "log": -0.4}
    assert destination["escort"]["logsum"] == 0.6
    frequency = coefficients.tour_frequency
    assert frequency["work"]["constant"] == [2.6, -3.5] and frequency["work"]["log_income"] == 0.05
    assert frequency["work"]["person_type"]["part_time_worker"] == -0.8
    assert frequency["work"]["person_type"]["retired"] == 0.0
    assert coefficients.stops["frequency"]["work"]["constant"] == [0.0, -2.2, -1.4, -3.2]
    assert coefficients.stops["frequency"]["work"]["duration"] == {"form": "linear", "value": [0.0, 0.05, 0.05, 0.1]}
    assert sum(coefficients.stops["purpose"]["work"]["outbound"].values()) == pytest.approx(1.0)


def test_stops_take_forms_and_terms(folder):
    path = folder / "coefficients" / "stops.yml"
    spline = {"form": "spline", "knots": [4], "values": [[0] * 4, [0, 1, 1, 1]]}
    edit(path, ["frequency", "work", "duration"], spline)
    edit(path, ["frequency", "all", "zone_columns"], {"density": [0, 0.1, 0.1, 0.2]})
    edit(path, ["location", "impedance", "car"], {"form": "box_cox", "power": 0.5, "value": -0.2})
    stops = load(folder)[1].stops
    assert stops["frequency"]["work"]["duration"]["form"] == "spline"
    assert stops["frequency"]["escort"]["duration"]["form"] == "linear"
    assert stops["frequency"]["work"]["zone_columns"]["density"] == {"form": "linear", "value": [0, 0.1, 0.1, 0.2]}
    assert stops["location"]["impedance"]["car"]["power"] == 0.5

    edit(path, ["location", "impedance", "car"], {"form": "log", "value": 0.2})
    with pytest.raises(ValueError, match="stops.yml: location.impedance.car: must not be positive"):
        load(folder)
    edit(path, ["location", "impedance", "car"], -0.1)
    pd.DataFrame({"household_id": [1], "home_zone_id": [1]}).to_parquet(folder / "households.parquet")
    pd.DataFrame({"person_id": [1], "household_id": [1]}).to_parquet(folder / "persons.parquet")
    edit(path, ["frequency", "all", "person_columns"], {"licence": [0, 1, 1, 1]})
    with pytest.raises(ValueError, match="stops.yml: unknown numeric person column 'licence'"):
        load(folder)


def test_car_ownership_log_income_takes_no_log_of_it(folder):
    value = {"form": "log", "value": [0, 0.1, 0.2, 0.3]}
    edit(folder / "coefficients" / "car_ownership.yml", ["terms", "log_income"], value)
    with pytest.raises(ValueError, match="car_ownership.yml: terms.log_income: unknown form 'log'"):
        load(folder)


def test_disabled_purpose_is_ignored(folder):
    data = yaml.safe_load((folder / "settings.yml").read_text())
    del data["purposes"]["escort"]
    (folder / "settings.yml").write_text(yaml.safe_dump(data, sort_keys=False))
    _, coefficients = load(folder)
    assert "escort" not in coefficients.tour_destination
    assert coefficients.stops["purpose"]["work"]["outbound"]["shopping"] == pytest.approx(0.1 / 0.6)


def test_population_columns_are_checked_at_load(folder):
    households = {"household_id": [1, 2], "home_zone_id": [1, 2], "tenure": [1.0, np.nan]}
    persons = {"person_id": [1, 2], "household_id": [1, 2], "licence": [1, 0]}
    pd.DataFrame(households).to_parquet(folder / "households.parquet")
    pd.DataFrame(persons).to_parquet(folder / "persons.parquet")
    edit(folder / "coefficients" / "departure_mode.yml", ["person_columns"], {"walk": {"tenure": 1.0}})
    with pytest.raises(ValueError, match="households.parquet: column 'tenure', named in departure_mode.yml"):
        load(folder)


@pytest.mark.parametrize(
    ("by", "code", "message"),
    [
        ("shoe", 1, "tour_destination.yml: shopping.segments.by: unknown numeric person or household column 'shoe'"),
        ("height", 1, "column 'height', named in tour_destination.yml: shopping.segments.by, must hold integers"),
        ("shoe", "big", "shopping.segments.values: a code of the population column 'shoe': expected a number"),
    ],
)
def test_segment_columns_are_checked_at_load(folder, by, code, message):
    pd.DataFrame({"household_id": [1], "home_zone_id": [1]}).to_parquet(folder / "households.parquet")
    persons = {"person_id": [1], "household_id": [1], "height": [1.7]}
    pd.DataFrame(persons).to_parquet(folder / "persons.parquet")
    segments = {"by": by, "values": {code: {"distance": -0.1}}}
    edit(folder / "coefficients" / "tour_destination.yml", ["shopping", "segments"], segments)
    with pytest.raises(ValueError, match=re.escape(message)):
        load(folder)


def test_complete_population_columns_load(folder):
    households = {"household_id": [1, 2], "home_zone_id": [1, 2]}
    pd.DataFrame(households).to_parquet(folder / "households.parquet")
    persons = {"household_id": [1, 2], "PNUM": [1, 1], "licence": [1, 0], "AGEP": [30, 40]}  # without person_id
    pd.DataFrame(persons).to_parquet(folder / "persons.parquet")
    edit(folder / "settings.yml", ["population", "columns"], {"age": "AGEP"})
    # a person column, one counted from the persons and one of the layout that the file names otherwise
    columns = {"walk": {"licence": 1.0, "hh_size": 1.0, "age": 1.0}}
    edit(folder / "coefficients" / "departure_mode.yml", ["person_columns"], columns)
    settings, coefficients = load(folder)
    assert settings._population_columns == {"age": "AGEP"} and columns == {
        mode: {name: _forms.plain(term) for name, term in named.items()}
        for mode, named in coefficients.departure_mode.person_columns.items()
    }


def medium_city(folder):
    """The folder's model as the medium city of test_modes"""
    layout = yaml.safe_load(MEDIUM_CITY)
    path = folder / "settings.yml"
    data = yaml.safe_load(path.read_text())
    path.write_text(yaml.safe_dump(data | layout, sort_keys=False))
    path = folder / "coefficients" / "departure_mode.yml"
    data = yaml.safe_load(path.read_text())
    path.write_text(yaml.safe_dump(data | {"nesting": CITY_NESTING, "constants": CITY_CONSTANTS}, sort_keys=False))


def test_the_medium_city(folder):
    medium_city(folder)
    path = folder / "settings.yml"
    edit(path, ["skims", "fare", "person_type"], {"school_child": {"base": 1.4}, "preschool": {"base": 1.4}})
    edit(path, ["modes", "walk", "code"], 9)  # a mode named after its kind may have another code
    settings, coefficients = load(folder)
    table = settings._mode_table
    names = ("car_driver", "car_passenger", "bus", "light_rail", "rail", "park_and_ride", "kiss_and_ride")
    assert table.names == (*names, "bike_and_ride", "walk", "bike", "ebike")
    assert table.code.tolist() == [1, 2, 11, 12, 13, 4, 5, 8, 9, 7, 14]
    assert table.transit_groups == ("bus", "light_rail", "rail")
    assert table.transit.tolist() == [-1, -1, 0, 1, 2, 2, 2, 2, -1, -1, -1]
    assert table.candidates.tolist() == [0, 0, 0, 0, 0, 5, 3, 3, 0, 0, 0]
    # A fare class is a person type's fares on the bus, light rail and rail: skims.fare on the first two, rail's own
    general, child, rail, retired = [2.8, 0.0, 0.0], [1.4, 0.0, 0.0], [3.4, 0.0, 0.11], [1.7, 0.0, 0.055]
    assert settings._fares.tolist() == [[general, general, rail], [child, child, rail], [general, general, retired]]
    classes = dict(zip(settings.person_types, settings._fare_class.tolist(), strict=True))
    assert {name: c for name, c in classes.items() if c} == {"school_child": 1, "preschool": 1, "retired": 2}
    dm = coefficients.departure_mode
    assert dm.asc.shape == (6, 3, 11) and dm.nest_scale.tolist() == [[0.6, 0.8, 0.7, 0.6, 0.9]] * 6
    assert dm.asc[:, :, table.names.index("rail")].tolist() == [[0.5, -0.2, -0.8]] * 6
    assert not dm.asc[:, :, table.names.index("walk")].any()


def test_a_groups_own_fare_zones_price_its_legs_only(folder):
    medium_city(folder)
    zones = {1: {1: 0.5, 2: 1.5}, 2: {1: 1.5, 2: 0.5}}
    edit(folder / "settings.yml", ["transit_groups", "rail", "fare", "zones"], zones)
    settings = load_settings(folder / "settings.yml")
    landuse = LandUse(np.array([1, 2, 3]), {"fare_zone": np.array([1.0, 2.0, 2.0])})
    fares = load_zone_fares(settings, landuse, Stations.empty())
    assert fares is not None and fares.zone.tolist() == [0, 1, 1]
    # By fare class (the retired take rail's zones too), transit group, and from and to fare zone
    assert fares.fare.shape == (2, 3, 2, 2) and not fares.fare[:, :2].any()
    assert fares.fare[:, 2].tolist() == [[[0.5, 1.5], [1.5, 0.5]]] * 2


def test_cost_by_income_band(folder):
    edit(folder / "settings.yml", ["population", "income_bands"], [52_000, 104_000])
    _, coefficients = load(folder)
    assert coefficients.departure_mode.cost_by_band.shape == (6, 1)  # one cost in every band: one band
    path = folder / "coefficients" / "departure_mode.yml"
    edit(path, ["utility", "all", "cost"], [-0.3, -0.2, -0.1])
    settings, coefficients = load(folder)
    dm = coefficients.departure_mode
    work, shopping = (settings.purposes.index(p) for p in ("work", "shopping"))
    assert dm.cost_by_band.shape == (6, 3) and dm.cost_by_band[work].tolist() == [-0.18] * 3
    assert dm.cost_by_band[shopping].tolist() == [-0.3, -0.2, -0.1]
    assert dm.mode_terms[[work, shopping], terms.MODE_TERMS.index("cost")].tolist() == [-0.18, -0.3]  # the first band
    edit(path, ["utility", "work", "cost"], [-0.18, -0.1])
    with pytest.raises(ValueError, match="utility.work.cost: expected a number, or a list of 3: one per income band"):
        load(folder)


def test_forms_of_cost(folder):
    edit(folder / "settings.yml", ["population", "income_bands"], [52_000, 104_000])
    path = folder / "coefficients" / "departure_mode.yml"
    edit(path, ["utility", "work", "cost_income_elasticity"], 0.5)
    with pytest.raises(ValueError, match="utility.work.income_reference: needs a value above 0"):
        load(folder)
    edit(path, ["utility", "work", "income_reference"], 60_000)
    edit(path, ["utility", "all", "cost_distance_elasticity"], 0.3)
    with pytest.raises(ValueError, match="utility.work.cost_distance_reference: needs a value above 0"):
        load(folder)
    edit(path, ["utility", "all", "cost_distance_reference"], 30)
    dm = load(folder)[1].departure_mode
    assert dm.cost_by_band.shape == (6, 3)  # the bands' incomes scale the one cost
    assert (dm.mode_terms[:, terms.MODE_TERMS.index("cost_distance_minimum")] == 1.0).all()
    edit(path, ["utility", "all", "cost_distance_minimum"], 0)
    with pytest.raises(ValueError, match="utility.work.cost_distance_minimum: must be above 0"):
        load(folder)


@pytest.mark.parametrize(
    ("file", "keys", "value", "message"),
    [
        ("settings.yml", ["transit_groups"], {}, "transit_groups: expected the transit groups, by name"),
        ("settings.yml", ["transit_groups", "rail", "fares"], {}, "transit_groups.rail: unknown key 'fares'"),
        ("settings.yml", ["transit_groups", "rail", "fare", "base"], None, "transit_groups.rail.fare.base: expected a"),
        ("settings.yml", ["skims", "fare"], None, "skims.fare: missing key 'base'"),  # of the bus and light rail
        (
            "settings.yml",
            ["modes", "bus", "transit_group"],
            "tram",
            "modes.bus.transit_group: expected one of bus, light_rail, rail",
        ),
        ("departure_mode.yml", ["constants", "all", "pnr"], [0.0] * 3, "constants.all: unknown key 'pnr'"),
        ("departure_mode.yml", ["person_columns"], {"pnr": {"sex": 1.0}}, "person_columns: unknown mode 'pnr'"),
        ("departure_mode.yml", ["nesting", "all", "nest_scale", "transit"], 0.65, "nesting.work: needs 0 < lot_scale"),
        (
            "departure_mode.yml",
            ["person_columns"],
            {"walk": {"age": {"form": "spline", "knots": [30], "values": [1.0]}}},
            "person_columns.walk.age.values: expected a list of 2",
        ),
        (
            "departure_mode.yml",
            ["zone_columns"],
            {"walk": {"nightlife": 1.0}},
            "zone_columns.walk: unknown numeric land-use column 'nightlife'",
        ),
        (
            "work_location.yml",
            ["work_from_home", "commute_logsum"],
            {"form": "log", "value": 1.0},
            "work_from_home.commute_logsum: unknown form 'log'",
        ),
        ("departure_mode.yml", ["nesting", "all", "time_scale"], 0.65, "nesting.work: needs 0 < lot_scale"),
        (
            "departure_mode.yml",
            ["zone_columns"],
            {"walk": {"density": {"value": 1.0, "by": "hh_size", "values": {1: 0.0}}}},
            "zone_columns.walk.density.by: expected car_sufficiency",
        ),
        (
            "departure_mode.yml",
            ["segment_departure"],
            {"by": "person_type", "file": "segments.csv"},
            "segment_departure.by: expected income_band",
        ),
        ("tour_destination.yml", ["all", "size_form"], "sum", "all.size_form: expected log_sum or separate"),
        ("school_location.yml", ["levels", "primary", "size_scale"], 0, "levels.primary.size_scale: must be above 0"),
        (
            "school_location.yml",
            ["levels", "primary"],
            {"size_form": "separate", "size_scale": 0.5, "size": {"enrol_primary": -1.0}},
            "levels.primary.size_scale: size_form separate has no log of a sum to scale",
        ),
        (
            "departure_mode.yml",
            ["nesting", "all", "nest_scale", "rail_access"],
            None,
            "nesting.work.nest_scale.rail_access: needs a value above 0",
        ),
    ],
)
def test_bad_layouts(folder, file, keys, value, message):
    medium_city(folder)
    edit(folder / file if file == "settings.yml" else folder / "coefficients" / file, keys, value)
    with pytest.raises(ValueError, match=re.escape(f"{file}: {message}")):
        load(folder)


@pytest.mark.parametrize(
    ("keys", "columns", "message"),
    [
        ({"parking_cap_column": "cap"}, {}, "settings.yml: skims.parking_cap_column: a cap needs"),
        ({"parking_rate_column": "rate"}, {}, "skims.parking_rate_column: land use has no numeric column 'rate'"),
        ({"parking_rate_column": "rate"}, {"rate": [1.0, -1.0, 0.0]}, "'rate'.*must be 0 or more.*zone_id 2"),
        ({"free_parking_column": "free"}, {"free": [0.0, 0.5, 1.2]}, "'free'.*must be from 0 to 1.*zone_id 3"),
    ],
)
def test_bad_parking(folder, keys, columns, message):
    path = folder / "landuse.parquet"
    pd.read_parquet(path).assign(**columns).to_parquet(path)
    for key, column in keys.items():
        edit(folder / "settings.yml", ["skims", key], column)
    with pytest.raises(ValueError, match=message):
        load(folder)


# The periods of an AequilibraE project's periods table, in seconds, with the whole day as period 1, the columns that
# the modeller adds, and a name of its own; the same settings as those of the YAML list
def test_periods_from_a_database_table(folder):
    yaml_form = load_settings(folder / "settings.yml")
    rows: list[tuple] = [(1, 0, 86400, "Default time period, whole day", None, None)]
    for period_id, p in enumerate(yaml_form.periods, 2):
        end = p.end + 24 * (p.end <= yaml_form.day_start)  # past midnight, as in timetables
        description = f"{p.name} ({p.start}:00 to {p.end}:00)"
        rows.append((period_id, p.start * 3600, end * 3600, description, p.name, p.transit_period))
    path = folder / "project_database.sqlite"
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute(
            "CREATE TABLE periods (period_id INTEGER, period_start INTEGER, period_end INTEGER, "
            "period_description TEXT, name TEXT, transit_period TEXT)"
        )
        connection.executemany("INSERT INTO periods VALUES (?, ?, ?, ?, ?, ?)", rows[::-1])  # in any order
    edit(folder / "settings.yml", ["periods"], {"database": "project_database.sqlite", "table": "periods"})
    assert load_settings(folder / "settings.yml").periods == yaml_form.periods

    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute("UPDATE periods SET period_end = period_end + 1800 WHERE period_id = 2")
    with pytest.raises(ValueError, match="periods: periods must start and end on whole hours"):
        load_settings(folder / "settings.yml")
