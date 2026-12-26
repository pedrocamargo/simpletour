from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from region import FILES

from simpletour import _terms as terms
from simpletour._data.landuse import LandUse
from simpletour._data.population import MAX_HOUSEHOLD_ID, Population
from simpletour._data.settings import PersonTypeRule, load_settings

SETTINGS = load_settings(FILES / "settings.yml")
LANDUSE = LandUse(np.array([100, 200]), {})

HOUSEHOLDS = pd.DataFrame(
    {
        "household_id": [20, 10],
        "home_zone_id": [200, 100],
        "income": [50_000.0, 90_000.0],
        "cars": [5, 1],
        "tenure": [1, 2],
    }
)
# person_id, household_id, age, worker, student, industry, person type
PERSONS = [
    (8, 20, 40, 0, 0, -1, "non_worker"),
    (1, 10, 5, 0, 0, -1, "preschool"),
    (2, 10, 6, 0, 1, -1, "school_child"),
    (3, 10, 16, 2, 2, 0, "driving_age_student"),
    (4, 10, 40, 1, 0, 2, "full_time_worker"),
    (5, 20, 18, 2, 3, 1, "university_student"),
    (6, 20, 30, 2, 0, 4, "part_time_worker"),
    (7, 20, 65, 0, 0, -1, "retired"),
]


def persons():
    columns = ["person_id", "household_id", "age", "worker", "student", "industry", "expected"]
    return pd.DataFrame(PERSONS, columns=columns).drop(columns="expected")


def numbered():
    """The persons without person_id, with their number in the household, PNUM, in the order of the rows"""
    people = persons()
    return people.assign(PNUM=people.groupby("household_id").cumcount() + 1).drop(columns="person_id")


def read(tmp_path, households, people, settings=SETTINGS):
    households.to_parquet(tmp_path / "households.parquet")
    people.to_csv(tmp_path / "persons.csv", index=False)
    return Population.read(tmp_path / "households.parquet", tmp_path / "persons.csv", LANDUSE, settings)


def test_households_persons_and_types(tmp_path):
    population = read(tmp_path, HOUSEHOLDS, persons())
    assert population.household_id.tolist() == [10, 20]
    assert population.home_zone.tolist() == [0, 1]
    assert population.person_id.tolist() == [1, 2, 3, 4, 5, 6, 7, 8]
    assert population.household_index.tolist() == [0] * 4 + [1] * 4
    assert population.hh_size.tolist() == [4, 4]
    assert population.adults.tolist() == [1, 4]
    assert population.children.tolist() == [3, 0]
    assert population.workers.tolist() == [2, 2]
    assert population.cars_synthetic.tolist() == [1, 3]
    assert population.income_band.tolist() == [0, 0]
    assert [terms.PERSON_TYPES[t] for t in population.person_type] == [p[-1] for p in sorted(PERSONS)]
    assert population.hh_columns["children"].tolist() == [3.0, 0.0]
    assert population.hh_columns["tenure"].tolist() == [2.0, 1.0]
    assert population.person_columns["age"][0] == 5.0
    assert population.car_sufficiency(np.array([0, 4])).tolist() == [0, 2]
    assert population.car_sufficiency(np.array([1, 3])).tolist() == [2, 1]


def test_person_types_of_the_model(tmp_path):
    # by person id, ages 5, 6, 16, 40, 18, 30, 65 and 40; the fourth works full time, the fifth is at university
    rules = (
        PersonTypeRule(1, max_age=17),
        PersonTypeRule(2, worker=1),
        PersonTypeRule(3, student=3),
        PersonTypeRule(0),
    )
    settings = replace(SETTINGS, person_types=("adult", "child", "worker", "student"), _person_type_rules=rules)
    assert read(tmp_path, HOUSEHOLDS, persons(), settings).person_type.tolist() == [1, 1, 1, 2, 3, 0, 0, 0]

    settings = replace(SETTINGS, person_types=("adult", "child"), _person_type_rules=(), _person_type_column="kind")
    people = persons().assign(kind=lambda table: np.where(table.age < 18, "child", "adult"))
    assert read(tmp_path, HOUSEHOLDS, people, settings).person_type.tolist() == [1, 1, 1, 0, 0, 0, 0, 0]
    seniors = people.assign(kind=lambda table: table.kind.where(table.age < 65, "senior"))
    with pytest.raises(ValueError, match="persons.csv: column 'kind': not a person type's name or number: senior"):
        read(tmp_path, HOUSEHOLDS, seniors, settings)


def test_person_types_from_activitysim_ptype(tmp_path):
    # ActivitySim's ptype 1 to 8 are the default types in their order: the column gives the types of the rules
    settings = replace(SETTINGS, _person_type_rules=(), _person_type_column="ptype")
    people = persons().assign(ptype=[terms.PERSON_TYPES.index(person[-1]) + 1 for person in PERSONS])
    population = read(tmp_path, HOUSEHOLDS, people, settings)
    assert population.person_type.tolist() == read(tmp_path, HOUSEHOLDS, persons()).person_type.tolist()
    with pytest.raises(ValueError, match="column 'ptype': not a person type's name or number: 9"):
        read(tmp_path, HOUSEHOLDS, people.assign(ptype=9), settings)


def test_income_bands(tmp_path):
    settings = replace(SETTINGS, income_bands=(60_000.0, 90_000.0))
    assert read(tmp_path, HOUSEHOLDS, persons(), settings).income_band.tolist() == [2, 0]  # 90,000 reaches the second


def test_person_ids_from_the_number_in_the_household(tmp_path):
    # household_id * 100 + PNUM, whatever the order of the rows
    population = read(tmp_path, HOUSEHOLDS, numbered().sample(frac=1, random_state=1))
    assert population.person_id.tolist() == [1001, 1002, 1003, 1004, 2001, 2002, 2003, 2004]
    assert population.age.tolist() == [5, 6, 16, 40, 40, 18, 30, 65]
    assert "PNUM" not in population.person_columns

    with pytest.raises(ValueError, match="persons.csv: PNUM must be from 1 to 99, got: 100"):
        read(tmp_path, HOUSEHOLDS, numbered().replace({"PNUM": {4: 100}}))
    with pytest.raises(ValueError, match="persons.csv: duplicated person_id: 1001"):
        read(tmp_path, HOUSEHOLDS, numbered().assign(PNUM=1))
    huge = {"household_id": {10: MAX_HOUSEHOLD_ID + 1}}
    with pytest.raises(ValueError, match="persons.csv: household_id too large to form person_id"):
        read(tmp_path, HOUSEHOLDS.replace(huge), numbered().replace(huge))
    message = "missing column 'person_id', or 'PNUM', the person's number in the household, to form it: PopulationSim"
    with pytest.raises(ValueError, match=message):
        read(tmp_path, HOUSEHOLDS, numbered().drop(columns="PNUM"))


def test_columns_of_other_names(tmp_path):
    # PopulationSim's: household_id names a column of both tables, and TAZ replaces the file's own home_zone_id
    names = {"household_id": "HH_ID", "home_zone_id": "TAZ", "PNUM": "per_num", "age": "AGEP"}
    settings = replace(SETTINGS, _population_columns=names)
    households, people = HOUSEHOLDS.rename(columns=names).assign(home_zone_id=0), numbered().rename(columns=names)
    population, expected = read(tmp_path, households, people, settings), read(tmp_path, HOUSEHOLDS, numbered())
    assert population.home_zone.tolist() == [0, 1] and population.hh_columns.keys() == expected.hh_columns.keys()
    assert population.person_id.tolist() == expected.person_id.tolist()
    assert population.age.tolist() == expected.age.tolist()
    # a mapped column is read under its name in the files only, never from a column of the model's name
    with pytest.raises(ValueError, match="households.parquet: missing column 'TAZ'"):
        read(tmp_path, households.drop(columns="TAZ"), people, settings)
    with pytest.raises(ValueError, match="persons.csv: missing column 'PERID'"):  # nor formed from PNUM
        read(tmp_path, households, people, replace(settings, _population_columns=names | {"person_id": "PERID"}))


def test_bad_table(tmp_path):
    with pytest.raises(ValueError, match="unknown home_zone_id: 300"):
        read(tmp_path, HOUSEHOLDS.assign(home_zone_id=[200, 300]), persons())
