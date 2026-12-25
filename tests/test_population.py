import numpy as np
import pandas as pd
import pytest
from region import FILES

from simpletour import _terms as terms
from simpletour._data.landuse import LandUse
from simpletour._data.population import Population
from simpletour._data.settings import load_settings

SETTINGS = load_settings(FILES / "settings.yml")
LANDUSE = LandUse(np.array([100, 200]), {})

HOUSEHOLDS = pd.DataFrame(
    {
        "household_id": [20, 10],
        "home_zone": [200, 100],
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
    return pd.DataFrame(PERSONS, columns=columns).drop(columns="expected").assign(sex=1)


def read(tmp_path, households, people):
    households.to_parquet(tmp_path / "households.parquet")
    people.to_csv(tmp_path / "persons.csv", index=False)
    return Population.read(tmp_path / "households.parquet", tmp_path / "persons.csv", LANDUSE, SETTINGS)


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


def test_bad_table(tmp_path):
    with pytest.raises(ValueError, match="unknown home_zone: 300"):
        read(tmp_path, HOUSEHOLDS.assign(home_zone=[200, 300]), persons())
