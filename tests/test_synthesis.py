import numpy as np
import pandas as pd
import pytest
import yaml
from region import FILES

from simpletour import read_person_types
from simpletour.synthesis import RELATIONSHIPS, synthesise_population

ZONES = pd.DataFrame({"households": [120, 80, 0, 30], "persons": [310, 260, 0, 31]}, index=[11, 12, 13, 14])
AGES = [0, 5, 10, 15, 20, 30, 45, 65, 85]
TYPES = pd.MultiIndex.from_tuples(
    [("lone", 1), ("couple", 2), ("couple", 3), ("couple_children", 3), ("couple_children", 4)]
    + [("couple_children", 5), ("one_parent", 2), ("one_parent", 3), ("other", 2), ("other", 3)]
)


def by_age_and_sex(rates: dict[int, list], codes: list) -> pd.DataFrame:
    """A rate table of the region: the rates of each code from each age, for both sexes"""
    index = pd.MultiIndex.from_product([list(rates), [0, 1]], names=["age", "sex"])
    return pd.DataFrame(np.repeat(list(rates.values()), 2, axis=0), index, codes)


def tables(zones: pd.DataFrame = ZONES) -> dict:
    households = pd.DataFrame([[30, 25, 3, 12, 10, 5, 5, 3, 4, 3]] * len(zones), zones.index, TYPES)
    households.loc[14] = [25, 5, 0, 0, 0, 0, 0, 0, 0, 0]
    ages = pd.Series(
        np.tile([6, 6, 6, 6, 7, 14, 21, 16, 2], 2), pd.MultiIndex.from_product([[0, 1], AGES]).swaplevel()
    ).sort_index()
    student = by_age_and_sex({5: [1, 0, 0], 12: [0, 0.95, 0], 18: [0, 0, 0.3], 25: [0, 0, 0.05]}, [1, 2, 3])
    student = pd.concat(dict.fromkeys(zones.index, student), names=["zone"])  # the same in each zone
    relationship = {0: [0, 0, 0, 95, 5], 15: [5, 10, 2, 70, 13], 20: [12, 40, 5, 25, 18], 30: [12, 65, 8, 5, 10]}
    relationship |= {45: [15, 65, 8, 5, 7], 65: [30, 60, 4, 0, 6], 85: [60, 30, 2, 0, 8]}
    return {
        "households": households,
        "age_sex": ages,
        "relationship": by_age_and_sex(relationship, list(RELATIONSHIPS)),
        "birth_age": pd.Series([4, 18, 30, 30, 15, 3], index=[15, 20, 25, 30, 35, 40]),
        "worker": by_age_and_sex({15: [0.1, 0.3], 20: [0.6, 0.15], 65: [0.05, 0.05]}, [1, 2]),
        "student": student,
        "industry": pd.Series([2, 3, 2, 1, 1], index=range(5)),
        "cars": pd.DataFrame([[1, 4, 4, 2]] * len(zones), zones.index, range(4)),
        "income": pd.Series([5, 20, 30, 25, 15, 5], index=[0, 20_000, 40_000, 60_000, 90_000, 150_000]),
        "person_attributes": {"licence": by_age_and_sex({16: [0.5], 18: [0.85]}, [1])},
    }


def test_households_persons_and_rules(tmp_path):
    population = synthesise_population(ZONES, **tables(), seed=3)
    households, persons = population.households, population.persons

    home = persons.household_id.map(households.set_index("household_id").home_zone_id)
    pd.testing.assert_series_equal(
        households.home_zone_id.value_counts().sort_index(), ZONES.households[ZONES.households > 0], check_names=False
    )
    pd.testing.assert_series_equal(
        home.value_counts().sort_index(), ZONES.persons[ZONES.persons > 0], check_names=False
    )
    assert persons.PNUM.eq(persons.groupby("household_id").cumcount() + 1).all()
    assert persons.groupby("household_id").age.max().ge(18).all()
    assert ((persons.worker > 0) == (persons.industry >= 0)).all()
    assert not persons.licence[persons.age < 16].any()
    assert persons.student[persons.age.between(5, 11)].eq(1).all()
    assert households.cars.dtype == np.int8  # codes that fit in int8 stay int8
    assert set(persons.columns[persons.dtypes == np.int8]) == {"sex", "worker", "student", "industry", "licence"}

    # each household holds the relationships of its type, the heads adults and the couples a man and a woman
    roles = pd.crosstab(persons.household_id, persons.relationship).reindex(columns=list(RELATIONSHIPS), fill_value=0)
    roles = roles.join(households.set_index("household_id").type)
    heads = {"lone": (1, 0, 0), "couple": (0, 2, 0), "couple_children": (0, 2, 0), "one_parent": (0, 0, 1)}
    for kind, (lone, partner, parent) in heads.items():
        assert (roles.loc[roles.type == kind, ["lone", "partner", "parent"]] == [lone, partner, parent]).all().all()
    assert (roles.child[roles.type.isin(["couple_children", "one_parent"])] > 0).all()
    assert (roles.child[~roles.type.isin(["couple_children", "one_parent"])] == 0).all()
    assert persons.age[persons.relationship.isin(["lone", "partner", "parent"])].ge(18).all()
    partners = persons[persons.relationship == "partner"]
    assert partners.groupby("household_id").sex.sum().eq(1).all()
    # children are born when their mother is between 15 and 45
    mother = persons[persons.relationship.isin(["partner", "parent"])]
    mother = mother[(mother.sex == 1) | (mother.relationship == "parent")].groupby("household_id").age.max()
    children = persons[persons.relationship == "child"]
    gap = children.household_id.map(mother) - children.age
    assert gap.between(15, 45).mean() > 0.9

    fit = population.fit
    assert fit.loc["households"].synthetic.sum() == ZONES.households.sum()
    assert fit.loc["age_sex"].synthetic.sum() == ZONES.persons.sum()
    # within one in each zone, age band and sex
    assert (fit.loc["worker"].synthetic - fit.loc["worker"].target).abs().max() < 3 * 3 * 2

    population.write(tmp_path / "population")  # PopulationSim's file names, in the layout that the model reads
    settings = yaml.safe_load((FILES / "settings.yml").read_text())
    pd.DataFrame({"zone_id": ZONES.index, "parking_cost": 0.0}).to_parquet(tmp_path / "landuse.parquet")
    settings["inputs"] |= {
        "landuse": "landuse.parquet",
        "households": "population/synthetic_households.parquet",
        "persons": "population/synthetic_persons.parquet",
    }
    (tmp_path / "settings.yml").write_text(yaml.safe_dump(settings))
    types = read_person_types(tmp_path / "settings.yml")
    assert len(types) == len(persons)


def test_without_relationships_or_births():
    inputs = {name: table for name, table in tables().items() if name not in ("relationship", "birth_age")}
    inputs["industry"] = pd.Series([2, 3, 2, 1, 1], index=[11, 45, 62, 311, 722])  # codes beyond int8
    population = synthesise_population(ZONES, **inputs, female=0, seed=3)
    persons = population.persons
    assert set(persons.industry) == {-1, 11, 45, 62, 311, 722}

    assert persons.groupby("household_id").age.max().ge(18).all()
    assert persons.age[persons.relationship.isin(["lone", "partner", "parent"])].ge(18).all()
    assert persons[persons.relationship == "partner"].groupby("household_id").sex.sum().eq(1).all()
    # the children are the minors, born when their mother, here of sex 0, was 15 to 44
    mother = persons[(persons.relationship == "parent") | (persons.relationship == "partner") & (persons.sex == 0)]
    children = persons[persons.relationship == "child"]
    gap = children.household_id.map(mother.groupby("household_id").age.max()) - children.age
    assert gap.between(15, 44).mean() > 0.9
    assert children.age.lt(18).mean() > 0.9
    assert "relationship" not in population.fit.index.get_level_values("table")

    # the sexes of every table are those of age_sex, and a table by zone has every zone
    with pytest.raises(ValueError, match="female: 2 is not a sex code of age_sex: 0, 1"):
        synthesise_population(ZONES, **inputs, female=2)
    worker = inputs["worker"].rename(index={0: 1, 1: 2}, level="sex")
    with pytest.raises(ValueError, match="worker: sex codes 1, 2, where age_sex has 0, 1"):
        synthesise_population(ZONES, **(inputs | {"worker": worker}))
    with pytest.raises(ValueError, match="student: 1 missing zones, such as 12"):
        synthesise_population(ZONES, **(inputs | {"student": inputs["student"].drop(12, level="zone")}))
    with pytest.raises(ValueError, match="cars: 1 missing zones, such as 12"):
        synthesise_population(ZONES, **(inputs | {"cars": inputs["cars"].drop(12)}))


def test_keyed_draws():
    first = synthesise_population(ZONES, **tables(), seed=3)
    again = synthesise_population(ZONES, **tables(), seed=3)
    pd.testing.assert_frame_equal(first.households, again.households)
    pd.testing.assert_frame_equal(first.persons, again.persons)

    # another zone's totals leave the zones before and after it as they were, ids and all
    zones = ZONES.assign(households=[120, 95, 0, 30], persons=[310, 300, 0, 31])
    other = synthesise_population(zones, **tables(zones), seed=3)

    def but_zone_12(population):
        households = population.households[population.households.home_zone_id != 12]
        persons = population.persons[population.persons.household_id.isin(households.household_id)]
        return households.reset_index(drop=True), persons.reset_index(drop=True)

    for left, right in zip(but_zone_12(first), but_zone_12(other), strict=True):
        pd.testing.assert_frame_equal(left, right)
