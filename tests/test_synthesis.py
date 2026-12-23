import numpy as np
import pandas as pd
from region import FILES

from simpletour import read_person_types, synthesise_population

ZONES = pd.DataFrame({"households": [120, 80, 0, 30], "persons": [310, 260, 0, 31]}, index=[11, 12, 13, 14])
AGES = [0, 5, 10, 15, 20, 30, 45, 65, 85]


def by_age_and_sex(rates: dict[int, list[float]], codes: list[int]) -> pd.DataFrame:
    """A rate table of the region: the rates of each code from each age, for both sexes"""
    index = pd.MultiIndex.from_product([list(rates), [0, 1]], names=["age", "sex"])
    return pd.DataFrame(np.repeat(list(rates.values()), 2, axis=0), index, codes)


def tables(zones: pd.DataFrame = ZONES) -> dict:
    sizes = pd.DataFrame([[30, 40, 15, 10, 5]] * len(zones), zones.index, [1, 2, 3, 4, 5])
    sizes.loc[14] = [25, 5, 0, 0, 0]
    ages = pd.Series(
        np.tile([6, 6, 6, 6, 7, 14, 21, 16, 2], 2), pd.MultiIndex.from_product([[0, 1], AGES]).swaplevel()
    ).sort_index()
    student = by_age_and_sex({5: [1, 0, 0], 12: [0, 0.95, 0], 18: [0, 0, 0.3], 25: [0, 0, 0.05]}, [1, 2, 3])
    student = pd.concat(dict.fromkeys(zones.index, student), names=["zone"])  # the same in each zone
    return {
        "household_size": sizes,
        "age_sex": ages,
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

    home = persons.household_id.map(households.set_index("household_id").home_zone)
    pd.testing.assert_series_equal(
        households.home_zone.value_counts().sort_index(), ZONES.households[ZONES.households > 0], check_names=False
    )
    pd.testing.assert_series_equal(
        home.value_counts().sort_index(), ZONES.persons[ZONES.persons > 0], check_names=False
    )
    assert persons.groupby("household_id").age.max().ge(18).all()
    assert ((persons.worker > 0) == (persons.industry >= 0)).all()
    assert not persons.licence[persons.age < 16].any()
    assert persons.student[persons.age.between(5, 11)].eq(1).all()

    fit = population.fit
    assert fit.loc["household_size"].synthetic.sum() == ZONES.households.sum()
    assert fit.loc["age_sex"].synthetic.sum() == ZONES.persons.sum()
    # within one in each zone, age band and sex
    assert (fit.loc["worker"].synthetic - fit.loc["worker"].target).abs().max() < 3 * 3 * 2

    population.write(tmp_path)
    types = read_person_types(
        FILES / "settings.yml", tmp_path / "households.parquet", tmp_path / "persons.parquet", ZONES.index.to_numpy()
    )
    assert len(types) == len(persons)


def test_keyed_draws():
    first = synthesise_population(ZONES, **tables(), seed=3)
    again = synthesise_population(ZONES, **tables(), seed=3)
    pd.testing.assert_frame_equal(first.households, again.households)
    pd.testing.assert_frame_equal(first.persons, again.persons)

    # another zone's totals leave zone 11 as it was, but for the ids
    zones = ZONES.assign(households=[120, 95, 0, 30], persons=[310, 300, 0, 31])
    other = synthesise_population(zones, **tables(zones), seed=3)

    def zone_11(population):
        persons = population.persons[population.persons.household_id <= 120]
        return population.households.iloc[:120], persons.drop(columns="person_id")

    for left, right in zip(zone_11(first), zone_11(other), strict=True):
        pd.testing.assert_frame_equal(left, right)
