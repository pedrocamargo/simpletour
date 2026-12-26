"""Synthetic populations without a sample: households and persons drawn from zone totals and tables

Households are formed as in the sample-free methods of Gargiulo et al. (2010) and Barthelemy and Toint (2013): a zone's
persons, drawn by age and sex, fill the places of its households, drawn by type and size. Lone persons, couples and lone
parents come first, then the children, by their mother's age at their birth, and then everyone else. Whatever the tables
don't tie together is drawn independently.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

__all__ = ["HOUSEHOLD_TYPES", "RELATIONSHIPS", "SyntheticPopulation", "synthesise_population"]

HOUSEHOLD_TYPES = ("lone", "couple", "couple_children", "one_parent", "other")
"""The five household types, in their order.

`lone`, a person alone; `couple`, a couple without children; `couple_children`, a couple with children; `one_parent`, a
lone parent with children; `other`, the other households, such as group households. Any type but the first may hold
other persons too.
"""
RELATIONSHIPS = ("lone", "partner", "parent", "child", "other")
"""The five relationships in a household, in their order.

`lone`, a person alone; `partner`, a partner of a couple; `parent`, a lone parent; `child`, a child (of any age) of a
couple or lone parent; `other`, any other relationship.
"""

ADULT_AGE = 18
LONE, COUPLE, COUPLE_CHILDREN, ONE_PARENT, OTHER = range(len(HOUSEHOLD_TYPES))
SMALLEST = np.array([1, 2, 3, 2, 2])  # persons in the smallest household of each type
HEADS = np.array([1, 2, 2, 1, 1])  # its lone person, couple or lone parent, or an adult for the other households
# A zone's persons take places in this order: the men and the women of couples, lone persons, lone parents, an adult
# for each other household, children, and everyone else
MAN, WOMAN, ALONE, PARENT, ADULT, CHILD, REST = range(7)
PLACES = np.array([1, 1, 0, 2, 4, 3, 4])  # the relationship of each place, in RELATIONSHIPS
# A zone's households and persons count from zone_id * ZONE_IDS + 1, so their ids don't depend on the other zones. The
# demand model's trip ids are up to 1000 * person_id + 999 in int64, which bounds the zone ids
ZONE_IDS = 10**7
MAX_ZONE_ID = (2**63 - 1) // (1000 * ZONE_IDS) - 1

Table = pd.DataFrame | pd.Series


@dataclass
class SyntheticPopulation:
    """Households and persons in simpletour's columns, and their fit to the tables they were drawn from

    Attributes
    ----------
    households : DataFrame
        `household_id`, `home_zone_id`, `income`, `cars` and `type`, one of `HOUSEHOLD_TYPES`.
    persons : DataFrame
        `person_id`, `household_id`, `PNUM`, the person's number in the household from 1, `age`, `sex`, `relationship`,
        one of `RELATIONSHIPS`, `worker`, `student`, `industry` and a column per person attribute. Households and
        persons are numbered within their zone, as `zone_id * 10**7 + n` with n from 1.
    fit : DataFrame
        Indexed by table and category: `target` and `synthetic`, the totals over all zones, and `rmse`, the root mean
        square difference of the zones' counts. The targets of relationships and rate tables are the expected counts of
        the synthetic persons, and those of industry the shares of the synthetic workers. Without a relationship table,
        there are no relationships.
    """

    households: pd.DataFrame
    persons: pd.DataFrame
    fit: pd.DataFrame

    def write(self, folder: str | Path) -> None:
        """Write synthetic_households.parquet and synthetic_persons.parquet, PopulationSim's names, into `folder`

        The folder is created if missing.
        """
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        self.households.to_parquet(folder / "synthetic_households.parquet", index=False)
        self.persons.to_parquet(folder / "synthetic_persons.parquet", index=False)


def synthesise_population(
    zones: pd.DataFrame,
    *,
    households: Table,
    age_sex: Table,
    relationship: pd.DataFrame | None = None,
    birth_age: pd.Series | None = None,
    worker: pd.DataFrame,
    student: pd.DataFrame,
    industry: Table,
    cars: Table,
    income: Table,
    person_attributes: dict[str, pd.DataFrame] | None = None,
    female: int = 1,
    seed: int = 0,
) -> SyntheticPopulation:
    """Households and persons drawn from zone totals and tables, without a sample

    Every zone gets exactly its households and persons. Its households are drawn by type and size, the sizes tilted to
    its persons per household, and its persons by age and sex. The households' types set how many persons live alone,
    in couples and as lone parents, and that each other household has an adult; adults take those places, and children
    and other persons the places left. Who takes which place comes from the relationships by age and sex, fitted to
    those numbers and the zone's persons by iterative proportional fitting. Couples pair men and women by rank of age,
    and have children as likely as the zone's children are to be theirs, by the mother's age at their birth. Each
    household with children takes a child, and then the other children choose a household with places left, both by
    that likelihood. Everyone else fills the places left at random, so all households have an adult and all children
    live with a parent.

    Worker, student and the other person attributes come from rates by age and sex, industry for the workers, and cars
    and income for the households, each drawn independently. Counts come from systematic sampling, within one of their
    expected values. A zone's draws are keyed by the seed, the zone and the table, so the same inputs give the same
    population and a zone's population, ids included, doesn't depend on other zones' totals. It does depend on their
    rows of `households` and `income`, as the fall-off of households beyond the largest size and the shape of the top
    income band come from all zones.

    Tables of households or persons by category are counts or shares, either a DataFrame indexed by zone id with a
    column per category, for each zone, or a Series indexed by category, for the whole region. A zone with an empty row
    takes the distribution of all zones. Rate tables are indexed by (age, sex) for the whole region or by (zone, age,
    sex) for each zone, where age is the lower bound of a band that ends where the next begins; they have a column per
    code, holding the share of the band's persons with that code. Persons younger than every band, or not drawn, get 0.

    Parameters
    ----------
    zones : DataFrame
        Indexed by zone id, with integer columns `households` and `persons`, persons at least as many as households, and
        none without one. Zone ids go up to 922,337,202, and a zone has fewer than 10**7 persons, for the ids to fit in
        int64. Memory grows with the square of a zone's persons: about 4.7 GB for a zone of 64,000.
    households : DataFrame or Series
        Households by type and number of persons, the categories (type, size) pairs: one of `HOUSEHOLD_TYPES`, and 1, 2,
        ..., k, the last meaning k or more. The tilt counts the last at its mean size, with sizes beyond k falling off
        geometrically by the ratio of the two sizes before it over all zones, at most 3/4; its households take the
        persons left after rounding. A household too small for its type takes the type it fits, and a lone person with
        others becomes an other household.
    age_sex : DataFrame or Series
        Persons by age band and sex, the categories (age, sex) pairs: the lower bound of the band in years, the last
        band as wide as the one before, and the sex. Ages are uniform within a band.
    relationship : DataFrame, optional
        Persons by relationship in the household, a column for each of `RELATIONSHIPS`, indexed like a rate table;
        counts or shares. Without it, the persons under 18 are the children, as far as the households hold them, and
        adults take the adults' places alike.
    birth_age : Series, optional
        Births by the age of the mother, indexed by the lower bound of the band in years, the last band as wide as the
        one before. Without it, mothers are 15 to 44 at the birth, all ages alike.
    worker, student : DataFrame
        Rate tables of the codes of `worker` (1 full time, 2 part time) and of `student` (the school levels from 1).
    industry : DataFrame or Series
        Workers by industry code.
    cars : DataFrame or Series
        Households by number of cars.
    income : DataFrame or Series
        Households by income band, the categories the lower bounds of the bands. Incomes are uniform within a band; the
        top band, which has no upper bound, follows a Pareto tail whose shape comes from the two top bands over all
        zones.
    person_attributes : dict of str to DataFrame, optional
        More person columns, such as a driving licence, each a rate table like `worker`.
    female : int
        The sex code of women. Couples pair a woman with a person of another code, and she is the mother of their
        children.
    seed : int
        Seed of the draws.

    Returns
    -------
    SyntheticPopulation
        The households, the persons and their fit to the tables.
    """
    ids = zones.index.to_numpy()
    n_households = zones["households"].to_numpy(np.int64)
    n_persons = zones["persons"].to_numpy(np.int64)
    if (n_persons < n_households).any():
        raise ValueError("zones: a zone has more households than persons")
    if len(homeless := ids[(n_households == 0) & (n_persons > 0)]):
        raise ValueError(f"zones: persons but no households in zones {', '.join(map(str, homeless))}")
    if (ids > MAX_ZONE_ID).any() or (n_persons >= ZONE_IDS).any():
        limits = f"zone ids up to {MAX_ZONE_ID:,} and fewer than {ZONE_IDS:,} persons a zone"
        raise ValueError(f"zones: the household and person ids need {limits}")

    total = households.sum() if isinstance(households, pd.DataFrame) else households
    if len(unknown := total.index.get_level_values(0).difference(HOUSEHOLD_TYPES)):
        raise ValueError(
            f"households: unknown types {', '.join(map(str, unknown))}; expected {', '.join(HOUSEHOLD_TYPES)}"
        )
    by_size = total.groupby(level=1).sum()
    sizes = by_size.index.to_numpy(np.int64)
    grid = pd.MultiIndex.from_product([HOUSEHOLD_TYPES, sizes])
    _, type_shares = _shares("households", households, zones.index, grid)
    cell_type, cell_size = np.repeat(np.arange(len(HOUSEHOLD_TYPES)), len(sizes)), np.tile(sizes, len(HOUSEHOLD_TYPES))
    ratio = min(by_size.iloc[-2] / by_size.iloc[-3], 0.75)  # beyond the last size, households fall off geometrically
    mean_size = np.where(cell_size == sizes[-1], sizes[-1] + ratio / (1 - ratio), cell_size)
    tilted = _tilt(type_shares, mean_size, n_persons / np.maximum(n_households, 1))
    age_categories, age_shares = _shares("age_sex", age_sex, zones.index)
    year, sex_code, category = _single_years(age_categories)
    year_shares = age_shares[:, category] / np.bincount(category)[category]
    adult = year >= ADULT_AGE
    sexes = np.unique(sex_code)  # those of every rate table
    if female not in sexes:
        raise ValueError(f"female: {female} is not a sex code of age_sex: {', '.join(map(str, sexes))}")
    given = relationship is not None
    if relationship is None:  # the persons under ADULT_AGE are children, and adults take the adults' places alike
        rows = [[0, 0, 0, 1, 0]] * len(sexes) + [[1, 1, 1, 0, 1]] * len(sexes)
        relationship = pd.DataFrame(rows, pd.MultiIndex.from_product([[0, ADULT_AGE], sexes]), list(RELATIONSHIPS))
    if birth_age is None:  # mothers of 15 to 44, all ages alike
        birth_age = pd.Series(1.0, index=[15, 30])
    _, role_bands, role_sexes, role_rates = _rates(
        "relationship", relationship[list(RELATIONSHIPS)], zones.index, sexes
    )
    share = role_rates[:, np.searchsorted(role_bands, year, "right"), np.searchsorted(role_sexes, sex_code)]
    share = np.where(share.sum(axis=2, keepdims=True) > 0, share, share.sum(axis=0))  # empty cells take all zones'
    total = share.sum(axis=2, keepdims=True)
    share = np.divide(share, total, out=np.zeros_like(share), where=total > 0)
    lower = birth_age.index.to_numpy(np.int64)
    width = np.diff(lower, append=2 * lower[-1] - lower[-2])
    by_gap = np.zeros(150)  # births by the mother's age at the birth, in single years
    by_gap[lower[0] : lower[-1] + width[-1]] = np.repeat(birth_age.to_numpy(float) / width, width)
    rate_tables = {"worker": worker, "student": student} | (person_attributes or {})
    for name, table in rate_tables.items():
        if (table.sum(axis=1) > 1 + 1e-6).any():  # such as counts or percentages
            raise ValueError(f"{name}: the rates of an age and sex add up to more than 1")
    rates = {name: _rates(name, table, zones.index, sexes) for name, table in rate_tables.items()}
    industry_codes, industry_shares = _shares("industry", industry, zones.index)
    car_categories, car_shares = _shares("cars", cars, zones.index)
    bands, income_shares = _shares("income", income, zones.index)
    income_lower = bands.to_numpy(float)
    income_width = np.diff(income_lower, append=income_lower[-1])
    top = (income.sum() if isinstance(income, pd.DataFrame) else income).to_numpy(float)[-2:]
    alpha = np.log1p(top[0] / top[1]) / np.log(income_lower[-1] / income_lower[-2])  # Pareto shape of the top band

    tables = {
        "households": grid.to_flat_index(),
        "age_sex": age_categories.to_flat_index(),
        "relationship": RELATIONSHIPS,
    }
    tables |= {name: codes for name, (codes, *_) in rates.items()}
    tables |= {"industry": industry_codes, "cars": car_categories, "income": bands}
    target = {name: np.zeros((len(ids), len(categories))) for name, categories in tables.items()}
    synthetic = {name: np.zeros((len(ids), len(categories))) for name, categories in tables.items()}
    household_frames, person_frames = [], []
    for z, zone in enumerate(ids):
        n_hh, n_pp = n_households[z], n_persons[z]
        if not n_hh:
            continue

        draws = _draws(seed, zone, "households")
        count = _round(tilted[z], n_hh, draws)
        kind, size = np.repeat(cell_type, count), np.repeat(cell_size, count)
        extra = n_pp - size.sum()
        if extra > 0:
            largest = np.flatnonzero(size == sizes[-1])
            np.add.at(size, draws.choice(largest if largest.size else n_hh, extra), 1)
        while extra < 0:
            above = size > SMALLEST[kind]
            smaller = np.flatnonzero(above if above.any() else size > 1)
            fewer = draws.choice(smaller, min(-extra, smaller.size), replace=False)
            size[fewer] -= 1
            extra += fewer.size
        kind = np.where(size < SMALLEST[kind], np.where(size == 2, COUPLE, LONE), kind)
        kind[(kind == LONE) & (size > 1)] = OTHER
        target["households"][z] = type_shares[z] * n_hh
        size_class = np.searchsorted(sizes, size, "right") - 1
        synthetic["households"][z] = np.bincount(kind * len(sizes) + size_class, minlength=len(grid))

        draws = _draws(seed, zone, "age_sex")
        adults = max(
            _round(np.array([year_shares[z, ~adult].sum(), year_shares[z, adult].sum()]), n_pp, draws)[1],
            HEADS[kind].sum(),
        )
        count = np.zeros(len(year), np.int64)
        count[~adult] = _round(year_shares[z, ~adult], n_pp - adults, draws)
        count[adult] = _round(year_shares[z, adult], adults, draws)
        cell = np.repeat(np.arange(len(year)), count)
        age, sex = year[cell], sex_code[cell]
        target["age_sex"][z] = age_shares[z] * n_pp
        synthetic["age_sex"][z] = np.bincount(category[cell], minlength=len(age_categories))

        # the persons' places: the relationships by age and sex, fitted to the places of each kind and the persons of
        # each age and sex, give the probability of each place given none of those before it
        draws = _draws(seed, zone, "relationship")
        cells, inverse = np.unique(cell, return_inverse=True)
        expected = share[z if len(share) > 1 else 0][cells]
        woman = sex_code[cells] == female
        prior = expected[:, PLACES]
        prior[woman, MAN], prior[~woman, WOMAN] = 0, 0
        prior += 1e-9  # any adult may take any place if need be
        prior[year[cells] < ADULT_AGE, :CHILD] = 0
        n_couples = np.isin(kind, [COUPLE, COUPLE_CHILDREN]).sum()
        heads = [n_couples, n_couples, (kind == LONE).sum(), (kind == ONE_PARENT).sum(), (kind == OTHER).sum()]
        fitted = _fit(prior, np.bincount(inverse), np.array([*heads, np.nan, np.nan]))
        families = np.flatnonzero(np.isin(kind, [COUPLE_CHILDREN, ONE_PARENT]))
        places = size - HEADS[kind]
        n_children = int(np.clip(round(fitted[:, CHILD].sum()), families.size, places[families].sum()))
        later = np.cumsum(fitted[:, ::-1], axis=1)[:, ::-1]
        conditional = np.divide(fitted, later, out=np.zeros_like(fitted), where=later > 0)[inverse]
        place = np.full(n_pp, REST)
        for p, number in enumerate([*heads, n_children]):
            free = np.flatnonzero(place == REST)
            place[free[_pick(conditional[free, p], int(number), draws)]] = p

        member = np.empty(n_pp, np.int64)
        member[place == ALONE] = draws.permutation(np.flatnonzero(kind == LONE))
        men, women, children = (np.flatnonzero(place == p) for p in (MAN, WOMAN, CHILD))
        men, women = men[np.argsort(age[men], kind="stable")], women[np.argsort(age[women], kind="stable")]
        likely = by_gap[np.clip(age[women][:, None] - age[children], 0, by_gap.size - 1)].sum(axis=1)
        with_children = np.zeros(n_couples, bool)
        with_children[_pick(likely + 1e-9, (kind == COUPLE_CHILDREN).sum(), draws)] = True
        home = np.empty(n_couples, np.int64)
        home[with_children] = draws.permutation(np.flatnonzero(kind == COUPLE_CHILDREN))
        home[~with_children] = draws.permutation(np.flatnonzero(kind == COUPLE))
        member[men], member[women] = home, home
        member[place == PARENT] = draws.permutation(np.flatnonzero(kind == ONE_PARENT))
        member[place == ADULT] = draws.permutation(np.flatnonzero(kind == OTHER))

        mother = np.zeros(n_hh, np.int64)
        mother[home] = age[women]
        mother[member[place == PARENT]] = age[place == PARENT]
        likely = by_gap[np.clip(mother[families, None] - age[children], 0, by_gap.size - 1)]
        placed = np.zeros(children.size, bool)
        for f in np.argsort(likely.sum(axis=1), kind="stable"):  # the families with the fewest likely children first
            weight = (likely[f] + 1e-9) * ~placed
            child = draws.choice(children.size, p=weight / weight.sum())
            placed[child], member[children[child]] = True, families[f]
        places[families] -= 1
        for child in draws.permutation(np.flatnonzero(~placed)):
            weight = likely[:, child] * (places[families] > 0)
            if not weight.any():  # it can't be the child of any family with a place left
                place[children[child]] = REST
                continue
            f = draws.choice(families.size, p=weight / weight.sum())
            member[children[child]], places[families[f]] = families[f], places[families[f]] - 1
        member[draws.permutation(np.flatnonzero(place == REST))] = np.repeat(np.arange(n_hh), places)

        order = np.argsort(member, kind="stable")
        member, age, sex, role = member[order], age[order], sex[order], PLACES[place[order]]
        target["relationship"][z] = expected[inverse].sum(axis=0)
        synthetic["relationship"][z] = np.bincount(role, minlength=len(RELATIONSHIPS))

        columns = {}
        for name, (codes, age_bands, sexes, table) in rates.items():
            band, sex_index = np.searchsorted(age_bands, age, "right"), np.searchsorted(sexes, sex)
            probability = table[z if len(table) > 1 else 0][band, sex_index]
            chosen = _systematic(band * len(sexes) + sex_index, probability, _draws(seed, zone, name))
            columns[name] = np.append(codes.to_numpy(), 0)[chosen]
            target[name][z] = probability.sum(axis=0)
            synthetic[name][z] = np.bincount(chosen, minlength=len(codes) + 1)[:-1]

        workers = np.flatnonzero(columns["worker"] > 0)
        draws = _draws(seed, zone, "industry")
        count = _round(industry_shares[z], workers.size, draws)
        industry_column = np.full(n_pp, -1)
        industry_column[workers] = draws.permutation(np.repeat(industry_codes.to_numpy(), count))
        target["industry"][z], synthetic["industry"][z] = industry_shares[z] * workers.size, count

        draws = _draws(seed, zone, "cars")
        count = _round(car_shares[z], n_hh, draws)
        car_column = draws.permutation(np.repeat(car_categories.to_numpy(), count))
        target["cars"][z], synthetic["cars"][z] = car_shares[z] * n_hh, count

        draws = _draws(seed, zone, "income")
        count = _round(income_shares[z], n_hh, draws)
        band = draws.permutation(np.repeat(np.arange(len(income_lower)), count))
        uniform = draws.random(n_hh)
        income_column = np.where(
            band < len(income_lower) - 1,
            income_lower[band] + uniform * income_width[band],
            income_lower[-1] * (1 - uniform) ** (-1 / alpha),
        )
        target["income"][z], synthetic["income"][z] = income_shares[z] * n_hh, count

        first = int(zone) * ZONE_IDS + 1
        household_frames.append(
            pd.DataFrame(
                {
                    "household_id": np.arange(first, first + n_hh),
                    "home_zone_id": np.full(n_hh, zone),
                    "income": income_column,
                    "cars": car_column,
                    "type": np.array(HOUSEHOLD_TYPES)[kind],
                }
            )
        )
        person_frames.append(
            pd.DataFrame(
                {
                    "person_id": np.arange(first, first + n_pp),
                    "household_id": first + member,
                    "PNUM": np.arange(n_pp) - np.searchsorted(member, member) + 1,
                    "age": age,
                    "sex": sex,
                    "relationship": np.array(RELATIONSHIPS)[role],
                    "worker": columns.pop("worker"),
                    "student": columns.pop("student"),
                    "industry": industry_column,
                }
                | columns
            )
        )

    households_out = pd.concat(household_frames, ignore_index=True)
    households_out["cars"] = pd.to_numeric(households_out.cars, downcast="integer")  # int8 where the codes fit
    persons = pd.concat(person_frames, ignore_index=True).astype({"PNUM": np.int16, "age": np.int16})
    small = persons.columns.drop(["person_id", "household_id", "PNUM", "age", "relationship"])
    persons = persons.assign(**{name: pd.to_numeric(persons[name], downcast="integer") for name in small})
    fit = pd.concat(
        {
            name: pd.DataFrame(
                {
                    "target": target[name].sum(axis=0),
                    "synthetic": synthetic[name].sum(axis=0),
                    "rmse": np.sqrt(((synthetic[name] - target[name]) ** 2).mean(axis=0)),
                },
                index=pd.Index(categories),
            )
            for name, categories in tables.items()
        },
        names=["table", "category"],
    )
    return SyntheticPopulation(households_out, persons, fit if given else fit.drop("relationship", level="table"))


def _draws(seed: int, zone: int, table: str) -> np.random.Generator:
    """The random numbers of one table in one zone"""
    return np.random.default_rng([seed, int(zone), zlib.crc32(table.encode())])


def _shares(
    name: str, table: Table, index: pd.Index, categories: pd.Index | None = None
) -> tuple[pd.Index, np.ndarray]:
    """The categories of a table, or `categories`, and their shares in each zone (zones, categories)"""
    if isinstance(table, pd.Series):
        table = pd.DataFrame(np.tile(table.to_numpy(float), (len(index), 1)), index, table.index)
    elif len(missing := index.difference(table.index)):
        raise ValueError(f"{name}: {len(missing)} missing zones, such as {', '.join(map(str, missing[:5]))}")
    if categories is not None:
        table = table.reindex(columns=categories, fill_value=0)
    values = table.loc[index].to_numpy(float)
    total = values.sum(axis=1, keepdims=True)
    every = np.tile(values.sum(axis=0) / values.sum(), (len(index), 1))  # for the zones with an empty row
    return table.columns, np.divide(values, total, out=every, where=total > 0)


def _tilt(shares: np.ndarray, sizes: np.ndarray, mean: np.ndarray) -> np.ndarray:
    """`shares` times exp(theta * size), normalised, with theta for each zone such that the mean size is `mean`: the
    distribution nearest to `shares` in relative entropy that has that mean, found by bisection"""
    low, high = np.full(len(mean), -10.0), np.full(len(mean), 10.0)
    for _ in range(50):
        theta = (low + high) / 2
        tilted = shares * np.exp(theta[:, None] * (sizes - sizes.mean()))
        tilted /= tilted.sum(axis=1, keepdims=True)
        above = tilted @ sizes > mean
        low, high = np.where(above, low, theta), np.where(above, theta, high)
    return tilted


def _fit(prior: np.ndarray, rows: np.ndarray, columns: np.ndarray) -> np.ndarray:
    """`prior` scaled to the totals of its rows and of its columns but those at nan, by iterative proportional fitting:
    the table with those totals nearest to `prior` in relative entropy"""
    fitted = prior
    for _ in range(100):
        total = fitted.sum(axis=0)
        factor = np.divide(columns, total, out=np.zeros_like(total), where=total > 0)
        fitted = fitted * np.where(np.isnan(columns), 1, factor)
        fitted = fitted * (rows / fitted.sum(axis=1))[:, None]
    return fitted


def _pick(weight: np.ndarray, number: int, draws: np.random.Generator) -> np.ndarray:
    """`number` units drawn without replacement, each with a probability in proportion to its weight but no more than
    one: evenly spaced points with a random start along the units in random order (systematic sampling)"""
    if not number:
        return np.zeros(0, np.int64)
    order = draws.permutation(weight.size)
    probability = weight[order] * number / weight.sum()
    while (probability > 1 + 1e-9).any():  # units sure to be drawn, and the others share the rest
        sure = probability >= 1
        rest = probability * (number - sure.sum()) / probability[~sure].sum()
        probability = np.where(sure, 1, rest)
    edges = np.cumsum(probability)
    edges[-1] = number
    return order[np.searchsorted(edges, draws.random() + np.arange(number))]


def _single_years(categories: pd.Index) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each single year of age of the (age, sex) categories, with its sex and category"""
    lower = categories.get_level_values(0).to_numpy(np.int64)
    bounds = np.unique(lower)
    width = np.append(bounds[1:], 2 * bounds[-1] - bounds[-2])[np.searchsorted(bounds, lower)] - lower
    category = np.repeat(np.arange(len(lower)), width)
    year = lower[category] + np.arange(len(category)) - np.repeat(np.cumsum(width) - width, width)
    return year, categories.get_level_values(1).to_numpy()[category], category


def _rates(
    name: str, table: pd.DataFrame, index: pd.Index, age_sexes: np.ndarray
) -> tuple[pd.Index, np.ndarray, np.ndarray, np.ndarray]:
    """The codes, age bands and sexes (those of `age_sexes`) of a rate table, by zone or for the region, and its rates
    (zones or 1, 1 + bands, sexes, codes), whose first band holds the ages below every band, at 0"""
    if table.index.nlevels == 2:
        table, index = pd.concat({0: table}), pd.Index([0])
    elif len(missing := index.difference(table.index.get_level_values(0))):
        raise ValueError(f"{name}: {len(missing)} missing zones, such as {', '.join(map(str, missing[:5]))}")
    bands = np.unique(table.index.get_level_values(1))
    sexes = np.unique(table.index.get_level_values(2))
    if not np.array_equal(sexes, age_sexes):
        codes = ", ".join(map(str, sexes))
        raise ValueError(f"{name}: sex codes {codes}, where age_sex has {', '.join(map(str, age_sexes))}")
    full = pd.MultiIndex.from_product([index, bands, sexes])
    rates = table.reindex(full, fill_value=0).to_numpy(float).reshape(len(index), len(bands), len(sexes), -1)
    return table.columns, bands, sexes, np.pad(rates, ((0, 0), (1, 0), (0, 0), (0, 0)))


def _round(shares: np.ndarray, total: int, draws: np.random.Generator) -> np.ndarray:
    """Whole numbers in proportion to `shares` that add up to `total`, each within one of its expected value: the
    categories take evenly spaced points with a random start (systematic sampling)"""
    if not total:
        return np.zeros(len(shares), np.int64)
    edges = np.floor(np.cumsum(shares) / shares.sum() * total + draws.random())
    edges[-1] = total
    return np.diff(edges, prepend=0).astype(np.int64)


def _systematic(cell: np.ndarray, probability: np.ndarray, draws: np.random.Generator) -> np.ndarray:
    """A category per person, or len(categories) for none, from `probability` (persons, categories), which is the same
    for the persons of a cell: they take, in random order, evenly spaced points with a random start, so the count of
    each category in a cell is within one of its expected value"""
    order = np.lexsort((draws.random(cell.size), cell))
    ordered = cell[order]
    start = draws.random(cell.max(initial=0) + 1)[ordered]
    point = (np.arange(cell.size) - np.searchsorted(ordered, ordered) + start) / np.bincount(cell)[ordered]
    chosen = np.empty(cell.size, np.int64)
    chosen[order] = (point[:, None] >= np.cumsum(probability[order], axis=1)).sum(axis=1)
    return chosen
