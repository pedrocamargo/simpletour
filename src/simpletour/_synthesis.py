"""A synthetic population without a sample: households and persons drawn from zone totals and marginal tables.

Persons are drawn from each zone's distributions and grouped into households by a rule, as in the sample-free methods
of Gargiulo et al. (2010) and Barthelemy and Toint (2013): every household has an adult. Whatever the tables don't tie
together is drawn independently.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ADULT_AGE = 18

Table = pd.DataFrame | pd.Series


@dataclass
class SyntheticPopulation:
    """Households and persons in simpletour's columns, and their fit to the tables they were drawn from

    Attributes
    ----------
    households : DataFrame
        `household_id`, `home_zone`, `income` and `cars`.
    persons : DataFrame
        `person_id`, `household_id`, `age`, `sex`, `worker`, `student`, `industry` and a column per person attribute.
    fit : DataFrame
        Indexed by table and category: `target` and `synthetic`, the totals over all zones, and `rmse`, the root mean
        square difference of the zones' counts. The targets of rate tables are the expected counts of the synthetic
        persons, and those of industry the shares of the synthetic workers.
    """

    households: pd.DataFrame
    persons: pd.DataFrame
    fit: pd.DataFrame

    def write(self, folder: str | Path) -> None:
        """Writes households.parquet and persons.parquet into `folder`"""
        self.households.to_parquet(Path(folder) / "households.parquet", index=False)
        self.persons.to_parquet(Path(folder) / "persons.parquet", index=False)


def synthesise_population(
    zones: pd.DataFrame,
    *,
    household_size: Table,
    age_sex: Table,
    worker: pd.DataFrame,
    student: pd.DataFrame,
    industry: Table,
    cars: Table,
    income: Table,
    person_attributes: dict[str, pd.DataFrame] | None = None,
    seed: int = 0,
) -> SyntheticPopulation:
    """Households and persons drawn from zone totals and tables, without a sample

    Every zone gets exactly its households and persons. The household sizes of a zone are tilted to its persons per
    household; each household gets an adult, and the zone's other persons are dealt at random to the places left, so
    no household is without an adult. Worker, student and the other person attributes come from rates by age and sex,
    industry for the workers, and cars and income for the households, each drawn independently. Counts come from
    systematic sampling, within one of their expected values. A zone's draws are keyed by the seed, the zone and the
    table, so the same inputs give the same population and a zone's population doesn't depend on other zones' totals.

    Tables of households or persons by category are counts or shares, either a DataFrame indexed by zone id with a
    column per category, for each zone, or a Series indexed by category, for the whole region. A zone with an empty row
    takes the distribution of all zones. Rate tables are indexed by (age, sex) for the whole region or by (zone, age,
    sex) for each zone, where age is the lower bound of a band that ends where the next begins; they have a column per
    code, holding the share of the band's persons with that code. Persons younger than every band, or not drawn, get 0.

    Parameters
    ----------
    zones : DataFrame
        Indexed by zone id, with integer columns `households` and `persons`, persons at least as many as households.
    household_size : DataFrame or Series
        Households by number of persons, the categories 1, 2, ..., k, the last meaning k or more. The tilt counts the
        last at its mean size, with sizes beyond k falling off geometrically by the ratio of the two classes before it
        over all zones; its households take the persons left after rounding.
    age_sex : DataFrame or Series
        Persons by age band and sex, the categories (age, sex) pairs: the lower bound of the band in years, the last
        band as wide as the one before, and the sex code that the persons take. Ages are uniform within a band.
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

    size_categories, size_shares = _shares(household_size, zones.index)
    sizes = size_categories.to_numpy(np.int64)
    by_size = (household_size.sum() if isinstance(household_size, pd.DataFrame) else household_size).to_numpy(float)
    ratio = by_size[-2] / by_size[-3]  # beyond the last class, households fall off geometrically by this ratio
    mean_size = np.append(sizes[:-1], sizes[-1] + ratio / (1 - ratio))
    tilted = _tilt(size_shares, mean_size, n_persons / np.maximum(n_households, 1))
    age_categories, age_shares = _shares(age_sex, zones.index)
    year, sex_code, category = _single_years(age_categories)
    year_shares = age_shares[:, category] / np.bincount(category)[category]
    adult = year >= ADULT_AGE
    rates = {"worker": _rates(worker, zones.index), "student": _rates(student, zones.index)}
    rates |= {name: _rates(table, zones.index) for name, table in (person_attributes or {}).items()}
    industry_codes, industry_shares = _shares(industry, zones.index)
    car_categories, car_shares = _shares(cars, zones.index)
    bands, income_shares = _shares(income, zones.index)
    lower = bands.to_numpy(float)
    width = np.diff(lower, append=lower[-1])
    top = (income.sum() if isinstance(income, pd.DataFrame) else income).to_numpy(float)[-2:]
    alpha = np.log1p(top[0] / top[1]) / np.log(lower[-1] / lower[-2])  # Pareto shape of the top band

    tables = {"household_size": size_categories, "age_sex": age_categories.to_flat_index()}
    tables |= {name: codes for name, (codes, *_) in rates.items()}
    tables |= {"industry": industry_codes, "cars": car_categories, "income": bands}
    target = {name: np.zeros((len(ids), len(categories))) for name, categories in tables.items()}
    synthetic = {name: np.zeros((len(ids), len(categories))) for name, categories in tables.items()}
    households, persons, offset = [], [], 0
    for z, zone in enumerate(ids):
        n_hh, n_pp = n_households[z], n_persons[z]
        if not n_hh:
            continue

        draws = _draws(seed, zone, "household_size")
        size = np.repeat(sizes, _round(tilted[z], n_hh, draws))
        extra = n_pp - size.sum()
        if extra > 0:
            largest = np.flatnonzero(size == sizes[-1])
            np.add.at(size, draws.choice(largest if largest.size else n_hh, extra), 1)
        while extra < 0:
            fewer = draws.choice(np.flatnonzero(size > 1), min(-extra, (size > 1).sum()), replace=False)
            size[fewer] -= 1
            extra += fewer.size
        target["household_size"][z] = size_shares[z] * n_hh
        synthetic["household_size"][z] = np.bincount(np.searchsorted(sizes, size, "right") - 1, minlength=len(sizes))

        draws = _draws(seed, zone, "age_sex")
        adults = max(
            _round(np.array([year_shares[z, ~adult].sum(), year_shares[z, adult].sum()]), n_pp, draws)[1], n_hh
        )
        count = np.zeros(len(year), np.int64)
        count[~adult] = _round(year_shares[z, ~adult], n_pp - adults, draws)
        count[adult] = _round(year_shares[z, adult], adults, draws)
        cell = np.repeat(np.arange(len(year)), count)
        target["age_sex"][z] = age_shares[z] * n_pp
        synthetic["age_sex"][z] = np.bincount(category[cell], minlength=len(age_categories))

        # an adult for each household, then the other persons dealt at random to the places left
        draws = _draws(seed, zone, "households")
        heads = draws.choice(np.flatnonzero(adult[cell]), n_hh, replace=False)
        rest = np.ones(n_pp, bool)
        rest[heads] = False
        household = np.concatenate([np.arange(n_hh), np.repeat(np.arange(n_hh), size - 1)])
        order = np.argsort(household, kind="stable")
        cell = cell[np.concatenate([heads, draws.permutation(np.flatnonzero(rest))])[order]]
        age, sex = year[cell], sex_code[cell]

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
        band = draws.permutation(np.repeat(np.arange(len(lower)), count))
        uniform = draws.random(n_hh)
        income_column = np.where(
            band < len(lower) - 1, lower[band] + uniform * width[band], lower[-1] * (1 - uniform) ** (-1 / alpha)
        )
        target["income"][z], synthetic["income"][z] = income_shares[z] * n_hh, count

        households.append(pd.DataFrame({"home_zone": np.full(n_hh, zone), "income": income_column, "cars": car_column}))
        persons.append(
            pd.DataFrame(
                {
                    "household_id": household[order] + offset + 1,
                    "age": age,
                    "sex": sex,
                    "worker": columns.pop("worker"),
                    "student": columns.pop("student"),
                    "industry": industry_column,
                }
                | columns
            )
        )
        offset += n_hh

    households = pd.concat(households, ignore_index=True).astype({"cars": np.int8})
    households.insert(0, "household_id", np.arange(1, len(households) + 1))
    persons = pd.concat(persons, ignore_index=True)
    persons = persons.astype({"age": np.int16} | dict.fromkeys(persons.columns[2:], np.int8))
    persons.insert(0, "person_id", np.arange(1, len(persons) + 1))
    fit = pd.concat(
        {
            name: pd.DataFrame(
                {
                    "target": target[name].sum(axis=0),
                    "synthetic": synthetic[name].sum(axis=0),
                    "rmse": np.sqrt(((synthetic[name] - target[name]) ** 2).mean(axis=0)),
                },
                index=categories,
            )
            for name, categories in tables.items()
        },
        names=["table", "category"],
    )
    return SyntheticPopulation(households, persons, fit)


def _draws(seed: int, zone: int, table: str) -> np.random.Generator:
    """The random numbers of one table in one zone"""
    return np.random.default_rng([seed, int(zone), zlib.crc32(table.encode())])


def _shares(table: Table, index: pd.Index) -> tuple[pd.Index, np.ndarray]:
    """The categories of a table and their shares in each zone (zones, categories)"""
    if isinstance(table, pd.Series):
        table = pd.DataFrame(np.tile(table.to_numpy(float), (len(index), 1)), index, table.index)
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


def _single_years(categories: pd.Index) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each single year of age of the (age, sex) categories, with its sex and category"""
    lower = categories.get_level_values(0).to_numpy(np.int64)
    bounds = np.unique(lower)
    width = np.append(bounds[1:], 2 * bounds[-1] - bounds[-2])[np.searchsorted(bounds, lower)] - lower
    category = np.repeat(np.arange(len(lower)), width)
    year = lower[category] + np.arange(len(category)) - np.repeat(np.cumsum(width) - width, width)
    return year, categories.get_level_values(1).to_numpy()[category], category


def _rates(table: pd.DataFrame, index: pd.Index) -> tuple[pd.Index, np.ndarray, np.ndarray, np.ndarray]:
    """The codes, age bands and sexes of a rate table, and its rates (zones or 1, 1 + bands, sexes, codes), whose first
    band holds the ages below every band, at 0"""
    if table.index.nlevels == 2:
        table, index = pd.concat({0: table}), pd.Index([0])
    bands = np.unique(table.index.get_level_values(1))
    sexes = np.unique(table.index.get_level_values(2))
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
