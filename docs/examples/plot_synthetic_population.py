# %% [raw]
# ---
# title: "A population without a sample"
# description: "Draw households and persons from zone totals and tables, check the fit and see what independence costs."
# categories: [Model inputs]
# order: 0
# ---

# %% [markdown]
# Without a travel survey or a census sample to expand, [](`~simpletour.synthesise_population`) draws the population
# from each zone's households and persons and a few tables, per zone or for the whole region ([populations when data are
# scarce](../concepts/populations.qmd)). Here the tables are counts of the example model's own population, as a census
# would publish them: households by size, cars and income band and persons by age and sex for each zone; and for the
# whole region, the rates of work, study and driving licences by age and sex, and the workers by industry.

# %%
import tempfile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from simpletour import synthesise_population
from simpletour.examples import create_example

temporary = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)  # removed when the example ends
inputs = create_example(temporary.name) / "demand_model" / "inputs"
households = pd.read_parquet(inputs / "households.parquet")
persons = pd.read_parquet(inputs / "persons.parquet").merge(households[["household_id", "home_zone"]])

# %% [markdown]
# ## The tables
#
# Households of 6 or more persons are one category, the last; the generator gives them the persons left over. Ages come
# in 5-year bands, and the rates of study and licences by single year of age, as school levels follow age closely.

# %%
zones = pd.DataFrame({"households": households.home_zone.value_counts(), "persons": persons.home_zone.value_counts()})
size = households.household_id.map(persons.household_id.value_counts()).clip(upper=6)
weekly = np.array([0, 400, 800, 1250, 2000, 3000, 4000])  # lower bounds of Census weekly income bands, in AUD
band = weekly[np.searchsorted(weekly * 52, households.income, "right") - 1] * 52


def rates(column: str, age: pd.Series) -> pd.DataFrame:
    """The share of each code of a person column, but 0, by age and sex"""
    return pd.crosstab([age.rename("age"), persons.sex], persons[column], normalize="index").drop(columns=0)


tables = {
    "household_size": pd.crosstab(households.home_zone, size),
    "age_sex": pd.crosstab(persons.home_zone, [(persons.age.clip(upper=85) // 5 * 5).rename("age"), persons.sex]),
    "worker": rates("worker", persons.age.clip(upper=85) // 5 * 5),
    "student": rates("student", persons.age.clip(upper=85)),
    "industry": persons.industry[persons.worker > 0].value_counts().sort_index(),
    "cars": pd.crosstab(households.home_zone, households.cars.clip(upper=3)),
    "income": pd.crosstab(households.home_zone, band),
    "person_attributes": {"licence": rates("licence", persons.age.clip(upper=85))},
}
tables["worker"].loc[15:25].round(3)

# %% [markdown]
# ## The population

# %%
population = synthesise_population(zones, **tables, seed=1)
print(f"{len(population.households):,} households, {len(population.persons):,} persons")
population.persons.head()

# %% [markdown]
# ## Fit to the tables
#
# Households and persons match in every zone. `fit` has, for each table and category, the totals over the zones and the
# root mean square error of the zones' counts. The targets of rates are the counts that they give the synthetic
# persons, and those of industry the counts that its shares give the synthetic workers.

# %%
population.fit.loc[["household_size", "cars", "worker", "student", "licence"]].round(1)

# %% [markdown]
# ## What independence costs
#
# The tables tell how many households have each size and how many persons are children, but not which households the
# children live in. Each household gets an adult, and the generator then spreads the children alike over the places
# left, so they live in households of two persons as often, per place, as in households of five. In the example's
# population, which expands a travel survey, nearly every household of two persons is adults only, and nearly every
# household of four or more has children.

# %%
synthetic = population.persons.merge(population.households, on="household_id")


def with_children(people: pd.DataFrame) -> pd.Series:
    """The share of households with a person under 18, by household size"""
    by_household = people.groupby("household_id")
    return (by_household.age.min() < 18).groupby(by_household.size().clip(upper=6)).mean()


fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.5))
table = tables["household_size"].sort_index()
synthetic_size = population.households.household_id.map(population.persons.household_id.value_counts()).clip(upper=6)
counts = pd.crosstab(population.households.home_zone, synthetic_size)
left.scatter(table.to_numpy().ravel(), counts.reindex_like(table).to_numpy().ravel(), s=12)
left.axline((0, 0), slope=1, color="grey", linewidth=0.8)
left.set(title="Households by size and zone", xlabel="table", ylabel="synthetic")
shares = pd.DataFrame({"example population": with_children(persons), "synthetic": with_children(synthetic)})
shares.index = [*shares.index[:-1].astype(str), "6+"]
shares.plot.bar(ax=right, rot=0, width=0.8, colormap="viridis")
right.set(title="Households with children", xlabel="persons in the household", ylabel="share of households")
fig.tight_layout()

# %% [markdown]
# Model results that depend on how households are made up, such as escort tours or cars for each adult, inherit this.
# Where a sample exists, expanding it with PopulationSim keeps that structure.

# %% [markdown]
# ## Keyed draws
#
# A zone's draws depend on the seed, the zone and the table only. A new development of 200 households and 500 persons
# in one zone leaves the households and persons of every other zone as they were.

# %%
zone = zones.index[0]
grown = zones.copy()
grown.loc[zone] += [200, 500]
again = synthesise_population(grown, **tables, seed=1)


def elsewhere(result) -> pd.DataFrame:
    """The persons outside the zone, with their households' attributes, without the ids"""
    people = result.persons.merge(result.households, on="household_id")
    return people[people.home_zone != zone].drop(columns=["person_id", "household_id"]).reset_index(drop=True)


print(f"other zones unchanged: {elsewhere(population).equals(elsewhere(again))}")

# %% [markdown]
# `write` saves `households.parquet` and `persons.parquet`, the files that the settings' `inputs` name.

# %%
population.write(inputs)
