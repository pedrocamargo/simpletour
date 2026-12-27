# %% [raw]
# ---
# title: "A population without a sample"
# description: "Draw households and persons from zone totals and Census tables, and see how households are made up."
# categories: [Synthetic populations]
# order: 0
# ---

# %% [markdown]
# Without a travel survey or a census sample to expand, [](`~simpletour.synthesis.synthesise_population`) draws the
# population from each zone's households and persons and a few tables, per zone or for the whole region ([the
# generator](../synthesis/generator.qmd)). Here most tables are counts of the example model's own population, as a
# census would publish them: households by size, cars and income band and persons by age and sex for each zone, and for
# the whole region the rates of work, study and driving licences by age and sex and the workers by industry. How
# households are made up comes from published tables for the whole of Mount Isa: households by type and size and
# persons by relationship in the household from the 2021 Census, and births by the mother's age in Queensland.

# %%
import io
import shutil
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from aequilibrae.project.project import Project

from simpletour.synthesis import synthesise_population

temporary = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)  # removed when the example ends
root = Path(shutil.copytree("mount_isa", Path(temporary.name) / "mount_isa"))  # a copy of the example's project
with Project.open(root) as project:  # the example's own population, which PopulationSim makes
    households, persons = project.run["synthesise_population"]()
persons = persons.merge(households[["household_id", "home_zone_id"]])

# %% [markdown]
# ## The Census's households and families
#
# The Census counts households by size (table G35), and families by type (G29). Split between the types as G29 counts
# families, the households of the SA2 of Mount Isa are:

# %%
TYPES = """type,1,2,3,4,5,6
lone,1779,0,0,0,0,0
couple,0,1340,116,12,1,0
couple_children,0,0,540,692,384,279
one_parent,0,345,228,186,65,30
other,0,262,52,17,0,0"""
types = pd.read_csv(io.StringIO(TYPES), index_col="type").rename(columns=int)
types

# %% [markdown]
# Table G27 counts persons by relationship in the household, age band and sex (0 men, 1 women), and the Queensland
# Government Statistician's Office the births of 2021 by the mother's age: its fertility rates times the women of each
# age at the Census.

# %%
RELATIONSHIP = """age,sex,lone,partner,parent,child,other
0,0,0,0,0,2069,0
0,1,0,0,0,1898,0
15,0,112,168,9,591,223
15,1,73,261,50,480,168
25,0,241,779,20,143,153
25,1,132,950,191,52,143
35,0,153,805,36,39,73
35,1,84,868,177,13,31
45,0,186,624,53,32,63
45,1,105,625,150,14,54
55,0,222,532,37,11,70
55,1,134,470,61,3,63
65,0,109,247,14,0,36
65,1,85,197,33,3,50
75,0,60,101,11,0,21
75,1,59,68,23,0,24
85,0,7,13,6,0,0
85,1,18,4,11,0,0"""
relationship = pd.read_csv(io.StringIO(RELATIONSHIP), index_col=["age", "sex"])
birth_age = pd.Series([1605, 8531, 17401, 21543, 11885, 2253, 122], index=[15, 20, 25, 30, 35, 40, 45])

# %% [markdown]
# ## The tables
#
# Each zone's households by size are split between the types as Mount Isa's are. Households of 6 or more persons are
# one size, the last; the generator gives them the persons left over. Ages come in 5-year bands, and the rates of study
# and licences by single year of age, as school levels follow age closely.

# %%
zones = pd.DataFrame(
    {"households": households.home_zone_id.value_counts(), "persons": persons.home_zone_id.value_counts()}
)
size = households.household_id.map(persons.household_id.value_counts()).clip(upper=6).rename("size")
by_size = pd.crosstab(households.home_zone_id, size)
split = types / types.sum()  # the share of each type in the households of each size
weekly = np.array([0, 400, 800, 1250, 2000, 3000, 4000])  # lower bounds of Census weekly income bands, in AUD
band = weekly[np.searchsorted(weekly * 52, households.income, "right") - 1] * 52


def rates(column: str, age: pd.Series) -> pd.DataFrame:
    """The share of each code of a person column, but 0, by age and sex"""
    return pd.crosstab([age.rename("age"), persons.sex], persons[column], normalize="index").drop(columns=0)


tables: dict = {
    "households": pd.concat({kind: by_size * split.loc[kind] for kind in split.index}, axis=1, names=["type"]),
    "age_sex": pd.crosstab(persons.home_zone_id, [(persons.age.clip(upper=85) // 5 * 5).rename("age"), persons.sex]),
    "relationship": relationship,
    "birth_age": birth_age,
    "worker": rates("worker", persons.age.clip(upper=85) // 5 * 5),
    "student": rates("student", persons.age.clip(upper=85)),
    "industry": persons.industry[persons.worker > 0].value_counts().sort_index(),
    "cars": pd.crosstab(households.home_zone_id, households.cars.clip(upper=3)),
    "income": pd.crosstab(households.home_zone_id, band),
    "person_attributes": {"licence": rates("licence", persons.age.clip(upper=85))},
}
tables["households"].head()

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
# root mean square error of the zones' counts. The targets of relationships and rates are the counts that they give the
# synthetic persons, and those of industry the counts that its shares give the synthetic workers. The households' types
# set how many persons live alone, in couples and as lone parents, so the relationships give way where the two tables
# disagree.

# %%
population.fit.loc[["relationship", "cars", "worker", "licence"]].round(1)

# %% [markdown]
# ## How households are made up
#
# In the example's population, which expands a travel survey of Toowoomba, nearly every household of two persons is
# adults only. Mount Isa's one-parent families are often a parent and one child, so more of them have a child in the
# synthetic population. Children go to parents by their mother's age at their birth, which follows Queensland's births.

# %%
synthetic = population.persons
woman = synthetic.sex == 1
mother = synthetic[(synthetic.relationship == "parent") | ((synthetic.relationship == "partner") & woman)]
children = synthetic[synthetic.relationship == "child"]
at_birth = children.household_id.map(mother.groupby("household_id").age.max()) - children.age


def with_children(people: pd.DataFrame) -> pd.Series:
    """The share of households with a person under 18, by household size"""
    by_household = people.groupby("household_id")
    return (by_household.age.min() < 18).groupby(by_household.size().clip(upper=6)).mean()


fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.5))
shares = pd.DataFrame({"example population": with_children(persons), "synthetic": with_children(synthetic)})
shares.index = [*shares.index[:-1].astype(str), "6+"]
shares.plot.bar(ax=left, rot=0, width=0.8, colormap="viridis")
left.set(title="Households with children", xlabel="persons in the household", ylabel="share of households")
ages = pd.DataFrame(
    {
        "Queensland's births": birth_age / birth_age.sum(),
        "synthetic children": (at_birth // 5 * 5).value_counts(normalize=True).reindex(birth_age.index, fill_value=0),
    }
)
ages.index = [f"{age}-{age + 4}" for age in ages.index]
ages.plot.bar(ax=right, rot=0, width=0.8, colormap="viridis")
right.set(title="Mother's age at the birth", xlabel="years", ylabel="share of children")
fig.tight_layout()

# %% [markdown]
# Work, study and licences still depend on age and sex only, and cars and income on nothing else.

# %% [markdown]
# ## Keyed draws
#
# A zone's draws depend on the seed, the zone and the table only, and its households and persons are numbered within it.
# A new development of 200 households and 500 persons in one zone leaves the households and persons of every other zone
# as they were, with the same ids.

# %%
zone = zones.index[0]
grown = zones.copy()
grown.loc[zone] += [200, 500]
again = synthesise_population(grown, **tables, seed=1)


def elsewhere(result) -> pd.DataFrame:
    """The persons outside the zone, with their households' attributes"""
    people = result.persons.merge(result.households, on="household_id")
    return people[people.home_zone_id != zone].reset_index(drop=True)


print(f"other zones unchanged: {elsewhere(population).equals(elsewhere(again))}")

# %% [markdown]
# `write` saves `synthetic_households.parquet` and `synthetic_persons.parquet`, in the layout that PopulationSim writes
# and ActivitySim reads, which is the model's: `household_id`, `home_zone_id`, `person_id` and `PNUM`, the person's
# number in the household. The settings' `inputs` name the files that a model reads.

# %%
population.write(root / "synthetic")
