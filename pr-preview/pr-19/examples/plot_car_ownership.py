# %% [raw]
# ---
# title: "Car ownership"
# description: "Households choose 0 to 3+ cars; compare with the synthetic population and raise incomes."
# categories: [Step by step]
# order: 3
# ---

# %% [markdown]
# Each household chooses 0, 1, 2 or 3 or more cars by a multinomial logit on its composition and income, the density of
# its zone, the logsums of its workers' commutes and the shopping accessibility of its home.

# %%
import shutil
import sys
import tempfile
from pathlib import Path

import maps
import matplotlib.pyplot as plt
import pandas as pd
import yaml
from aequilibrae.project.project import Project

temporary = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)  # removed when the example ends
root = Path(shutil.copytree("mount_isa", Path(temporary.name) / "mount_isa"))  # a copy of the example's project
files = root / "demand_model"  # the demand model's files
sys.path.insert(0, str(root))  # for the run module
from run.simpletour_aequilibrae import last_run  # noqa: E402  # ty: ignore

# %% [markdown]
# The coefficients, one value for each of 0, 1, 2 and 3+ cars, are those of
# [`car_ownership.yml`](../files/car-ownership.qmd), whose page prints the example's.

# %% [markdown]
# ## Run
#
# The model runs from the run module of its project ([setting up a model](../setup.qmd)), which returns the
# `DemandModel`. Its `households` are the synthetic households with their cars and car sufficiency.

# %%
with Project.open(root) as project:
    model = project.run["demand_model"]()
model.households.head()

# %% [markdown]
# ## Households by cars
#
# The synthetic population carries the cars of the households it was drawn from, which the model doesn't read in this
# step.

# %%
inputs = pd.read_parquet(root / "demand_results" / "households.parquet")  # the synthetic population of the run
persons = pd.read_parquet(root / "demand_results" / "persons.parquet")
households = inputs.merge(model.households, on="household_id", suffixes=("_synthetic", ""))
labels = ["0", "1", "2", "3+"]
table = pd.DataFrame(
    {
        "model": households.cars.value_counts(normalize=True),
        "synthetic population": households.cars_synthetic.clip(upper=3).value_counts(normalize=True),
    }
).sort_index()
table.index = pd.Index(labels, name="cars")
table.round(3)

# %% [markdown]
# ## By household
#
# Shares by the number of adults and by income quintile.

# %%
adults = (persons.age >= 18).groupby(persons.household_id).sum()
households["adults"] = adults.loc[households.household_id].clip(1, 3).to_numpy()
ranks = households.income.rank(method="first")
households["quintile"] = pd.qcut(ranks, 5, labels=["lowest", "second", "middle", "fourth", "highest"])
fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for ax, group, title in ((left, "adults", "adults"), (right, "quintile", "income quintile")):
    shares = pd.crosstab(households[group], households.cars, normalize="index")
    shares.rename(columns=dict(enumerate(labels))).plot.bar(stacked=True, ax=ax, width=0.8, colormap="viridis")
    ax.set(title=f"Cars by {title}", xlabel="", ylabel="share of households")
    ax.legend(title="cars", fontsize=8, loc="lower right")
fig.tight_layout()

# %% [markdown]
# ## Households without a car

# %%
share = (households.cars == 0).groupby(households.home_zone_id).mean().reindex(model.zone_ids)
fig, ax = plt.subplots(figsize=(7, 6), layout="constrained")
maps.zone_map(ax, root, model.zone_ids, share.to_numpy(), "Share of households without a car", cmap="magma_r")

# %% [markdown]
# ## A rise in income
#
# Raise every income by 10% and run the model again on the same skims, those that the run saved. The errors are keyed by
# household, so the only households that change cars are those whose best alternative changed.

# %%
inputs.assign(income=inputs.income * 1.1).to_parquet(root / "demand_results" / "households_richer.parquet")
settings = yaml.safe_load((files / "settings.yml").read_text(encoding="utf-8"))
settings["inputs"]["households"] = "../demand_results/households_richer.parquet"
_ = (files / "settings_richer.yml").write_text(yaml.safe_dump(settings, sort_keys=False), encoding="utf-8")


def run(settings_file):
    """A run of the demand model on the skims of the run above"""
    demand_model = last_run(root, files / settings_file)
    demand_model.run()
    return demand_model


before = run("settings.yml").households.cars
after = run("settings_richer.yml").households.cars
moved = before != after
print(f"{moved.sum():,} of {len(before):,} households change")
pd.crosstab(before[moved].rename("cars before"), after[moved].rename("after"))
