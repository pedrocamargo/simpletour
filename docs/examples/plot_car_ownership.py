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
import tempfile

import maps
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from aequilibrae.project.project import Project

from simpletour.examples import create_example
from simpletour.steps import cars

temporary = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)  # removed when the example ends
root = create_example(temporary.name)  # the example's AequilibraE project
model = root / "demand_model"  # the model's files

# %% [markdown]
# ## Coefficients
#
# One value for each of 0, 1, 2 and 3+ cars.

# %%
print((model / "coefficients" / "car_ownership.yml").read_text(encoding="utf-8"))

# %% [markdown]
# ## Run
#
# The model runs from the run module of its project ([setting up a model](../setup.qmd)), which returns the
# model context with what every step filled.

# %%
with Project.open(root) as project:
    ctx = project.run["demand_model"]()

# %% [markdown]
# ## Households by cars
#
# The synthetic population carries the cars of the households it was drawn from, which the model doesn't read in this
# step.

# %%
population = ctx.population
labels = ["0", "1", "2", "3+"]
table = pd.DataFrame(
    {
        "model": np.bincount(ctx.cars, minlength=4) / len(ctx.cars),
        "synthetic population": np.bincount(population.cars_synthetic, minlength=4) / len(ctx.cars),
    },
    index=pd.Index(labels, name="cars"),
)
table.round(3)

# %% [markdown]
# ## By household
#
# Shares by the number of adults and by income quintile.

# %%
adults = np.clip(population.adults, 1, 3)
ranks = pd.Series(population.income).rank(method="first")
quintile = pd.qcut(ranks, 5, labels=["lowest", "second", "middle", "fourth", "highest"])
fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for ax, group, title in ((left, adults, "adults"), (right, quintile, "income quintile")):
    shares = pd.crosstab(group, ctx.cars, normalize="index").rename(columns=dict(enumerate(labels)))
    shares.plot.bar(stacked=True, ax=ax, width=0.8, colormap="viridis")
    ax.set(title=f"Cars by {title}", xlabel="", ylabel="share of households")
    ax.legend(title="cars", fontsize=8, loc="lower right")
fig.tight_layout()

# %% [markdown]
# ## Households without a car

# %%
n_zones = len(ctx.landuse.zone_ids)
households = np.bincount(population.home_zone, minlength=n_zones)
without = np.bincount(population.home_zone[ctx.cars == 0], minlength=n_zones)
share = np.divide(without, households, out=np.full(n_zones, np.nan), where=households > 0)
fig, ax = plt.subplots(figsize=(7, 6), layout="constrained")
maps.zone_map(ax, root, ctx.landuse.zone_ids, share, "Share of households without a car", cmap="magma_r")

# %% [markdown]
# ## A rise in income
#
# Raise every income by 10% and run the step again. The errors are keyed by household, so the only households that
# change are those whose best alternative changed.

# %%
before = ctx.cars.copy()
population.income = population.income * 1.1
cars.run(ctx)
moved = before != ctx.cars
print(f"{moved.sum():,} of {len(before):,} households change")
pd.crosstab(pd.Series(before[moved], name="cars before"), pd.Series(ctx.cars[moved], name="after"))
