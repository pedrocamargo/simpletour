# %% [raw]
# ---
# title: "Elasticities"
# description: "How the tours, trips and distances of a model respond to car times and costs."
# categories: [Full example]
# order: 3
# ---

# %% [markdown]
# [`DemandModel.elasticities`](`~simpletour.DemandModel.elasticities`) changes one input of a model that has run by
# 10%, makes the short-term choices again and reports the arc elasticity of the tours, trips and distances of each mode,
# `ln(scenario / base) / ln(1.1)`. The skims stay fixed, so these are the demand model's own responses, without the
# change of congestion. A test with feedback is a scenario run and [`compare`](`~simpletour.compare`)
# ([scenarios](../concepts/scenarios.qmd)).
#
# There are seven tests: car time, operating cost, tolls, parking costs, transit fares, in-vehicle time and waits. Those
# of what a model doesn't have are skipped. The example has no public transport, tolls or paid parking, so two apply:
# car time and operating cost.

# %%
import shutil
import tempfile
from pathlib import Path

import pandas as pd
from aequilibrae.project.project import Project

temporary = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)  # removed when the example ends
root = Path(shutil.copytree("mount_isa", Path(temporary.name) / "mount_isa"))  # a copy of the example's project

# %% [markdown]
# ## The base run
#
# A run of the model in its project ([a full run](aequilibrae_project.ipynb)), which returns it with the averaged skims
# of its last iteration. Its share of tours by mode:

# %%
with Project.open(root) as project:
    model = project.run["demand_model"]()
model.tours["mode"].value_counts(normalize=True, sort=False).round(3)

# %% [markdown]
# ## The short run
#
# The usual locations, work from home and the cars are held. The elasticities of trips:

# %%
table = model.elasticities()
trips = table[table.measure == "trips"].pivot(index="mode", columns="test", values="elasticity")
trips.round(3)

# %%
# thumbnail: 1
ax = trips.drop(index="all").plot.barh(figsize=(8, 4), width=0.8)
ax.axvline(0, color="grey", linewidth=0.8)
_ = ax.set(title="Elasticity of trips", xlabel="elasticity", ylabel="")

# %% [markdown]
# The counts are whole trips, so the elasticities of modes with few trips are rough. The coefficients are transferred,
# not estimated, so compare a calibrated model with the published ranges of the
# [scenarios](../concepts/scenarios.qmd#published-ranges) page. In an AequilibraE project, the `elasticities` function
# of the [run module](../setup.qmd#run-module) does the same on the skims of the last run and writes the table to
# `demand_results/elasticities.csv`.
#
# The distances travelled by all modes, and by vehicle, by test:

# %%
distances = table[(table["mode"] == "all") & table.measure.isin(["person_km", "vehicle_km"])]
distances.pivot(index="test", columns="measure", values="elasticity").round(3)

# %% [markdown]
# ## The long run
#
# With `long_term=True`, each test also makes the usual locations, work from home and the cars again. Here travel times
# and costs barely move them, as the commute's logsum coefficient is 0 and car ownership has no accessibility terms.
# The vehicle kilometres of the two runs:

# %%
long_run = model.elasticities(long_term=True)
both = pd.concat([table.assign(run="short"), long_run.assign(run="long")])
vehicle_km = both[(both.measure == "vehicle_km") & (both["mode"] == "all")]
vehicle_km.pivot(index="test", columns="run", values="elasticity")[["short", "long"]].round(3)
