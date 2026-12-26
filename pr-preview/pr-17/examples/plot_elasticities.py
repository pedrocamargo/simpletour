# %% [raw]
# ---
# title: "Elasticities"
# description: "How the trips and distances of a city with transit respond to times, costs, tolls, parking and fares."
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
# This example runs on the medium city, a generated model that ships with its skims: bus, light rail and rail,
# park-and-ride, kiss-and-ride and bike-and-ride, a cordon toll and paid parking, so that all seven tests apply.

# %%
import tempfile

import pandas as pd

from simpletour import DemandModel
from simpletour.examples import create_medium_city

temporary = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)  # removed when the example ends
settings = create_medium_city(temporary.name)  # the settings file of the medium city

# %% [markdown]
# ## The base run
#
# The model takes the skims that come with it ([saved skims](../files/skims.qmd#saved-skims)) and runs. Its share of
# tours by mode:

# %%
model = DemandModel(settings)
model.skims.load(settings.parent / "skims")
model.run()
model.tours["mode"].value_counts(normalize=True, sort=False).round(3)

# %% [markdown]
# ## The short run
#
# The usual locations, work from home and the cars are held. Each test changes one input: car time, operating cost,
# tolls, parking costs, transit fares, in-vehicle time and waits. The elasticities of trips:

# %%
table = model.elasticities()
trips = table[table.measure == "trips"].pivot(index="mode", columns="test", values="elasticity")
trips.round(3)

# %%
# thumbnail: 1
ax = trips.drop(index="all").plot.barh(figsize=(8, 7), width=0.8)
ax.axvline(0, color="grey", linewidth=0.8)
_ = ax.set(title="Elasticity of trips", xlabel="elasticity", ylabel="")

# %% [markdown]
# The counts are whole trips, so the elasticities of modes with few trips are rough. The coefficients are transferred,
# not estimated, so compare a calibrated model with the published ranges of the
# [scenarios](../concepts/scenarios.qmd#published-ranges) page. In an AequilibraE project, the `elasticities` function
# of the [run module](../setup.qmd#run-module) does the same on the skims of the last run and writes the table to
# `demand_results/elasticities.csv`.
#
# Car kilometres against car time and cost, and transit trips against fares and times, by test:

# %%
car_km = table[(table.measure == "vehicle_km") & (table["mode"] == "all")].set_index("test").elasticity
transit = trips.loc[["bus", "light_rail", "rail"]].sum(axis=0) / 3
pd.DataFrame({"vehicle km, all modes": car_km, "transit trips, mean of the three": transit}).round(3)

# %% [markdown]
# ## The long run
#
# With `long_term=True`, each test also makes the usual locations, work from home and the cars again:

# %%
long_run = model.elasticities(long_term=True)
both = pd.concat([table.assign(run="short"), long_run.assign(run="long")])
all_modes = both[(both.measure == "trips") & (both["mode"] == "all")]
all_modes.pivot(index="test", columns="run", values="elasticity")[["short", "long"]].round(3)
