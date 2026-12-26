# %% [raw]
# ---
# title: "Elasticities"
# description: "How the model's trips and car distances respond to road times and car operating costs."
# categories: [Full example]
# order: 3
# ---

# %% [markdown]
# [`simpletour.elasticities`](`~simpletour.elasticities`) changes one input of a model that has run by 10%, makes the
# short-term choices again and reports the arc elasticity of the tours, trips and distances of each mode,
# `ln(scenario / base) / ln(1.1)`. The skims stay fixed, so these are the demand model's own responses, without the
# change of congestion. A test with feedback is a scenario run and [`compare`](`~simpletour.compare`)
# ([scenarios](../concepts/scenarios.qmd)).

# %%
import tempfile

import pandas as pd
from aequilibrae.project.project import Project

import simpletour
from simpletour.examples import create_example

temporary = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)  # removed when the example ends
root = create_example(temporary.name)  # the example's AequilibraE project

# %% [markdown]
# ## The base run

# %%
with Project.open(root) as project:
    model = project.run["demand_model"]()

# %% [markdown]
# ## The short run
#
# The [run module](../setup.qmd#run-module)'s `elasticities` takes the model with the skims of the last run, makes its
# choices and writes the table to `demand_results/elasticities.csv`:
#
# ```python
# model = last_run(folder, settings_path)
# model.run()
# table = simpletour.elasticities(model)
# ```
#
# The usual locations, work from home and the cars are held. The example has no public transport, tolls or parking
# charges, so only the car time and car cost tests apply.

# %%
with Project.open(root) as project:
    table = project.run["elasticities"]()
table.pivot(index=["measure", "test"], columns="mode", values="elasticity").round(3)

# %% [markdown]
# The counts are whole trips, so the elasticities of modes with few trips in this small model are rough.
#
# The car kilometres respond to car cost far less than the published ranges of the
# [scenarios](../concepts/scenarios.qmd#published-ranges) page, at about -0.03. Those ranges are of long-run
# responses with congestion settled, and the example's coefficients are transferred, not calibrated, in a small
# town of short car trips without public transport: compare a calibrated model, with feedback, against them.

# %%
trips = table[table.measure == "trips"].pivot(index="mode", columns="test", values="elasticity")
ax = trips.plot.barh(figsize=(8, 4), width=0.8)
ax.axvline(0, color="grey", linewidth=0.8)
_ = ax.set(title="Elasticity of trips", xlabel="elasticity", ylabel="")

# %% [markdown]
# ## The long run
#
# With `long_term=True`, each test also makes the usual locations, work from home and the cars again, here on the model
# that the base run returned. In this example the usual work locations don't respond to travel times
# (`commute.logsum` is 0), so the two runs are close:

# %%
long_run = simpletour.elasticities(model, long_term=True)
both = pd.concat([table.assign(run="short"), long_run.assign(run="long")])
trips = both[both.measure == "trips"].pivot(index=["test", "mode"], columns="run", values="elasticity")
trips[["short", "long"]].round(3)
