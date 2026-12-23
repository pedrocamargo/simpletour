# %% [raw]
# ---
# title: "A full run on an AequilibraE project"
# description: "The model in its project: settings, run module, the demand and assignment loop and link flows."
# categories: [Full example]
# order: 1
# ---

# %% [markdown]
# The whole model on its AequilibraE project: the seven demand steps and the assignment of every period's car trips,
# repeated until the road times and the demand settle. The project holds the model: its code in the run module,
# listed in `parameters.yml`, and its files in `demand_model/` ([setting up a model](../setup.qmd)).

# %%
import logging
import sys
import tempfile

import geopandas as gpd
import maps
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from aequilibrae.project.project import Project

from simpletour import terms
from simpletour.examples import create_example

temporary = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)  # removed when the example ends
root = create_example(temporary.name)  # the example's AequilibraE project
model = root / "demand_model"  # the model's files

# %% [markdown]
# The project's folder, and that of the model's files:

# %%
sorted(path.relative_to(root).as_posix() for path in [*root.iterdir(), *model.iterdir()])

# %% [markdown]
# ## Settings
#
# Paths are relative to the settings file.

# %%
print((model / "settings.yml").read_text(encoding="utf-8"))

# %% [markdown]
# ## Inputs
#
# The land use has a row per zone. Households and persons are the synthetic population.

# %%
pd.read_parquet(model / "inputs" / "landuse.parquet").head().T

# %%
households = pd.read_parquet(model / "inputs" / "households.parquet")
persons = pd.read_parquet(model / "inputs" / "persons.parquet")
print(f"{len(households):,} households, {len(persons):,} persons")
households.head()

# %%
persons.head()

# %% [markdown]
# ## The project
#
# The road network carries the zone centroids, whose node ids are the zone ids.

# %%
project = Project.open(root)
links = project.tables.links.data
links.link_type.value_counts()

# %% [markdown]
# ## Run
#
# The run module, `run/__init__.py`, is the model's code:

# %%
print((root / "run" / "__init__.py").read_text(encoding="utf-8"))

# %% [markdown]
# `parameters.yml` lists its functions under `run`, with their arguments:

# %%
print(yaml.safe_dump({"run": project.parameters["run"]}, sort_keys=False))

# %% [markdown]
# `project.run` gives these functions, with the project and the arguments applied. `demand_model` runs the model and
# returns its context.

# %%
log = logging.getLogger("simpletour")
log.setLevel(logging.INFO)
handler = logging.StreamHandler(sys.stdout)
handler.addFilter(lambda record: not str(record.msg).startswith("%s: %.2f"))  # leaves out the time of each step
log.addHandler(handler)

ctx = project.run["demand_model"]()

# %% [markdown]
# ## Convergence
#
# Each iteration assigns the car trips of every period, with any external traffic, and averages the new road times into
# the skims (MSA). The loop stops once both changes are below the thresholds of `feedback`.

# %%
output = ctx.settings.output_folder
pd.read_csv(output / "convergence.csv").set_index("iteration").round(5)

# %% [markdown]
# ## Outputs
#
# The [outputs example](outputs.ipynb) reads each of these files.

# %%
sorted(path.name for path in output.iterdir())

# %%
tours, trips = ctx.tours, ctx.trips
purposes, modes = np.array(ctx.settings.purposes), np.array(terms.MODES)
print(f"{len(ctx.population.person_id):,} persons: {len(tours):,} tours, {len(trips):,} trips")
shares = pd.crosstab(purposes[tours.purpose], modes[tours.mode], normalize="index", margins=True, margins_name="all")
(100 * shares).reindex([*purposes, "all"]).round(1).rename_axis(index="purpose", columns="mode")

# %%
names = np.array([period.name for period in ctx.settings.periods])
by_period = pd.crosstab(names[trips.period], modes[trips.mode]).reindex(names)
ax = by_period.plot.bar(stacked=True, figsize=(9, 4), width=0.8, colormap="tab10")
ax.set(title="Trips by period and mode", xlabel="", ylabel="trips")
_ = ax.legend(title="", fontsize=8)

# %% [markdown]
# ## Link flows
#
# The link flows of each period's last assignment add up to daily volumes, of the residents' cars and of the external
# vehicle classes.

# %%
classes = ["car", *ctx.settings.aequilibrae["road"].get("background", {}).get("cores", {})]
daily = sum(
    pd.read_parquet(output / f"link_flows_{name}.parquet")[[f"{c}_tot" for c in classes]].sum(axis=1) for name in names
)
project.close()

# %%
# thumbnail: 2
roads = gpd.GeoDataFrame(links.set_index("link_id").assign(vehicles=daily)).dropna(subset="vehicles")
roads = roads[roads.link_type != "centroid_connector"].sort_values("vehicles")
fig, ax = plt.subplots(figsize=(9, 9), layout="constrained")
_ = maps.base_map(ax, root, ctx.landuse.zone_ids, "Vehicles per day")
width = 0.3 + 4 * roads.vehicles / roads.vehicles.max()
roads.plot(ax=ax, column="vehicles", linewidth=width, cmap="viridis_r", legend=True, legend_kwds={"shrink": 0.6})
