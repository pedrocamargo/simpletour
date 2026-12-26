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
# listed in `parameters.yml`, and the demand model's files in `demand_model/` ([setting up a model](../setup.qmd)).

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

from simpletour.examples import create_example

temporary = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)  # removed when the example ends
root = create_example(temporary.name)  # the example's AequilibraE project
files = root / "demand_model"  # the demand model's files

# %% [markdown]
# The project's folder, that of its code and that of the demand model's files:

# %%
sorted(path.relative_to(root).as_posix() for path in [*root.iterdir(), *(root / "run").iterdir(), *files.iterdir()])

# %% [markdown]
# ## Settings
#
# The demand model's settings. Paths are relative to their file.

# %%
print((files / "settings.yml").read_text(encoding="utf-8"))

# %% [markdown]
# The [assignment settings](../files/assignment.qmd), which the run module reads:

# %%
print((files / "assignment.yml").read_text(encoding="utf-8"))

# %% [markdown]
# ## Inputs
#
# The land use has a row per zone. Households and persons are the synthetic population. The centroids beyond the zones,
# here the external stations, are listed in their own table.

# %%
pd.read_parquet(files / "inputs" / "landuse.parquet").head().T

# %%
households = pd.read_parquet(files / "inputs" / "households.parquet")
persons = pd.read_parquet(files / "inputs" / "persons.parquet")
print(f"{len(households):,} households, {len(persons):,} persons")
households.head()

# %%
persons.head()

# %%
pd.read_csv(files / "inputs" / "centroids.csv").head()

# %% [markdown]
# ## The project
#
# The road network carries the centroids: the zones', whose node ids are the zone ids, and the others.

# %%
project = Project.open(root)
links = project.tables.links.data
links.link_type.value_counts()

# %% [markdown]
# ## Run
#
# `run/__init__.py` imports the functions of the [run module](../setup.qmd#run-module) beside it:

# %%
print((root / "run" / "__init__.py").read_text(encoding="utf-8"))

# %% [markdown]
# `parameters.yml` lists its functions under `run`, with their arguments:

# %%
print(yaml.safe_dump({"run": project.parameters["run"]}, sort_keys=False))

# %% [markdown]
# `project.run` gives these functions, with the project and the arguments applied. `demand_model` runs the model and
# returns the `DemandModel`, with the choices and trips of the last iteration.

# %%
log = logging.getLogger("simpletour")
log.setLevel(logging.INFO)
handler = logging.StreamHandler(sys.stdout)
handler.addFilter(lambda record: not str(record.msg).startswith("%s: %.2f"))  # leaves out the time of each step
log.addHandler(handler)

model = project.run["demand_model"]()

# %% [markdown]
# ## Convergence
#
# Each iteration assigns the car trips of every period, with any external traffic, and averages the new road times into
# the skims (MSA). The loop stops once both changes are below the thresholds of `feedback` in `assignment.yml`.

# %%
results = root / "demand_results"
convergence = pd.read_csv(results / "convergence.csv").set_index("iteration")
convergence.round(5)

# %% [markdown]
# ## Outputs
#
# The run writes the tours, trips and choices of every iteration to `demand_results/` and its demand matrices to
# `matrices/`, with the iteration's number in the file names, and saves its assignments in the project's results
# database. The [outputs example](outputs.ipynb) reads them.

# %%
sorted(path.name for path in [*results.iterdir(), *(root / "matrices").iterdir()])

# %%
tours, trips = model.tours, model.trips
purposes, modes = np.array(model.settings.purposes), model.modes  # the modes' names by code
print(f"{len(model.persons):,} persons: {len(tours):,} tours, {len(trips):,} trips")
shares = pd.crosstab(
    purposes[tours.purpose], tours["mode"].map(modes), normalize="index", margins=True, margins_name="all"
)
(100 * shares).reindex([*purposes, "all"]).round(1).rename_axis(index="purpose", columns="mode")

# %%
names = np.array([period.name for period in model.settings.periods])
by_period = pd.crosstab(names[trips.period], trips["mode"].map(modes)).reindex(names)
ax = by_period.plot.bar(stacked=True, figsize=(9, 4), width=0.8, colormap="tab10")
ax.set(title="Trips by period and mode", xlabel="", ylabel="trips")
_ = ax.legend(title="", fontsize=8)

# %% [markdown]
# ## Link flows
#
# Each assignment is in the results database, `results_database.sqlite`, as `traffic_<period>_iter_<nn>`, where
# AequilibraE, QGIS and its QAequilibraE plugin list it. The link flows of the last iteration add up to daily volumes,
# of the residents' cars and of the external vehicle classes.

# %%
assignment = yaml.safe_load((files / "assignment.yml").read_text(encoding="utf-8"))
classes = ["car", *assignment.get("vehicles", {}).get("classes", {})]
last = convergence.index[-1]
flows = [project.results.get_results(f"traffic_{name}_iter_{last:02d}").set_index("link_id") for name in names]
daily = sum(frame[[f"{c}_tot" for c in classes]].sum(axis=1) for frame in flows)
project.close()

# %%
# thumbnail: 2
roads = gpd.GeoDataFrame(links.set_index("link_id").assign(vehicles=daily)).dropna(subset="vehicles")
roads = roads[roads.link_type != "centroid_connector"].sort_values("vehicles")
fig, ax = plt.subplots(figsize=(9, 9), layout="constrained")
_ = maps.base_map(ax, root, model.zone_ids, "Vehicles per day")
width = 0.3 + 4 * roads.vehicles / roads.vehicles.max()
roads.plot(ax=ax, column="vehicles", linewidth=width, cmap="viridis_r", legend=True, legend_kwds={"shrink": 0.6})
