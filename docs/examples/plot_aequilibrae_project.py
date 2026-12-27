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
import shutil
import sys
import tempfile
from pathlib import Path

import geopandas as gpd
import maps
import matplotlib.pyplot as plt
import pandas as pd
import yaml
from aequilibrae.project.project import Project

temporary = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)  # removed when the example ends
root = Path(shutil.copytree("mount_isa", Path(temporary.name) / "mount_isa"))  # a copy of the example's project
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
# The assignment settings, which belong to the [run module](../setup.qmd#example-run-module), not to simpletour; their
# comments explain them:

# %%
print((files / "assignment.yml").read_text(encoding="utf-8"))

# %% [markdown]
# ## The project
#
# The road network carries the centroids, the zones', whose node ids are the zone ids.

# %%
project = Project.open(root)
links = project.tables.links.data
links.link_type.value_counts()

# %% [markdown]
# ## Inputs
#
# The land use has a row per zone, in the columns of the project's `zones` layer.

# %%
project.tables.zones.data.drop(columns="geometry").head().T

# %% [markdown]
# Households and persons are the synthetic population, which every run makes first, with PopulationSim, from the tables
# of `inputs/population/`. Here it is made alone:

# %%
households, persons = project.run["synthesise_population"]()
print(f"{len(households):,} households, {len(persons):,} persons")
households.head()

# %%
persons.head()

# %% [markdown]
# ## Run
#
# `run/__init__.py` imports the functions of the [run module](../setup.qmd#run-module) and of `population.py` beside it:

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
# Each iteration assigns the car trips of every period and averages the new road times into the skims (MSA). The loop
# stops once both changes are below the thresholds of `feedback` in `assignment.yml`.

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

# %% [markdown]
# ## Link flows
#
# The link flows of the last iteration's assignments, `traffic_<period>_iter_<nn>` in the results database, add up to
# daily car volumes.

# %%
last = convergence.index[-1]
names = [period.name for period in model.settings.periods]
flows = [project.results.get_results(f"traffic_{name}_iter_{last:02d}").set_index("link_id") for name in names]
daily = sum(frame["car_tot"] for frame in flows)
project.close()

# %%
roads = gpd.GeoDataFrame(links.set_index("link_id").assign(vehicles=daily)).dropna(subset="vehicles")
roads = roads[roads.link_type != "centroid_connector"].sort_values("vehicles")
fig, ax = plt.subplots(figsize=(9, 9), layout="constrained")
_ = maps.base_map(ax, root, model.zone_ids, "Vehicles per day")
width = 0.3 + 4 * roads.vehicles / roads.vehicles.max()
roads.plot(ax=ax, column="vehicles", linewidth=width, cmap="viridis_r", legend=True, legend_kwds={"shrink": 0.6})
