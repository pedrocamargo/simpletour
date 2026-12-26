# %% [raw]
# ---
# title: "Reading the outputs"
# description: "Tours, trips, long-term choices, demand matrices, link flows, convergence, skims and shadow prices."
# categories: [Step by step]
# order: 11
# ---

# %% [markdown]
# A run writes its results to `demand_results/` and `matrices/` in the folder of the project, or of its active scenario,
# and saves its assignments in the results database of that folder ([setting up a model](../setup.qmd)). The names end
# in the number of the feedback iteration; with `last_iteration_only` in the [assignment
# settings](../files/assignment.qmd#feedback), only the last iteration is kept. This example runs the model and reads
# the results of the last iteration.

# %%
import tempfile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from aequilibrae.matrix.aequilibrae_matrix import AequilibraeMatrix
from aequilibrae.project.project import Project

from simpletour.examples import create_example

temporary = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)  # removed when the example ends
root = create_example(temporary.name)  # the example's AequilibraE project

with Project.open(root) as project:
    model = project.run["demand_model"]()
    links = project.tables.links.data.set_index("link_id")
config = model.settings
periods = [period.name for period in config.periods]
results, matrices = root / "demand_results", root / "matrices"
sorted(path.name for path in [*results.iterdir(), *matrices.iterdir()])

# %% [markdown]
# ## Convergence
#
# One row per iteration of the feedback loop, the last of which the rest of this example reads.

# %%
convergence = pd.read_csv(results / "convergence.csv").set_index("iteration")
last = f"_iter_{convergence.index[-1]:02d}"
convergence.round(5)

# %% [markdown]
# ## Tours
#
# One row per tour, the columns of `model.tours`. Besides the indices the model works with, the file carries person,
# household, zone and centroid ids (-1 where there is no stop, lot or station) and clock hours.

# %%
tours = pd.read_parquet(results / f"tours{last}.parquet")
tours[["tour_id", "person_id", "purpose", "origin_id", "destination_id", "mode", "out_clock_hour"]].head()

# %%
tours[["stop_out_zone_id", "stop_ret_zone_id", "out_station_id", "ret_station_id"]].head()

# %% [markdown]
# Purposes and periods are positions in the settings, and modes the codes of the settings' modes, whose names
# `model.modes` gives:

# %%
purpose = np.array(config.purposes)[tours.purpose]
mode = tours["mode"].map(model.modes)
pd.crosstab(purpose, mode).rename_axis(index="purpose", columns="mode")

# %% [markdown]
# ## Trips

# %%
trips = pd.read_parquet(results / f"trips{last}.parquet")
trips[["trip_id", "person_id", "origin_id", "destination_id", "period", "clock_hour", "assign_class"]].head()

# %% [markdown]
# ## Households and persons
#
# The long-term choices: each household's cars and each person's usual work and school zones (-1 for none).

# %%
households = pd.read_parquet(results / f"household_choices{last}.parquet")
households.cars.value_counts(normalize=True).sort_index()

# %%
persons = pd.read_parquet(results / f"person_choices{last}.parquet")
persons.head()

# %% [markdown]
# ## Demand matrices
#
# One OMX file per period over the centroids, written by the run module: vehicle trips of the residents (`car`) and of
# the external classes, and person trips by the other modes.

# %%
demand = {}
for name in periods:
    matrix = AequilibraeMatrix.from_omx(matrices / f"demand_{name}{last}.omx")
    demand[name] = {core: matrix[core].sum() for core in matrix}
pd.DataFrame(demand).T.astype(int)

# %% [markdown]
# ## Link flows
#
# The results database holds each period's assignment as `traffic_<period>_iter_<nn>`, by `link_id`: flows by class (the
# residents' cars and the external classes), congested times and volume over capacity. `walk_<period>_iter_<nn>` and
# `bike_<period>_iter_<nn>` have the pedestrians and cyclists of the last iteration. The busiest named roads of the day:

# %%
assignment = yaml.safe_load((root / "demand_model" / "assignment.yml").read_text(encoding="utf-8"))
classes = ["car", *assignment.get("vehicles", {}).get("classes", {})]
with Project.open(root) as project:
    flows = {name: project.results.get_results(f"traffic_{name}{last}").set_index("link_id") for name in periods}
links["vehicles"] = sum(frame[[f"{c}_tot" for c in classes]].sum(axis=1) for frame in flows.values())
links["max V/C"] = pd.concat([frame.VOC_max for frame in flows.values()], axis=1).max(axis=1)
named = links.dropna(subset=["name", "vehicles"])
named = named[named["name"] != ""].sort_values("vehicles", ascending=False).drop_duplicates("name")
named[["name", "link_type", "vehicles", "max V/C"]].head(10).round(2)

# %% [markdown]
# ## Skims and shadow prices
#
# The averaged skims of the last iteration and the shadow prices, which the run module's `last_run` reads back: a
# calibration runs on them and a scenario can start from them (`warm_start`).

# %%
peak = periods[trips.period.value_counts().idxmax()]
skims = AequilibraeMatrix.from_omx(matrices / f"skims_road_{peak}.omx")
print(f"road skims, {peak}: {list(skims)} between {len(skims.index)} zones")
with np.load(results / "state.npz") as state:
    for name in state.files:
        print(f"{name}: {state[name].shape}")

# %%
time = skims["time"]
fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
left.hist(time[np.isfinite(time)], bins=30)
left.set(title=f"Car times between zones, {peak}", xlabel="minutes", ylabel="pairs")
right.bar(range(24), np.bincount(trips.clock_hour, minlength=24))
right.set(title="Trips by hour of day", xlabel="hour of day", ylabel="trips")
fig.tight_layout()
