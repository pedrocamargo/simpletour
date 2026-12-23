# %% [raw]
# ---
# title: "Reading the outputs"
# description: "Tours, trips, long-term choices, demand matrices, link flows, convergence, skims and shadow prices."
# categories: [Step by step]
# order: 11
# ---

# %% [markdown]
# A run writes its results to the output folder of its settings, `demand_model/output/` in the example's project
# ([setting up a model](../setup.qmd)). This example runs the model and reads every file.

# %%
import tempfile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from aequilibrae.matrix.aequilibrae_matrix import AequilibraeMatrix
from aequilibrae.project.project import Project

from simpletour import terms
from simpletour.data.containers import Tours
from simpletour.data.skims import SkimStore
from simpletour.examples import create_example

temporary = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)  # removed when the example ends
root = create_example(temporary.name)  # the example's AequilibraE project

with Project.open(root) as project:
    ctx = project.run["demand_model"]()
    links = project.tables.links.data.set_index("link_id")
config = ctx.settings
output = config.output_folder
periods = [period.name for period in config.periods]
sorted(path.name for path in output.iterdir())

# %% [markdown]
# ## Tours
#
# One row per tour. Besides the indices the model works with, the file carries person, household, zone and station ids
# (-1 where there is no stop or station) and clock hours.

# %%
tours = pd.read_parquet(output / "tours.parquet")
tours[["tour_id", "person_id", "purpose", "origin_id", "destination_id", "mode", "out_clock_hour"]].head()

# %%
tours[["stop_out_zone_id", "stop_ret_zone_id", "pnr_lot_id", "knr_out_station_id", "knr_ret_station_id"]].head()

# %% [markdown]
# Purposes and periods are positions in the settings, modes positions in `terms.MODES`:

# %%
purpose = np.array(config.purposes)[tours.purpose]
mode = np.array(terms.MODES)[tours["mode"]]
pd.crosstab(purpose, mode).rename_axis(index="purpose", columns="mode")

# %% [markdown]
# `Tours.from_parquet` reads the model's own columns back, with their types.

# %%
columns = Tours.from_parquet(output / "tours.parquet")
len(columns), columns.destination.dtype

# %% [markdown]
# ## Trips

# %%
trips = pd.read_parquet(output / "trips.parquet")
trips[["trip_id", "person_id", "origin_id", "destination_id", "period", "clock_hour", "assign_class"]].head()

# %% [markdown]
# ## Households and persons
#
# The long-term choices: each household's cars and each person's usual work and school zones (-1 for none).

# %%
households = pd.read_parquet(output / "household_choices.parquet")
households.cars.value_counts(normalize=True).sort_index()

# %%
persons = pd.read_parquet(output / "person_choices.parquet")
persons.head()

# %% [markdown]
# ## Demand matrices
#
# One OMX file per period over the zones and stations, with a `car` core of vehicle trips and a `transit` core of
# person trips, which is empty without public transport.

# %%
demand = {}
for name in periods:
    matrix = AequilibraeMatrix.from_omx(output / f"demand_{name}.omx")
    demand[name] = {core: matrix[core].sum() for core in ("car", "transit")}
pd.DataFrame(demand).T.astype(int)

# %% [markdown]
# ## Link flows
#
# Link results of each period's last assignment, by `link_id`: flows by class (the residents' cars and the external
# classes), congested times and volume over capacity. The busiest named roads of the day:

# %%
classes = ["car", *config.aequilibrae["road"].get("background", {}).get("cores", {})]
flows = {name: pd.read_parquet(output / f"link_flows_{name}.parquet") for name in periods}
links["vehicles"] = sum(frame[[f"{c}_tot" for c in classes]].sum(axis=1) for frame in flows.values())
links["max V/C"] = pd.concat([frame.VOC_max for frame in flows.values()], axis=1).max(axis=1)
named = links.dropna(subset=["name", "vehicles"])
named = named[named["name"] != ""].sort_values("vehicles", ascending=False).drop_duplicates("name")
named[["name", "link_type", "vehicles", "max V/C"]].head(10).round(2)

# %% [markdown]
# ## Convergence

# %%
pd.read_csv(output / "convergence.csv").set_index("iteration").round(5)

# %% [markdown]
# ## Skims and shadow prices
#
# The averaged skims of the last iteration and the shadow prices, which a calibration runs on and a scenario can start
# from (`--warm-start`).

# %%
skims = SkimStore.load(output / "skims")
print(f"road {skims.road.shape}, transit {skims.transit.shape}, active {skims.active.shape}")
with np.load(output / "state.npz") as state:
    for name in state.files:
        print(f"{name}: {state[name].shape}")

# %%
peak = trips.period.value_counts().idxmax()
time = skims.road[peak, 0]
fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
left.hist(time[np.isfinite(time)], bins=30)
left.set(title=f"Car times between zones, {periods[peak]}", xlabel="minutes", ylabel="pairs")
right.bar(range(24), np.bincount(trips.clock_hour, minlength=24))
right.set(title="Trips by hour of day", xlabel="hour of day", ylabel="trips")
fig.tight_layout()
