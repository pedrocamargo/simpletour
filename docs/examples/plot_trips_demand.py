# %% [raw]
# ---
# title: "Trips and demand matrices"
# description: "Turn tours into trips and trips into the demand matrices of each period."
# categories: [Step by step]
# order: 8
# ---

# %% [markdown]
# A tour is two legs, and a leg with a stop is two trips. Car driver trips are vehicle trips; the other modes are person
# trips. The matrices of each period go to assignment.

# %%
import tempfile

import maps
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from aequilibrae.matrix.aequilibrae_matrix import AequilibraeMatrix
from aequilibrae.project.project import Project
from matplotlib.collections import LineCollection

from simpletour.examples import create_example

temporary = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)  # removed when the example ends
root = create_example(temporary.name)  # the example's AequilibraE project
files = root / "demand_model"  # the demand model's files

# %% [markdown]
# ## Run
#
# The model runs from the run module of its project ([setting up a model](../setup.qmd)).

# %%
with Project.open(root) as project:
    model = project.run["demand_model"]()

# %% [markdown]
# ## Trips
#
# `run` ends with `build_trips`, and `model.trips` holds them. These are the trips of one tour with a stop on the way
# back.

# %%
tours, trips = model.tours, model.trips
purposes = np.array([*model.settings.purposes, "home"])  # -1 is home
modes = model.modes  # the names of the modes by code, the `mode` of the trips
periods = np.array([p.name for p in model.settings.periods])
with_stop = (tours.stop_ret_zone >= 0) & (tours.stop_out_zone < 0) & (tours.destination != tours.origin)
rows = trips[trips.tour_index == np.flatnonzero(with_stop)[0]]
pd.DataFrame(
    {
        "trip_id": rows.trip_id,
        "from": rows.origin_id,
        "to": rows.destination_id,
        "period": periods[rows.period],
        "mode": rows["mode"].map(modes),
        "to do": purposes[rows.dest_purpose],
    }
)

# %%
print(f"{len(tours):,} tours make {len(trips):,} trips")
table = pd.crosstab(periods[trips.period], trips["mode"].map(modes), margins=True, margins_name="all")
table.reindex([*periods, "all"]).rename_axis(index="period", columns="mode")

# %% [markdown]
# ## Demand matrices
#
# `trip_matrices` gives one period's matrices over the centroids, one for each assignment class of the settings: the
# zones, then the other centroids, here the external stations, whose rows and columns are empty, as the external traffic
# is assigned beside them. Mount Isa assigns only the trips of car drivers, in the class `car`.

# %%
demand = {name: model.trip_matrices(name) for name in periods}
totals = pd.DataFrame({name: {core: m.sum() for core, m in matrices.items()} for name, matrices in demand.items()}).T
totals.astype(int)

# %% [markdown]
# The run module writes them as OMX files, which AequilibraE reads, to `matrices/`, for every iteration of the feedback
# loop, with the external vehicles beside them. The car trips of the last iteration's busiest period:

# %%
last = pd.read_csv(root / "demand_results" / "convergence.csv").iteration.iloc[-1]
busiest = totals.car.idxmax()
AequilibraeMatrix.from_omx(root / "matrices" / f"demand_{busiest}_iter_{last:02d}.omx")["car"].sum()

# %% [markdown]
# ## Desire lines
#
# The busiest pairs of zones for car trips in the period with most of them, both directions together.

# %%
n_zones = len(model.zone_ids)
car = demand[busiest]["car"][:n_zones, :n_zones]
both = np.triu(car + car.T, k=1)
top = np.argsort(both, axis=None)[-min(300, np.count_nonzero(both)) :]
origin, destination = np.unravel_index(top, both.shape)
flow = both[origin, destination]

fig, ax = plt.subplots(figsize=(8, 8), layout="constrained")
xy = maps.base_map(ax, root, model.zone_ids, f"Car trips between pairs of zones, {busiest}")
lines = np.stack([xy[origin], xy[destination]], axis=1)
collection = LineCollection(list(lines), linewidths=3 * flow / flow.max(), array=flow, cmap="plasma_r")
ax.add_collection(collection)
_ = fig.colorbar(collection, ax=ax, shrink=0.6, label="trips")
