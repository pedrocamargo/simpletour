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

from simpletour import terms
from simpletour.examples import create_example
from simpletour.model import trips

temporary = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)  # removed when the example ends
root = create_example(temporary.name)  # the example's AequilibraE project
model = root / "demand_model"  # the model's files

# %% [markdown]
# ## Run
#
# The model runs from the run module of its project ([setting up a model](../setup.qmd)).

# %%
with Project.open(root) as project:
    ctx = project.run["demand_model"]()

# %% [markdown]
# ## Trips
#
# The run builds them into `ctx.trips` with `trips.build`. These are the trips of one tour with a stop on the way
# back.

# %%
built, tours, config = ctx.trips, ctx.tours, ctx.settings
zone_ids = ctx.landuse.zone_ids
purposes = np.array(config.purposes + ("home",))  # -1 is home
modes = np.array(terms.MODES)
periods = np.array([p.name for p in config.periods])
with_stop = (tours.stop_ret_zone >= 0) & (tours.stop_out_zone < 0) & (tours.destination != tours.origin)
rows = built.take(built.tour_index == np.flatnonzero(with_stop)[0])
pd.DataFrame(
    {
        "trip_id": rows.trip_id,
        "from": zone_ids[rows.origin],
        "to": zone_ids[rows.destination],
        "period": periods[rows.period],
        "mode": modes[rows.mode],
        "to do": purposes[rows.dest_purpose],
    }
)

# %%
print(f"{len(tours):,} tours make {len(built):,} trips")
table = pd.crosstab(periods[built.period], modes[built.mode], margins=True, margins_name="all")
table.reindex([*periods, "all"]).rename_axis(index="period", columns="mode")

# %% [markdown]
# ## Demand matrices
#
# `trips.demand` gives one period's car and transit matrices over the zones, followed by the stations of park-and-ride
# and kiss-and-ride if the model has any. Mount Isa has no public transport, so its transit matrices are empty.

# %%
demand = {name: trips.demand(ctx, p) for p, name in enumerate(periods)}
totals = pd.DataFrame({name: {core: m.sum() for core, m in matrices.items()} for name, matrices in demand.items()}).T
totals.astype(int)

# %% [markdown]
# The run writes them as OMX files to its output folder, which AequilibraE reads:

# %%
busiest = totals.car.idxmax()
AequilibraeMatrix.from_omx(model / "output" / f"demand_{busiest}.omx")["car"].sum()

# %% [markdown]
# ## Desire lines
#
# The busiest pairs of zones for car trips in the period with most of them, both directions together.

# %%
both = np.triu(demand[busiest]["car"] + demand[busiest]["car"].T, k=1)
top = np.argsort(both, axis=None)[-min(300, np.count_nonzero(both)) :]
origin, destination_zone = np.unravel_index(top, both.shape)
flow = both[origin, destination_zone]

fig, ax = plt.subplots(figsize=(8, 8), layout="constrained")
xy = maps.base_map(ax, root, zone_ids, f"Car trips between pairs of zones, {busiest}")
lines = np.stack([xy[origin], xy[destination_zone]], axis=1)
collection = LineCollection(list(lines), linewidths=3 * flow / flow.max(), array=flow, cmap="plasma_r")
ax.add_collection(collection)
_ = fig.colorbar(collection, ax=ax, shrink=0.6, label="trips")
