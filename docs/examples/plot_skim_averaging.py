# %% [raw]
# ---
# title: "Skim averaging in the feedback loop"
# description: "The loop written out: assign each period, average the new road times into the skims, follow the change."
# categories: [Step by step]
# order: 9
# ---

# %% [markdown]
# `feedback.run` alternates demand and assignment. After each assignment the skim store blends the new road times into
# the old ones with weight 1/k at iteration k, the method of successive averages (MSA). Here the model runs from the
# run module of its project ([setting up a model](../setup.qmd)), and then the loop is written out to look inside it.

# %%
import tempfile

import maps
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from aequilibrae.project.project import Project

from simpletour.data.aequilibrae_io import AequilibraeSupply
from simpletour.examples import create_example
from simpletour.model import entry, feedback, trips

temporary = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)  # removed when the example ends
root = create_example(temporary.name)  # the example's AequilibraE project
model = root / "demand_model"  # the model's files

# %% [markdown]
# ## The run
#
# `demand_model` calls `feedback.run`, which records how much the car times and demand change in every iteration.

# %%
with Project.open(root) as project:
    ctx = project.run["demand_model"]()
pd.read_csv(ctx.settings.output_folder / "convergence.csv").set_index("iteration").round(5)

# %% [markdown]
# ## Free flow
#
# `initial_skims` fills the store with free-flow road times, the transit skims if the settings have any, and the walk
# and bike distances. The supply is the project.

# %%
ctx = entry.load(model / "settings.yml")
project = Project.open(root)
supply = AequilibraeSupply(project, ctx.settings, ctx.landuse.zone_ids, ctx.stations)
feedback.initial_skims(ctx, supply)
periods = [period.name for period in ctx.settings.periods]
free_flow = ctx.skims.road[:, 0].copy()
ctx.skims.road.shape, ctx.skims.transit.shape, ctx.skims.active.shape

# %% [markdown]
# ## The loop
#
# Each iteration runs the demand steps on the current skims, then for every period builds the car matrix, assigns it
# with any external traffic and blends the congested skims in. `update_road` returns the change of the car times,
# weighted by demand. The times that each assignment returned are kept as well.

# %%
changes, assigned, averaged = [], [], []
for iteration in range(1, 5):
    ctx.iteration, ctx.od_terms = iteration, None
    for step in feedback.STEPS:
        step.run(ctx)
    trips.build(ctx)
    change, times = {}, []
    for period, name in enumerate(periods):
        demand = trips.demand(ctx, period, transit=False)["car"]
        new = supply.assign_road(period, demand)
        change[name] = ctx.skims.update_road(period, new, iteration, demand)
        times.append(new[0].astype(np.float32))
    changes.append(change)
    assigned.append(times)
    averaged.append(ctx.skims.road[:, 0].copy())
project.close()

changes = pd.DataFrame(changes, index=pd.Index(range(1, 5), name="iteration"))
changes.round(5)

# %%
ax = changes.where(changes > 0).plot(logy=True, figsize=(9, 4), marker="o", colormap="tab10")
ax.set(title="Demand-weighted change of the car times", ylabel="share of the old time")
ax.set_xticks(changes.index)
_ = ax.legend(title="", fontsize=8, loc="center left", bbox_to_anchor=(1, 0.5))

# %% [markdown]
# The first iteration replaces the free-flow times. From then on the stored time of a pair is the mean of what the
# assignments so far have returned. Here for the period that congestion changes most, and the pair it delays most:

# %%
peak = periods.index(changes.iloc[0].idxmax())
delay = np.subtract(
    averaged[-1][peak], free_flow[peak], out=np.zeros_like(free_flow[peak]), where=np.isfinite(free_flow[peak])
)
np.fill_diagonal(delay, 0)
o, d = np.unravel_index(np.argmax(delay), delay.shape)
pair = pd.DataFrame(
    {
        "assignment": [times[peak][o, d] for times in assigned],
        "stored skim": [skim[peak][o, d] for skim in averaged],
    },
    index=changes.index,
)
pair["mean of the assignments"] = pair.assignment.expanding().mean()
zones = ctx.landuse.zone_ids
print(f"{periods[peak]}: zone {zones[o]} to {zones[d]}, free flow {free_flow[peak, o, d]:.2f} minutes")
pair.round(3)

# %% [markdown]
# ## Congestion
#
# Mean minutes that the traffic of that period adds to the car times from each zone.

# %%
fig, ax = plt.subplots(figsize=(7, 6), layout="constrained")
maps.zone_map(ax, root, zones, delay.mean(axis=1), f"Minutes added in {periods[peak]}, by origin", cmap="magma_r")
