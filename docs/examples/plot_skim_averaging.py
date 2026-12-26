# %% [raw]
# ---
# title: "Skim averaging in the feedback loop"
# description: "The loop written out: assign each period, average the new road times into the skims, follow the change."
# categories: [Step by step]
# order: 9
# ---

# %% [markdown]
# The [feedback loop](../concepts/feedback.qmd) alternates demand and assignment. After each assignment the model's skim
# store blends the new road times into the old ones with weight 1/k at iteration k, the method of successive averages
# (MSA). Here the model runs from the run module of its project ([setting up a model](../setup.qmd)), and then the loop
# is written out, with the run module's road network, to look inside it.

# %%
import sys
import tempfile

import maps
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from aequilibrae.project.project import Project

from simpletour import DemandModel
from simpletour.examples import create_example

temporary = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)  # removed when the example ends
root = create_example(temporary.name)  # the example's AequilibraE project
files = root / "demand_model"  # the demand model's files
sys.path.insert(0, str(root))  # for the run module
from run.simpletour_aequilibrae import RoadNetwork, matrix, read_assignment, set_initial_skims  # noqa: E402  # ty: ignore
from run.vehicles import OtherVehicles  # noqa: E402  # ty: ignore

# %% [markdown]
# ## The run
#
# The run module's `demand_model` records how much the car times and demand change in every iteration.

# %%
with Project.open(root) as project:
    model = project.run["demand_model"]()
pd.read_csv(root / "demand_results" / "convergence.csv").set_index("iteration").round(5)

# %% [markdown]
# ## Free flow
#
# `set_initial_skims` fills the model's skims with free-flow road times, the transit skims if the model has transit
# modes, and the walk and bike distances. `OtherVehicles` makes the external trips on the free-flow times.

# %%
model = DemandModel(files / "settings.yml")
assignment = read_assignment(files / "assignment.yml")
project = Project.open(root)
vehicles = assignment["vehicles"]
road = RoadNetwork(project, assignment["road"], model.centroid_ids, vehicles["classes"])
skims = set_initial_skims(model, road, None, assignment, files)
others = OtherVehicles(model, vehicles, files, skims["time"])
periods = [period.name for period in model.settings.periods]
n_zones = len(model.zone_ids)


def car_times():
    """The stored car minutes between zones, by period"""
    return np.stack([model.skims.get_road(period)["time"][:n_zones, :n_zones] for period in periods])


free_flow = car_times()
list(model.skims.get_road(periods[0])), free_flow.shape

# %% [markdown]
# ## The loop
#
# Each iteration runs the demand model on the current skims, then for every period assigns the car trips with the
# external traffic and blends the congested skims in. `set_road` returns the change of the car times, weighted by
# demand. The times that each assignment returned are kept as well.

# %%
changes, assigned, averaged = [], [], []
for iteration in range(1, 5):
    model.run()
    change, times = {}, []
    for i, period in enumerate(periods):
        demand = model.trip_matrices(period, classes=["car"])
        new = road.assign(model.settings.periods[i], {"car": demand["car"], **others.trips(i)})
        change[period] = model.skims.set_road(period, matrix(model, new), weight=1 / iteration, demand=demand)
        times.append(new["time"][:n_zones, :n_zones].astype(np.float32))
    changes.append(change)
    assigned.append(times)
    averaged.append(car_times())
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
zones = model.zone_ids
print(f"{periods[peak]}: zone {zones[o]} to {zones[d]}, free flow {free_flow[peak, o, d]:.2f} minutes")
pair.round(3)

# %% [markdown]
# ## Congestion
#
# Mean minutes that the traffic of that period adds to the car times from each zone.

# %%
fig, ax = plt.subplots(figsize=(7, 6), layout="constrained")
maps.zone_map(ax, root, zones, delay.mean(axis=1), f"Minutes added in {periods[peak]}, by origin", cmap="magma_r")
