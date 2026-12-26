# %% [raw]
# ---
# title: "Detours"
# description: "Stops on the way to and from the primary destination: how many, what for and where."
# categories: [Step by step]
# order: 7
# ---

# %% [markdown]
# Each leg of a tour has no stop or one. A choice among none, outbound, return and both decides how many, the stop's
# purpose is drawn from a table by tour purpose and leg, and its zone by a multinomial logit over all zones on the
# impedance the stop adds to the leg, with the size terms of the stop's purpose.

# %%
import tempfile

import maps
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from aequilibrae.project.project import Project

from simpletour.examples import create_example

temporary = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)  # removed when the example ends
root = create_example(temporary.name)  # the example's AequilibraE project
files = root / "demand_model"  # the demand model's files

# %% [markdown]
# ## Coefficients

# %%
print((files / "coefficients" / "stops.yml").read_text(encoding="utf-8"))

# %% [markdown]
# ## Run
#
# The model runs from the run module of its project ([setting up a model](../setup.qmd)): all seven
# steps, in feedback with the assignment.

# %%
with Project.open(root) as project:
    model = project.run["demand_model"]()

tours = model.tours

# %% [markdown]
# ## Stops per tour
#
# Share of tours with a stop, by tour purpose and leg:

# %%
has_stop = pd.DataFrame({"outbound": tours.stop_out_zone_id >= 0, "return": tours.stop_ret_zone_id >= 0})
has_stop.groupby(tours.purpose, observed=False).mean().round(3)

# %% [markdown]
# What the stops are for, on both legs together:

# %%
stops = pd.concat(
    [
        pd.DataFrame({"tour": tours.purpose[chosen], "stop": what[chosen]})
        for what, chosen in (
            (tours.stop_out_purpose, tours.stop_out_zone_id >= 0),
            (tours.stop_ret_purpose, tours.stop_ret_zone_id >= 0),
        )
    ]
)
pd.crosstab(stops.tour, stops["stop"], normalize="index").round(3)

# %% [markdown]
# ## The distance a stop adds
#
# Road distance from the start of the leg to the stop and on to its end, less the direct distance.

# %%
skim = model.skims.get_road(model.settings.reference_period)
road_km = pd.DataFrame(skim["distance"], index=skim.index, columns=skim.index)  # by centroid id


def km(start, end):
    """The road distance between pairs of zone ids"""
    return road_km.to_numpy()[road_km.index.get_indexer(start), road_km.columns.get_indexer(end)]


added = []
for zone, start, end in (
    (tours.stop_out_zone_id, tours.origin_id, tours.destination_id),
    (tours.stop_ret_zone_id, tours.destination_id, tours.origin_id),
):
    chosen = zone >= 0
    extra = km(start[chosen], zone[chosen]) + km(zone[chosen], end[chosen]) - km(start[chosen], end[chosen])
    added.append(pd.DataFrame({"mode": tours["mode"][chosen], "km": extra}))
added = pd.concat(added)
fig, ax = plt.subplots(figsize=(8, 4))
limits = (0, added.km.quantile(0.98))
for mode, rows in added.groupby("mode", observed=True):
    if len(rows) > 100:
        ax.hist(rows.km, bins=40, range=limits, density=True, histtype="step", label=str(mode))
ax.set(title="Road distance added by a stop", xlabel="km", ylabel="density")
ax.legend()
added.groupby("mode", observed=True).km.agg(["size", "mean", "median"]).round(2)

# %% [markdown]
# ## One tour
#
# A car driver tour with a stop on each leg, among the longer ones.

# %%
# thumbnail: 2
columns = ["origin_id", "stop_out_zone_id", "destination_id", "stop_ret_zone_id"]
apart = (tours.stop_out_zone_id >= 0) & (tours.stop_ret_zone_id >= 0) & (tours["mode"] == "car_driver")
apart &= tours[columns].nunique(axis=1) == 4
candidates = tours[apart]
length = km(candidates.origin_id, candidates.destination_id)
tour = candidates.iloc[np.argsort(length)[int(0.9 * len(candidates))]]
route = pd.Index(model.zone_ids).get_indexer([tour[column] for column in columns] + [tour.origin_id])
labels = ["home", f"stop: {tour.stop_out_purpose}", f"{tour.purpose} (primary)", f"stop: {tour.stop_ret_purpose}"]

fig, ax = plt.subplots(figsize=(8, 8), layout="constrained")
xy = maps.base_map(ax, root, model.zone_ids, "Straight lines between the zones visited")
ax.plot(*xy[route].T, "-o", color="tab:blue")
for zone, label in zip(route[:-1], labels, strict=True):
    ax.annotate(label, tuple(xy[zone]), xytext=(6, 6), textcoords="offset points", fontsize=9)
low, high = xy[route].min(axis=0), xy[route].max(axis=0)
pad = 0.2 * (high - low).max()
_ = ax.set(xlim=(low[0] - pad, high[0] + pad), ylim=(low[1] - pad, high[1] + pad))
