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
print((files / "coefficients" / "detours.yml").read_text(encoding="utf-8"))

# %% [markdown]
# ## Run
#
# The model runs from the run module of its project ([setting up a model](../setup.qmd)): all seven
# steps, in feedback with the assignment.

# %%
with Project.open(root) as project:
    model = project.run["demand_model"]()

tours = model.tours
purposes = np.array(model.settings.purposes)
modes = model.modes  # the names of the modes by code, the `mode` of the tours

# %% [markdown]
# ## Stops per tour
#
# Share of tours with a stop, by tour purpose and leg:

# %%
has_stop = pd.DataFrame({"outbound": tours.stop_out_zone >= 0, "return": tours.stop_ret_zone >= 0})
has_stop.groupby(purposes[tours.purpose]).mean().reindex(purposes).round(3)

# %% [markdown]
# What the stops are for, on both legs together:

# %%
stops = pd.concat(
    [
        pd.DataFrame({"tour": purposes[tours.purpose[chosen]], "stop": purposes[what[chosen]]})
        for what, chosen in (
            (tours.stop_out_purpose, tours.stop_out_zone >= 0),
            (tours.stop_ret_purpose, tours.stop_ret_zone >= 0),
        )
    ]
)
pd.crosstab(stops.tour, stops["stop"], normalize="index").reindex(purposes).round(3)

# %% [markdown]
# ## The distance a stop adds
#
# Road distance from the start of the leg to the stop and on to its end, less the direct distance.

# %%
road_km = model.skims.road[model.settings.reference_period, 1]  # between zones
added = []
for zone, start, end in (
    (tours.stop_out_zone, tours.origin, tours.destination),
    (tours.stop_ret_zone, tours.destination, tours.origin),
):
    chosen = zone >= 0
    via = road_km[start[chosen], zone[chosen]] + road_km[zone[chosen], end[chosen]]
    km = via - road_km[start[chosen], end[chosen]]
    added.append(pd.DataFrame({"mode": tours["mode"][chosen].map(modes), "km": km}))
added = pd.concat(added)
fig, ax = plt.subplots(figsize=(8, 4))
limits = (0, added.km.quantile(0.98))
for mode, rows in added.groupby("mode"):
    if len(rows) > 100:
        ax.hist(rows.km, bins=40, range=limits, density=True, histtype="step", label=str(mode))
ax.set(title="Road distance added by a stop", xlabel="km", ylabel="density")
ax.legend()
added.groupby("mode").km.agg(["size", "mean", "median"]).round(2)

# %% [markdown]
# ## One tour
#
# A car driver tour with a stop on each leg, among the longer ones.

# %%
# thumbnail: 2
columns = ["origin", "stop_out_zone", "destination", "stop_ret_zone"]
apart = (tours.stop_out_zone >= 0) & (tours.stop_ret_zone >= 0) & (tours["mode"].map(modes) == "car_driver")
apart &= tours[columns].nunique(axis=1) == 4
candidates = np.flatnonzero(apart)
length = road_km[tours.origin[candidates], tours.destination[candidates]]
one = candidates[np.argsort(length)[int(0.9 * len(candidates))]]
tour = tours.iloc[one]
route = [tour[column] for column in columns] + [tour.origin]
labels = [
    "home",
    f"stop: {purposes[tour.stop_out_purpose]}",
    f"{purposes[tour.purpose]} (primary)",
    f"stop: {purposes[tour.stop_ret_purpose]}",
]

fig, ax = plt.subplots(figsize=(8, 8), layout="constrained")
xy = maps.base_map(ax, root, model.zone_ids, "Straight lines between the zones visited")
ax.plot(*xy[route].T, "-o", color="tab:blue")
for zone, label in zip(route[:-1], labels, strict=True):
    ax.annotate(label, xy[zone], xytext=(6, 6), textcoords="offset points", fontsize=9)
low, high = xy[route].min(axis=0), xy[route].max(axis=0)
pad = 0.2 * (high - low).max()
_ = ax.set(xlim=(low[0] - pad, high[0] + pad), ylim=(low[1] - pad, high[1] + pad))
