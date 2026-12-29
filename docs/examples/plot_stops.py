# %% [raw]
# ---
# title: "Detours"
# description: "Stops on the way to and from the primary destination: how many, up to three a leg, what for and where."
# categories: [Step by step]
# order: 7
# ---

# %% [markdown]
# A choice among none, outbound, return and both decides which legs of a tour have stops. A leg with stops has 1 to
# `max_per_leg` of them, at most three, drawn by a logit of `number`'s terms. Each stop's purpose is drawn from a table
# by tour purpose and leg, and its zone by a multinomial logit over all zones on the impedance the stop adds to the leg,
# with the size terms of the stop's purpose. The stops of a leg are placed in travel order.

# %%
import shutil
import tempfile
from pathlib import Path

import maps
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from aequilibrae.project.project import Project

temporary = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)  # removed when the example ends
root = Path(shutil.copytree("mount_isa", Path(temporary.name) / "mount_isa"))  # a copy of the example's project

# %% [markdown]
# The coefficients are those of [`stops.yml`](../files/stops.qmd), whose page prints the example's. It allows three
# stops a leg, with these constants of one, two and three stops:

# %%
stops_file = yaml.safe_load((root / "demand_model" / "coefficients" / "stops.yml").read_text(encoding="utf-8"))
print(f"max_per_leg: {stops_file['max_per_leg']}")
print(yaml.safe_dump({"number": stops_file["number"]}, default_flow_style=None))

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
# ## Which legs have stops
#
# Share of tours with a stop, by tour purpose and leg:

# %%
has_stop = pd.DataFrame({"outbound": tours.stop_out_zone_id >= 0, "return": tours.stop_ret_zone_id >= 0})
has_stop.groupby(tours.purpose, observed=False).mean().round(3)

# %% [markdown]
# ## Stops per leg
#
# The tours table holds the first stop of each leg in `stop_out_zone_id` and `stop_ret_zone_id`, and the second and
# third in `stop_out2_zone_id`, `stop_out3_zone_id` and so on, -1 where there is none.

# %%
places = ("", "2", "3")
legs = {"outbound": "stop_out", "return": "stop_ret"}
number = {leg: sum((tours[f"{stem}{n}_zone_id"] >= 0).astype(int) for n in places) for leg, stem in legs.items()}
per_leg = pd.concat([pd.DataFrame({"purpose": tours.purpose, "stops": count}) for count in number.values()])
per_leg = pd.crosstab(per_leg.purpose, per_leg.stops, normalize="index")
per_leg.round(3)

# %% [markdown]
# Of the legs with stops, the share with one, two and three:

# %%
with_stops = per_leg[[1, 2, 3]].div(per_leg[[1, 2, 3]].sum(axis=1), axis=0)
ax = with_stops.plot.barh(stacked=True, figsize=(8, 4), width=0.8)
ax.invert_yaxis()
ax.legend(title="stops", bbox_to_anchor=(1, 1), loc="upper left")
_ = ax.set(title="Stops on a leg that has them", xlabel="share of legs", ylabel="")

# %% [markdown]
# What the stops are for, on both legs together:

# %%
stops = pd.concat(
    [
        pd.DataFrame({"tour": tours.purpose, "stop": tours[f"{stem}{n}_purpose"]})[tours[f"{stem}{n}_zone_id"] >= 0]
        for stem in legs.values()
        for n in places
    ],
    ignore_index=True,
)
pd.crosstab(stops.tour, stops["stop"].astype(str), normalize="index").round(3)

# %% [markdown]
# ## The distance the stops add
#
# Road distance from the start of a leg through its stops to its end, less the direct distance.

# %%
skim = model.skims.get_road(model.settings.reference_period)
road_km = pd.DataFrame(skim["distance"], index=skim.index, columns=skim.index)  # by centroid id


def km(start, end):
    """The road distance between pairs of zone ids"""
    return road_km.to_numpy()[road_km.index.get_indexer(start), road_km.columns.get_indexer(end)]


added = []
for leg, start, end in (("outbound", "origin_id", "destination_id"), ("return", "destination_id", "origin_id")):
    stem = legs[leg]
    for count in (1, 2, 3):
        chosen = number[leg] == count
        rows = tours[chosen]
        points = [rows[start], *(rows[f"{stem}{n}_zone_id"] for n in places[:count]), rows[end]]
        route = sum(km(a, b) for a, b in zip(points[:-1], points[1:], strict=True))
        added.append(pd.DataFrame({"mode": rows["mode"], "stops": count, "km": route - km(rows[start], rows[end])}))
added = pd.concat(added)
added.groupby(["mode", "stops"], observed=True).km.agg(["size", "mean", "median"]).round(2)

# %% [markdown]
# ## One tour
#
# The longest car driver tour with the most stops.

# %%
# thumbnail: 2
drivers = tours[(tours["mode"] == "car_driver") & (number["outbound"] > 0) & (number["return"] > 0)]
stop_count = (number["outbound"] + number["return"])[drivers.index]
drivers = drivers[stop_count == stop_count.max()]
tour = drivers.iloc[np.argmax(km(drivers.origin_id, drivers.destination_id))]

columns = ["origin_id", *(f"stop_out{n}_zone_id" for n in places), "destination_id"]
columns += [f"stop_ret{n}_zone_id" for n in places]
visited = [tour[column] for column in columns if tour[column] >= 0]
labels = ["home"]
labels += [f"stop: {tour[f'stop_out{n}_purpose']}" for n in places if tour[f"stop_out{n}_zone_id"] >= 0]
labels += [f"{tour.purpose} (primary)"]
labels += [f"stop: {tour[f'stop_ret{n}_purpose']}" for n in places if tour[f"stop_ret{n}_zone_id"] >= 0]
route = pd.Index(model.zone_ids).get_indexer([*visited, tour.origin_id])

fig, ax = plt.subplots(figsize=(8, 8), layout="constrained")
xy = maps.base_map(ax, root, model.zone_ids, "Straight lines between the zones visited, numbered in order")
ax.plot(*xy[route].T, "-o", color="tab:blue")
for zone in dict.fromkeys(route[:-1].tolist()):  # a zone may be visited more than once
    visits = [f"{n}. {label}" for n, (at, label) in enumerate(zip(route[:-1], labels, strict=True)) if at == zone]
    ax.annotate("\n".join(visits), tuple(xy[zone]), xytext=(6, 6), textcoords="offset points", fontsize=9)
low, high = xy[route].min(axis=0), xy[route].max(axis=0)
pad = 0.2 * (high - low).max()
_ = ax.set(xlim=(low[0] - pad, high[0] + pad), ylim=(low[1] - pad, high[1] + pad))
