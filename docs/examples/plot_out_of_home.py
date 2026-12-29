# %% [raw]
# ---
# title: "Out-of-home tours"
# description: "Tours from work or school and back: how many, what for, when and by which mode."
# categories: [Step by step]
# order: 8
# ---

# %% [markdown]
# An out-of-home tour starts and ends at the primary destination of a home-based tour, its anchor tour, during the stay
# there: a business meeting or a lunch trip from work. It goes to one destination and back. Its number, purpose,
# destination, hours and mode are those of [`out_of_home.yml`](../files/out-of-home.qmd), whose page prints the
# example's, transferred from Toowoomba.

# %%
import shutil
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from aequilibrae.project.project import Project

temporary = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)  # removed when the example ends
root = Path(shutil.copytree("mount_isa", Path(temporary.name) / "mount_isa"))  # a copy of the example's project

# %% [markdown]
# ## Run
#
# The model runs from the run module of its project ([setting up a model](../setup.qmd)). The out-of-home tours are in
# `model.out_of_home_tours`; a run also writes them to `demand_results/`.

# %%
with Project.open(root) as project:
    model = project.run["demand_model"]()

tours, out_of_home = model.tours, model.out_of_home_tours
out_of_home.drop(columns=["person_id", "household_id"]).head()

# %% [markdown]
# ## How many
#
# Out-of-home tours per anchor tour, by the anchor's purpose. Those from school are very rare, as the survey of
# Toowoomba has next to none:

# %%
anchor = out_of_home.anchor_tour_id.map(tours.set_index("tour_id").purpose)
anchors = tours.purpose.astype(str).value_counts().loc[["work", "education"]]
made = anchor.astype(str).value_counts().reindex(anchors.index, fill_value=0)
pd.DataFrame({"anchor tours": anchors, "out-of-home tours": made, "per anchor tour": (made / anchors).round(3)})

# %% [markdown]
# ## Purpose and mode

# %%
pd.crosstab(out_of_home.purpose, out_of_home["mode"], margins=True, margins_name="all")

# %% [markdown]
# ## When
#
# Each tour has two [trips](../files/outputs.qmd#trips), from the anchor and back, which are in the demand matrices.

# %%
# thumbnail: 1
trips = model.trips
away = trips[trips.tour_id.isin(out_of_home.tour_id)]
fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True, layout="constrained")
for ax, column, title in ((axes[0], "purpose", "by purpose"), (axes[1], "mode", "by mode")):
    by_hour = pd.crosstab(away.hour, away[column].astype(str)).reindex(range(24), fill_value=0)
    by_hour.plot.bar(ax=ax, stacked=True, width=0.9, rot=0)
    ax.set(title=f"Out-of-home trips {title}", xlabel="hour of day", ylabel="trips")
    ax.set_xticks(range(0, 24, 3), range(0, 24, 3))
    ax.legend(title=None, fontsize=8)

# %% [markdown]
# Their share of all trips:

# %%
print(f"{len(away):,} of {len(trips):,} trips ({len(away) / len(trips):.1%})")

# %% [markdown]
# ## How far and how long
#
# The road distance from the anchor in the reference period, and the clock hours from leaving it to coming back:

# %%
skim = model.skims.get_road(model.settings.reference_period)
at = pd.Index(skim.index)  # the centroid ids of the skims
km = skim["distance"][at.get_indexer(out_of_home.anchor_zone_id), at.get_indexer(out_of_home.destination_id)]
spread = pd.DataFrame(
    {"purpose": out_of_home.purpose.astype(str), "km": km, "hours away": out_of_home.ret_hour - out_of_home.out_hour}
)
spread.groupby("purpose")[["km", "hours away"]].mean().round(2)

# %% [markdown]
# A survey's trips [estimate](../concepts/estimation.qmd#out-of-home) these choices, and
# [calibration targets](../files/calibration-targets.qmd#out-of-home) set their rate, purposes, modes, distances and
# hours: see the [calibration example](calibration.ipynb).
