# %% [raw]
# ---
# title: "Tour destination"
# description: "Destination choice of every tour over all zones: trip lengths, where tours go and district terms."
# categories: [Step by step]
# order: 5
# ---

# %% [markdown]
# Work and education tours go to the person's usual location. The other purposes choose among all zones, by a
# multinomial logit on size terms, the departure-time and mode logsum, road distance, an intrazonal constant and, for
# shopping and social tours, [district terms](#district-terms).

# %%
import shutil
import sys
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
files = root / "demand_model"  # the demand model's files
sys.path.insert(0, str(root))  # for the run module
from run.simpletour_aequilibrae import last_run  # noqa: E402  # ty: ignore

# %% [markdown]
# The coefficients are those of [`tour_destination.yml`](../files/tour-destination.qmd), whose page prints the
# example's.

# %% [markdown]
# ## Run
#
# The model runs from the run module of its project ([setting up a model](../setup.qmd)). The destination
# kernel groups the choosers by home zone, purpose and logsum segment, so each group's utilities are computed once.

# %%
with Project.open(root) as project:
    model = project.run["demand_model"]()

tours = model.tours
tours[["tour_id", "purpose", "origin_id", "destination_id"]].iloc[:: len(tours) // 8]

# %% [markdown]
# ## Distances
#
# Road distance of the reference period from home to the primary destination.

# %%
skim = model.skims.get_road(model.settings.reference_period)
at = pd.Index(skim.index)  # the centroid ids of the skims
distance = skim["distance"][at.get_indexer(tours.origin_id), at.get_indexer(tours.destination_id)]
pd.Series(distance).groupby(tours.purpose.to_numpy()).describe().round(2)

# %%
# thumbnail: 1
fig, axes = plt.subplots(2, 3, figsize=(11, 5.5), sharex=True, sharey=True)
limits = (0, np.quantile(distance, 0.99))
for ax, purpose in zip(axes.flat, model.settings.purposes, strict=False):
    ax.hist(distance[tours.purpose == purpose], bins=30, range=limits, density=True)
    ax.set(title=purpose.replace("_", " "))
fig.supxlabel("road km from home")
fig.tight_layout()

# %% [markdown]
# ## Where tours go
#
# Shopping and social tours arriving in each zone, next to the retail jobs that draw shoppers.

# %%
landuse = model.landuse


def arrivals(purpose):
    of_purpose = tours.destination_id[tours.purpose == purpose]
    return of_purpose.value_counts().reindex(model.zone_ids, fill_value=0).to_numpy()


fig, axes = plt.subplots(1, 3, figsize=(12, 4.5), layout="constrained")
for ax, values, title in (
    (axes[0], landuse.emp_retail.to_numpy(), "Retail jobs"),
    (axes[1], arrivals("shopping"), "Shopping tours arriving"),
    (axes[2], arrivals("social"), "Social tours arriving"),
):
    maps.zone_map(ax, root, model.zone_ids, np.log10(1 + values), f"{title}, log10(1 + n)", cmap="magma_r")

# %% [markdown]
# ## District terms
#
# Zones can be grouped in [districts](../files/tour-destination.qmd#districts), a column of the land use.
# `same_district` adds to the utility of the zones of the home district, and `district_pairs` to the flows from one
# district to another. The example's districts are illustrative: the city west of the Leichhardt River, the city east of
# it, and the outlying zones.

# %%
district = landuse[model.settings.districts].astype(int)
names = {1: "west of the river", 2: "east of the river", 3: "outlying"}
fig, ax = plt.subplots(figsize=(6, 6))
xy = maps.base_map(ax, root, model.zone_ids, "Districts")
for code, name in names.items():
    ax.scatter(*xy[district.to_numpy() == code].T, s=22, label=name)
low, high = xy.min(axis=0) - 0.005, xy.max(axis=0) + 0.005  # every zone, the outlying ones too
ax.set(xlim=(low[0], high[0]), ylim=(low[1], high[1]))
_ = ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), fontsize=8)

# %% [markdown]
# The run again, and without the district terms, both on the same skims and with the same random errors:

# %%
shutil.copytree(files / "coefficients", files / "no_districts")
file = files / "no_districts" / "tour_destination.yml"
coefficients = yaml.safe_load(file.read_text(encoding="utf-8"))
for entry in coefficients.values():
    entry.pop("same_district", None)
    entry.pop("district_pairs", None)
_ = file.write_text(yaml.safe_dump(coefficients, sort_keys=False), encoding="utf-8")
settings = yaml.safe_load((files / "settings.yml").read_text(encoding="utf-8"))
settings["coefficients"] = "no_districts"
_ = (files / "settings_no_districts.yml").write_text(yaml.safe_dump(settings, sort_keys=False), encoding="utf-8")


def district_flows(settings_file):
    """The home and destination district of every shopping and social tour of a run"""
    demand_model = last_run(root, files / settings_file)
    demand_model.run()
    t = demand_model.tours[demand_model.tours.purpose.isin(["shopping", "social"])]
    return pd.DataFrame(
        {"purpose": t.purpose.astype(str), "home": t.origin_id.map(district), "to": t.destination_id.map(district)}
    )


runs = {"without": district_flows("settings_no_districts.yml"), "with": district_flows("settings.yml")}

# %% [markdown]
# Share of the tours that stay in their home district:

# %%
staying = pd.DataFrame({name: flows.home.eq(flows.to).groupby(flows.purpose).mean() for name, flows in runs.items()})
ax = staying.plot.bar(figsize=(6, 3.5), rot=0)
_ = ax.set(title="Tours staying in their district", xlabel="", ylabel="share", ylim=(0, 1))

# %%
staying.round(3)

# %% [markdown]
# Where the social tours from each home district go. The pair from west to east takes from that flow, on top of what
# `same_district` does:

# %%
social = {name: flows[flows.purpose == "social"] for name, flows in runs.items()}
pd.concat(
    {name: pd.crosstab(f.home.map(names), f.to.map(names), normalize="index") for name, f in social.items()}
).round(3)

# %% [markdown]
# The terms also raise the logsum of a destination choice, which the frequency of tours reads. The example's shopping
# and social constants in [`tour_frequency.yml`](../files/tour-frequency.qmd) are lowered to offset it, so without the
# terms there are fewer tours:

# %%
pd.DataFrame({name: flows.purpose.value_counts() for name, flows in runs.items()})
