# %% [raw]
# ---
# title: "Tour destination"
# description: "Destination choice of every tour over all zones: trip lengths and where tours go."
# categories: [Step by step]
# order: 5
# ---

# %% [markdown]
# Work and education tours go to the person's usual location. The other purposes choose among all zones, by a
# multinomial logit on size terms, the departure-time and mode logsum, road distance and an intrazonal constant.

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
model = root / "demand_model"  # the model's files

# %% [markdown]
# ## Coefficients

# %%
print((model / "coefficients" / "tour_destination.yml").read_text(encoding="utf-8"))

# %% [markdown]
# ## Run
#
# The model runs from the run module of its project ([setting up a model](../setup.qmd)). The destination
# kernel groups the choosers by home zone, purpose and logsum segment, so each group's utilities are computed once.

# %%
with Project.open(root) as project:
    ctx = project.run["demand_model"]()

tours, config = ctx.tours, ctx.settings
zone_ids = ctx.landuse.zone_ids
purposes = np.array(config.purposes)
pd.DataFrame(
    {
        "tour_id": tours.tour_id,
        "purpose": purposes[tours.purpose],
        "from": zone_ids[tours.origin],
        "to": zone_ids[tours.destination],
    }
).iloc[:: len(tours) // 8]

# %% [markdown]
# ## Distances
#
# Road distance of the reference period from home to the primary destination.

# %%
distance = ctx.skims.road[config.reference_period, 1][tours.origin, tours.destination]
pd.Series(distance).groupby(purposes[tours.purpose]).describe().reindex(purposes).round(2)

# %%
# thumbnail: 1
fig, axes = plt.subplots(2, 3, figsize=(11, 5.5), sharex=True, sharey=True)
limits = (0, np.quantile(distance, 0.99))
for index, (ax, purpose) in enumerate(zip(axes.flat, purposes, strict=False)):
    ax.hist(distance[tours.purpose == index], bins=30, range=limits, density=True)
    ax.set(title=purpose.replace("_", " "))
fig.supxlabel("road km from home")
fig.tight_layout()

# %% [markdown]
# ## Where tours go
#
# Shopping and social tours arriving in each zone, next to the retail jobs that draw shoppers.

# %%
n_zones = len(zone_ids)


def arrivals(purpose):
    return np.bincount(tours.destination[tours.purpose == config.purposes.index(purpose)], minlength=n_zones)


fig, axes = plt.subplots(1, 3, figsize=(12, 4.5), layout="constrained")
for ax, values, title in (
    (axes[0], ctx.landuse.column("emp_retail"), "Retail jobs"),
    (axes[1], arrivals("shopping"), "Shopping tours arriving"),
    (axes[2], arrivals("social"), "Social tours arriving"),
):
    maps.zone_map(ax, root, zone_ids, np.log10(1 + values), f"{title}, log10(1 + n)", cmap="magma_r")
