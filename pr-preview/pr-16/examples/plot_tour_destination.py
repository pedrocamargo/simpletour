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
files = root / "demand_model"  # the demand model's files

# %% [markdown]
# ## Coefficients

# %%
print((files / "coefficients" / "tour_destination.yml").read_text(encoding="utf-8"))

# %% [markdown]
# ## Run
#
# The model runs from the run module of its project ([setting up a model](../setup.qmd)). The destination
# kernel groups the choosers by home zone, purpose and logsum segment, so each group's utilities are computed once.

# %%
with Project.open(root) as project:
    model = project.run["demand_model"]()

tours = model.tours
purposes = np.array(model.settings.purposes)
pd.DataFrame(
    {
        "tour_id": tours.tour_id,
        "purpose": purposes[tours.purpose],
        "from": tours.origin_id,
        "to": tours.destination_id,
    }
).iloc[:: len(tours) // 8]

# %% [markdown]
# ## Distances
#
# Road distance of the reference period from home to the primary destination.

# %%
distance = model.skims.road[model.settings.reference_period, 1][tours.origin, tours.destination]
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
landuse = pd.read_parquet(files / "inputs" / "landuse.parquet").set_index("zone_id").loc[model.zone_ids]


def arrivals(purpose):
    of_purpose = tours.destination_id[purposes[tours.purpose] == purpose]
    return of_purpose.value_counts().reindex(model.zone_ids, fill_value=0).to_numpy()


fig, axes = plt.subplots(1, 3, figsize=(12, 4.5), layout="constrained")
for ax, values, title in (
    (axes[0], landuse.emp_retail.to_numpy(), "Retail jobs"),
    (axes[1], arrivals("shopping"), "Shopping tours arriving"),
    (axes[2], arrivals("social"), "Social tours arriving"),
):
    maps.zone_map(ax, root, model.zone_ids, np.log10(1 + values), f"{title}, log10(1 + n)", cmap="magma_r")
