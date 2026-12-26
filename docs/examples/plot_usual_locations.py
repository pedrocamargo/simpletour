# %% [raw]
# ---
# title: "Usual work and school locations"
# description: "Working from home, commute and school destinations, and the shadow prices that fit them to jobs."
# categories: [Step by step]
# order: 2
# ---

# %% [markdown]
# The first step of the model. Workers choose whether to work from home full time, and commuters and students choose a
# usual zone, by a multinomial logit over every zone. Shadow prices on the size terms fit the choices to the jobs of
# each sector and the school places of each level.

# %%
import logging
import tempfile

import maps
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from aequilibrae.project.project import Project

from simpletour.examples import create_example

temporary = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)  # removed when the example ends
root = create_example(temporary.name)  # the example's AequilibraE project
files = root / "demand_model"  # the demand model's files

# %% [markdown]
# ## Coefficients

# %%
print((files / "coefficients" / "work_location.yml").read_text(encoding="utf-8"))

# %%
print((files / "coefficients" / "school_location.yml").read_text(encoding="utf-8"))

# %% [markdown]
# ## Run
#
# The model runs from the run module of its project ([setting up a model](../setup.qmd)). In every feedback
# iteration, the location step follows the destination logsums of departure time and mode.
#
# ## Shadow pricing
#
# Each update moves the price of a zone by ln(target / expected workers) and extrapolates from the previous updates, on
# expected values, without simulating anyone. The step logs the largest relative error over the zones at every update,
# which a handler collects during the run; `damping`, `tolerance` and `max_iterations` are in the coefficient files.


# %%
class Pricing(logging.Handler):
    """Collects the error of each shadow pricing update"""

    def __init__(self):
        super().__init__()
        self.rows = []

    def emit(self, record):
        if "shadow pricing iteration %d" in str(record.msg):
            self.rows.append(record.args[:3])


pricing = Pricing()
log = logging.getLogger("simpletour")
log.setLevel(logging.DEBUG)
log.addHandler(pricing)
with Project.open(root) as project:
    model = project.run["demand_model"]()
trajectory = pd.DataFrame(pricing.rows, columns=["location", "iteration", "error"])
trajectory["pass"] = (trajectory.iteration == 1).groupby(trajectory.location).cumsum()  # of the location step

# %% [markdown]
# A pass is one run of the location step. The first feedback iteration makes two, with the synthetic cars and then with
# the model's own, and every later one a single pass. The first pass starts from zero prices:

# %%
# thumbnail: 1
fig, ax = plt.subplots(figsize=(8, 4))
for name, rows in trajectory[trajectory["pass"] == 1].groupby("location", sort=False):
    ax.semilogy(rows.iteration, rows.error, marker="o", label=name)
work = yaml.safe_load((files / "coefficients" / "work_location.yml").read_text(encoding="utf-8"))
ax.axhline(work["shadow_pricing"]["tolerance"], color="grey", linestyle=":", label="tolerance")
ax.set(title="Shadow pricing from zero", xlabel="update", ylabel="largest |expected / target - 1|")
_ = ax.legend()

# %% [markdown]
# The prices stay with the model, so later passes start from them and need few updates:

# %%
trajectory.groupby(["pass", "location"]).iteration.max().unstack()

# %% [markdown]
# ## Working from home

# %%
config = model.settings
persons = pd.read_parquet(files / "inputs" / "persons.parquet").merge(model.persons, on="person_id")
workers = persons[persons.worker > 0]
by_sector = workers.works_from_home.groupby(np.array(config.sectors)[workers.industry]).mean()
print(f"{len(workers):,} workers, {workers.works_from_home.mean():.1%} from home")
by_sector.reindex(config.sectors).round(3)

# %% [markdown]
# ## Jobs and workers
#
# The targets are each sector's jobs, scaled to the commuters of that sector, and each level's school places, scaled to
# its students.

# %%
landuse = pd.read_parquet(files / "inputs" / "landuse.parquet").set_index("zone_id").loc[model.zone_ids]
commuters = persons[persons.work_zone_id >= 0]
students = persons[persons.school_zone_id >= 0]
fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.8))
for ax, names, prefix, kind, chosen, zone in (
    (left, config.sectors, "emp", commuters.industry, commuters, "work_zone_id"),
    (right, config.school_levels, "enrol", students.student - 1, students, "school_zone_id"),
):
    for k, name in enumerate(names):
        of_kind = chosen[zone][kind == k]
        capacity = landuse[f"{prefix}_{name}"]
        if len(of_kind):
            target = capacity * len(of_kind) / capacity.sum()
            ax.scatter(target, of_kind.value_counts().reindex(model.zone_ids, fill_value=0), s=12, label=name)
    top = max(ax.get_xlim()[1], ax.get_ylim()[1])
    ax.plot([0, top], [0, top], color="grey", linewidth=1)
    ax.set(xlabel="target of the zone", ylabel="choose the zone", xscale="symlog", yscale="symlog")
    ax.legend(fontsize=8)
left.set_title("Commuters by sector")
right.set_title("Students by level")
fig.tight_layout()

# %% [markdown]
# ## Prices on a map
#
# The run saves the shadow prices in `state.npz`. For the two sectors with most jobs: a positive price makes a zone more
# attractive than its jobs alone would, a negative one less.

# %%
with np.load(root / "demand_results" / "state.npz") as state:
    prices = state["work"]  # (sectors, zones)
jobs = {sector: landuse[f"emp_{sector}"].to_numpy() for sector in config.sectors}
largest = sorted(config.sectors, key=lambda sector: -jobs[sector].sum())[:2]
fig, axes = plt.subplots(1, 2, figsize=(11, 5.5), layout="constrained")
for ax, sector in zip(axes, largest, strict=True):
    price = np.where(jobs[sector] > 0, prices[config.sectors.index(sector)], np.nan)
    limit = np.nanmax(np.abs(price))
    maps.zone_map(ax, root, model.zone_ids, price, f"Shadow price, {sector}", cmap="RdBu_r", vmin=-limit, vmax=limit)

# %% [markdown]
# ## Distances
#
# Road distance of the reference period from home to the usual location.

# %%
road_km = model.skims.road[config.reference_period, 1]
households = pd.read_parquet(files / "inputs" / "households.parquet").set_index("household_id")
zone_index = pd.Index(model.zone_ids)
distances = {}
for purpose, chosen, zone in (("work", commuters, "work_zone_id"), ("education", students, "school_zone_id")):
    home = zone_index.get_indexer(households.home_zone_id.loc[chosen.household_id])
    distances[purpose] = road_km[home, zone_index.get_indexer(chosen[zone])]
fig, ax = plt.subplots(figsize=(8, 4))
upper = np.quantile(np.concatenate(list(distances.values())), 0.99)
for purpose, distance in distances.items():
    ax.hist(distance, bins=30, range=(0, upper), density=True, histtype="step", label=purpose)
ax.set(title="Distance from home to the usual location", xlabel="road km", ylabel="density")
ax.legend()
pd.DataFrame({purpose: pd.Series(distance).describe() for purpose, distance in distances.items()}).round(2)
