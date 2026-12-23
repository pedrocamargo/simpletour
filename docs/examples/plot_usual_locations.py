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
from aequilibrae.project.project import Project

from simpletour.examples import create_example
from simpletour.steps import location

temporary = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)  # removed when the example ends
root = create_example(temporary.name)  # the example's AequilibraE project
model = root / "demand_model"  # the model's files

# %% [markdown]
# ## Coefficients

# %%
print((model / "coefficients" / "work_location.yml").read_text(encoding="utf-8"))

# %%
print((model / "coefficients" / "school_location.yml").read_text(encoding="utf-8"))

# %% [markdown]
# ## Run
#
# The model runs from the run module of its project ([setting up a model](../setup.qmd)). In every feedback
# iteration, the location step follows the destination logsums of departure time and mode.

# %%
with Project.open(root) as project:
    ctx = project.run["demand_model"]()

# %% [markdown]
# ## Shadow pricing
#
# Each update moves the price of a zone by ln(target / expected workers) and extrapolates from the previous updates, on
# expected values, without simulating anyone. The step logs the largest relative error over the zones at every update;
# `damping`, `tolerance` and `max_iterations` are in the coefficient files. To follow the pricing, the step runs
# again here, on the skims of the run, from zero prices.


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
log = logging.getLogger("simpletour.steps.location")
log.setLevel(logging.DEBUG)
log.addHandler(pricing)
ctx.shadow_prices.clear()  # of the run
location.run(ctx)
trajectory = pd.DataFrame(pricing.rows, columns=["location", "iteration", "error"])

# %%
# thumbnail: 1
fig, ax = plt.subplots(figsize=(8, 4))
for name, rows in trajectory.groupby("location", sort=False):
    ax.semilogy(rows.iteration, rows.error, marker="o", label=name)
tolerance = ctx.coefficients.work_location["shadow_pricing"]["tolerance"]
ax.axhline(tolerance, color="grey", linestyle=":", label="tolerance")
ax.set(title="Shadow pricing from zero", xlabel="update", ylabel="largest |expected / target - 1|")
_ = ax.legend()

# %% [markdown]
# The prices stay in the context, and every feedback iteration starts from them. Running the step again shows how little
# is left to do:

# %%
pricing.rows.clear()
location.run(ctx)
pd.DataFrame(pricing.rows, columns=["location", "iteration", "error"])

# %% [markdown]
# ## Working from home
#
# `work_zone` is -2 for those who work from home full time.

# %%
population, config = ctx.population, ctx.settings
workers = population.worker > 0
home_based = pd.Series(ctx.work_zone[workers] == -2)
by_sector = home_based.groupby(np.array(config.sectors)[population.industry[workers]]).mean()
print(f"{workers.sum():,} workers, {home_based.mean():.1%} from home")
by_sector.reindex(config.sectors).round(3)

# %% [markdown]
# ## Jobs and workers
#
# The targets are each sector's jobs, scaled to the commuters of that sector, and each level's school places, scaled to
# its students.

# %%
commuters = np.flatnonzero(ctx.work_zone >= 0)
students = np.flatnonzero(ctx.school_zone >= 0)
n_zones = len(ctx.landuse.zone_ids)
fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.8))
for ax, names, prefix, chosen, kind, zone in (
    (left, config.sectors, "emp", commuters, population.industry, ctx.work_zone),
    (right, config.school_levels, "enrol", students, population.student - 1, ctx.school_zone),
):
    for k, name in enumerate(names):
        of_kind = chosen[kind[chosen] == k]
        capacity = ctx.landuse.column(f"{prefix}_{name}")
        if len(of_kind):
            target = capacity * len(of_kind) / capacity.sum()
            ax.scatter(target, np.bincount(zone[of_kind], minlength=n_zones), s=12, label=name)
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
# For the two sectors with most jobs. A positive price makes a zone more attractive than its jobs alone would, a
# negative one less.

# %%
jobs = {sector: ctx.landuse.column(f"emp_{sector}") for sector in config.sectors}
largest = sorted(config.sectors, key=lambda sector: -jobs[sector].sum())[:2]
fig, axes = plt.subplots(1, 2, figsize=(11, 5.5), layout="constrained")
for ax, sector in zip(axes, largest, strict=True):
    price = np.where(jobs[sector] > 0, ctx.shadow_prices["work"][config.sectors.index(sector)], np.nan)
    limit = np.nanmax(np.abs(price))
    maps.zone_map(
        ax, root, ctx.landuse.zone_ids, price, f"Shadow price, {sector}", cmap="RdBu_r", vmin=-limit, vmax=limit
    )

# %% [markdown]
# ## Distances
#
# Road distance of the reference period from home to the usual location.

# %%
road_km = ctx.skims.road[config.reference_period, 1]
home = population.home_zone[population.household_index]
distances = {
    "work": road_km[home[commuters], ctx.work_zone[commuters]],
    "education": road_km[home[students], ctx.school_zone[students]],
}
fig, ax = plt.subplots(figsize=(8, 4))
upper = np.quantile(np.concatenate(list(distances.values())), 0.99)
for purpose, distance in distances.items():
    ax.hist(distance, bins=30, range=(0, upper), density=True, histtype="step", label=purpose)
ax.set(title="Distance from home to the usual location", xlabel="road km", ylabel="density")
ax.legend()
pd.DataFrame({purpose: pd.Series(distance).describe() for purpose, distance in distances.items()}).round(2)
