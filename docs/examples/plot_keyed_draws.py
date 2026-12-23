# %% [raw]
# ---
# title: "Keyed draws: explicit error terms"
# description: "A new shopping centre moves only the tours it attracts, because every error term is fixed."
# categories: [Step by step]
# order: 10
# ---

# %% [markdown]
# Every error term is a hash of the seed, the step, the chooser and the alternative
# ([explicit error terms](../concepts/error-terms.qmd)): never stored, never redrawn. Here are the shopping
# destinations of the example, computed by the model, run from the run module of its project, and then by hand.

# %%
import dataclasses
import tempfile

import maps
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from aequilibrae.project.project import Project

from simpletour import keys
from simpletour._engine import _choice, _rng
from simpletour.examples import create_example
from simpletour.steps import destination
from simpletour.steps.common import ln_size, od_terms

temporary = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)  # removed when the example ends
root = create_example(temporary.name)  # the example's AequilibraE project
model = root / "demand_model"  # the model's files

with Project.open(root) as project:
    ctx = project.run["demand_model"]()

# %% [markdown]
# ## A draw depends on nothing else
#
# A chooser's key comes from the seed, the step and the person's own ids; an alternative's key from its zone id. The
# same pair gives the same error whether it is computed with all other choosers and zones or alone.

# %%
config, population, tours = ctx.settings, ctx.population, ctx.tours
zone_ids = ctx.landuse.zone_ids
shopping = config.purposes.index("shopping")
rows = np.flatnonzero(tours.purpose == shopping)
chooser = _rng.chooser_keys(
    config.seed,
    keys.TOUR_DESTINATION,
    population.person_id[tours.person_index[rows]],
    config.purpose_codes[tours.purpose[rows]],
    tours.instance[rows],
)
zones = _rng.alt_keys(zone_ids)
everything = _rng.gumbels(chooser, zones)
alone = _rng.gumbels(chooser[[41]], zones[[6]])
print(f"{everything.shape[0]:,} shopping tours x {everything.shape[1]} zones")
everything[41, 6], alone[0, 0]

# %% [markdown]
# ## The model's choice by hand
#
# The utility of each zone for each tour, from the coefficients, the size of the zone, the destination logsum of the
# tour's origin and of the person's logsum segment, and the distance:

# %%
coefficients = ctx.coefficients.tour_destination["shopping"]
distance, ln_distance = od_terms(ctx).astype(np.float64)
origin = tours.origin[rows]
segment = ctx.person_segment(ctx.segment, tours.person_index[rows])


def utility():
    size = ln_size(ctx.landuse, coefficients["size"]) + ctx.landuse.size(coefficients["zone_columns"])
    return (
        size
        + coefficients["logsum"] * ctx.logsums[origin, shopping, segment].astype(np.float64)
        + coefficients["distance"]["linear"] * distance[origin]
        + coefficients["distance"]["log"] * ln_distance[origin]
        + coefficients["intrazonal"] * np.eye(len(zone_ids))[origin]
    )


V = utility()
chosen = _choice.mnl_choose(V, chooser, zones)  # argmax of V plus the keyed errors
print(f"same zone as the model in {np.mean(chosen == tours.destination[rows]):.2%} of the tours")

# %% [markdown]
# ## A new shopping centre
#
# Add 500 retail jobs to a zone with many households and few shops, and choose again. Only its size term changes.

# %%
households = np.bincount(population.home_zone, minlength=len(zone_ids))
new = np.argmax(households / (1 + ctx.landuse.column("emp_retail")))
ctx.landuse.columns["emp_retail"] = ctx.landuse.column("emp_retail") + 500 * (np.arange(len(zone_ids)) == new)
after_V = utility()
destination.run(ctx)
keyed = ctx.tours.destination[rows]
moved = keyed != chosen
print(f"zone {zone_ids[new]}: {moved.sum():,} shopping tours change destination")
print(f"of those, {np.mean(keyed[moved] == new):.1%} go to the new centre")

# %% [markdown]
# ## Without fixed errors
#
# Inverse-CDF sampling draws one random number per tour and reads the choice off the cumulative probabilities. Even with
# the same numbers before and after, a change in one zone shifts the whole cumulative sum:


# %%
def inverse_cdf(utilities):
    weights = np.exp(utilities - utilities.max(axis=1, keepdims=True))
    cumulative = np.cumsum(weights, axis=1)
    u = _rng.uniforms(chooser, _rng.alt_keys(np.array([0])))[:, 0]
    return (cumulative < u[:, None] * cumulative[:, -1:]).sum(axis=1)


before_cdf, after_cdf = inverse_cdf(V), inverse_cdf(after_V)
results = {}
for name, old, after in (("keyed errors", chosen, keyed), ("inverse CDF", before_cdf, after_cdf)):
    changed = old != after
    results[name] = {
        "tours that change": changed.sum(),
        "to the new centre": np.sum(changed & (after == new)),
        "between other zones": np.sum(changed & (old != new) & (after != new)),
    }
pd.DataFrame(results).T

# %% [markdown]
# Redrawing the errors, as a different seed does, would change most destinations even without the new centre:

# %%
ctx.settings = dataclasses.replace(config, seed=config.seed + 1)
destination.run(ctx)
print(f"{np.mean(ctx.tours.destination[rows] != keyed):.0%} of the shopping tours change destination")

# %% [markdown]
# ## Where tours move
#
# Net change of the shopping tours arriving in each zone: lost (red) and gained (blue).


# %%
def net(before, after):
    changed = before != after
    n = len(zone_ids)
    return np.bincount(after[changed], minlength=n) - np.bincount(before[changed], minlength=n)


fig, axes = plt.subplots(1, 2, figsize=(11, 5.5), layout="constrained")
for ax, change, title in (
    (axes[0], net(chosen, keyed), "Keyed errors"),
    (axes[1], net(before_cdf, after_cdf), "Inverse CDF"),
):
    values = np.sign(change) * np.log10(1 + np.abs(change))
    limit = max(np.abs(values).max(), 1)
    maps.zone_map(ax, root, zone_ids, values, f"{title}: ±log10(1 + tours)", cmap="RdBu", vmin=-limit, vmax=limit)
