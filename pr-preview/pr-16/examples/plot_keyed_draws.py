# %% [raw]
# ---
# title: "Keyed draws: explicit error terms"
# description: "A new shopping centre moves only the tours it attracts, because every error term is fixed."
# categories: [Step by step]
# order: 10
# ---

# %% [markdown]
# Every error term is a hash of the seed, the step, the chooser and the alternative ([explicit error
# terms](../concepts/error-terms.qmd)): never stored, never redrawn. A scenario therefore moves only the choices that it
# changes.

# %%
import sys
import tempfile

import maps
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from aequilibrae.project.project import Project

from simpletour import DemandModel
from simpletour.examples import create_example

temporary = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)  # removed when the example ends
root = create_example(temporary.name)  # the example's AequilibraE project
files = root / "demand_model"  # the demand model's files
sys.path.insert(0, str(root))  # for the run module
from run.simpletour_aequilibrae import last_run  # noqa: E402  # ty: ignore

with Project.open(root) as project:
    project.run["demand_model"]()
settings = yaml.safe_load((files / "settings.yml").read_text(encoding="utf-8"))


def run(name, **changes):
    """A run of the demand model with changed settings, on the skims of the run above"""
    path = files / f"settings_{name}.yml"
    path.write_text(yaml.safe_dump(settings | changes, sort_keys=False), encoding="utf-8")
    model = last_run(root, path)
    model.run()
    return model


# %% [markdown]
# ## Draws depend on nothing else
#
# A chooser's key comes from the seed, the step and the person's own ids; an alternative's key from its id. So the same
# inputs give the same choices with any number of threads:

# %%
base = run("base")
one_thread = run("one_thread", threads=1)
print(f"{len(base.tours):,} tours, the same with one thread: {base.tours.equals(one_thread.tours)}")

# %% [markdown]
# ## A new shopping centre
#
# Add 500 retail jobs to a zone with many households and few shops, and run the model again.

# %%
landuse = pd.read_parquet(files / "inputs" / "landuse.parquet")
households = pd.read_parquet(files / "inputs" / "households.parquet").home_zone_id.value_counts()
ratio = households.reindex(landuse.zone_id, fill_value=0).to_numpy() / (1 + landuse.emp_retail.to_numpy())
new = landuse.zone_id.iloc[np.argmax(ratio)]
landuse.loc[landuse.zone_id == new, "emp_retail"] += 500
landuse.to_parquet(files / "inputs" / "landuse_centre.parquet")
centre = run("centre", inputs=settings["inputs"] | {"landuse": "inputs/landuse_centre.parquet"})
shopping = list(base.settings.purposes).index("shopping")


def compare(scenario):
    """The shopping tours of both the base and a scenario, and their destinations in each"""
    tours = base.tours.merge(scenario.tours, on="tour_id", suffixes=("_before", "_after"))
    return tours[tours.purpose_before == shopping]


keyed = compare(centre)
moved = keyed.destination_id_before != keyed.destination_id_after
print(f"zone {new}: {moved.sum():,} of {len(keyed):,} shopping tours change destination")
print(f"of those, {(keyed.destination_id_after[moved] == new).mean():.1%} go to the new centre")

# %% [markdown]
# Better access to shops also adds shopping tours:

# %%
pd.Series({name: int((m.tours.purpose == shopping).sum()) for name, m in (("base", base), ("new centre", centre))})

# %% [markdown]
# ## Without fixed errors
#
# A model that draws new random numbers in every run is like one with another seed. Run the base with another seed:
# nothing about the city changes, but most destinations do. `load_state` refuses the state of another seed, as scenarios
# must share their base's, so this model takes the base's skims array by array.

# %%
path = files / "settings_seed.yml"
path.write_text(yaml.safe_dump(settings | {"seed": settings["seed"] + 1}, sort_keys=False), encoding="utf-8")
other = DemandModel(path)
for array in ("road", "road_zs", "road_sz", "transit", "transit_zs", "transit_sz", "active"):
    getattr(other.skims, array)[:] = getattr(base.skims, array)
other.run()
redrawn = compare(other)
changed = redrawn.destination_id_before != redrawn.destination_id_after
print(f"{changed.mean():.0%} of the shopping tours change destination")

# %% [markdown]
# ## Where tours move
#
# Net change of the shopping tours arriving in each zone: lost (red) and gained (blue).


# %%
def net(tours):
    changed = tours[tours.destination_id_before != tours.destination_id_after]
    gained = changed.destination_id_after.value_counts().reindex(base.zone_ids, fill_value=0)
    lost = changed.destination_id_before.value_counts().reindex(base.zone_ids, fill_value=0)
    return (gained - lost).to_numpy()


fig, axes = plt.subplots(1, 2, figsize=(11, 5.5), layout="constrained")
for ax, change, title in ((axes[0], net(keyed), "A new centre"), (axes[1], net(redrawn), "Another seed")):
    values = np.sign(change) * np.log10(1 + np.abs(change))
    limit = max(np.abs(values).max(), 1)
    maps.zone_map(ax, root, base.zone_ids, values, f"{title}: ±log10(1 + tours)", cmap="RdBu", vmin=-limit, vmax=limit)
