# %% [raw]
# ---
# title: "A scenario with long-term decisions fixed"
# description: "Slower roads into the centre in an AequilibraE scenario, with long-term decisions fixed or simulated."
# categories: [Full example]
# order: 2
# ---

# %% [markdown]
# Where people work and study, whether they work from home and how many cars their household owns change over years:
# these are the model's [long-term decisions](../concepts/index.qmd#long-and-short-term). Tours, destinations, times,
# modes and stops can change from one day to the next. A scenario can keep the long-term decisions of its base, which
# shows the short-term response alone, or simulate them again. Here the roads into the centre of Mount Isa get slower,
# and the model runs both ways.

# %%
import shutil
import tempfile
import time
from pathlib import Path

import maps
import matplotlib.pyplot as plt
import pandas as pd
from aequilibrae.project.project import Project

from simpletour import compare, consumer_surplus

temporary = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)  # removed when the example ends
root = Path(shutil.copytree("mount_isa", Path(temporary.name) / "mount_isa"))  # a copy of the example's project

# %% [markdown]
# ## The base
#
# A run of the model as it is ([a full run](aequilibrae_project.ipynb)), with its number of feedback iterations and its
# run time:


# %%
def run(**arguments):
    """The model of a run in the active scenario, its feedback iterations and the seconds it took"""
    start = time.perf_counter()
    model = project.run["demand_model"](**arguments)
    seconds = time.perf_counter() - start
    iterations = len(pd.read_csv(project.project_base_path / "demand_results" / "convergence.csv"))
    return model, iterations, seconds


project = Project.open(root)
runs = {"base": run()}
base, iterations, seconds = runs["base"]
print(f"{iterations} iterations in {seconds:.1f} s")

# %% [markdown]
# ## The scenario
#
# Driving takes twice as long on the roads within 2 km of the zone with the most jobs.

# %%
jobs = base.landuse.filter(like="emp_").sum(axis=1)
nodes = project.tables.nodes.data.set_index("node_id")
links = project.tables.links.data
metres = links.estimate_utm_crs()
centre = nodes.loc[[jobs.idxmax()]].to_crs(metres).geometry.iloc[0]
roads = links.modes.str.contains("c") & (links.link_type != "centroid_connector")
slowed = links[roads & (links.to_crs(metres).distance(centre) < 2000)]
print(f"{len(slowed):,} of {roads.sum():,} road links")

# %%
# thumbnail: 1
fig, ax = plt.subplots(figsize=(7, 7), layout="constrained")
_ = maps.base_map(ax, root, base.zone_ids, "Roads that take twice as long")
_ = slowed.plot(ax=ax, color="crimson", linewidth=1)

# %% [markdown]
# Each way of running it is an AequilibraE scenario: a copy of the project's databases in `scenarios/<name>/`, with its
# own results database, `demand_results/` and `matrices/`. The roads are slowed in the scenario's network, and the
# scenario gets its own copy of the demand model's files, whose settings can then differ from the base's, and of the
# population's tables, from which its run makes the base's population again, with the same seed. With a scenario
# active, `project.run` runs the same code on it. The run starts from the road skims and shadow prices of the base
# (`warm_start`).


# %%
def scenario(name, settings=""):
    """Run the slower roads in a new scenario, with `settings` added to its settings file"""
    project.use_scenario("root")
    project.clone_scenario(name)
    project.use_scenario(name)
    with project.db_connection as conn:
        conn.executemany(
            "UPDATE links SET free_flow_time = 2 * free_flow_time WHERE link_id = ?",
            [(link,) for link in slowed.link_id.tolist()],
        )
    files = shutil.copytree(root / "demand_model", project.project_base_path / "demand_model")
    shutil.copytree(root / "inputs", project.project_base_path / "inputs")
    with (files / "settings.yml").open("a", encoding="utf-8") as file:
        file.write(settings)
    return run(warm_start="../..")


# %% [markdown]
# ## Long-term decisions fixed
#
# `long_term_decisions` in a settings file names the household and person choices of an earlier run, relative to the
# settings file. The model loads them, and every iteration makes only the short-term decisions. Here they are those of
# the base's last iteration:

# %%
fixed_settings = f"""
long_term_decisions:
  households: ../../../demand_results/household_choices_iter_{iterations:02d}.parquet
  persons: ../../../demand_results/person_choices_iter_{iterations:02d}.parquet
"""
print(fixed_settings)
runs["fixed"] = scenario("slow_centre_fixed", fixed_settings)

# %% [markdown]
# ## Long-term decisions simulated
#
# The same network with the base's settings, so that work and school locations and car ownership respond to it too:

# %%
runs["simulated"] = scenario("slow_centre_simulated")
project.use_scenario("root")
project.list_scenarios().scenario_name.tolist()

# %%
project.close()
models = {name: model for name, (model, _, _) in runs.items()}

# %% [markdown]
# ## Do work zones move?
#
# Persons and households whose long-term decisions differ from the base's. With the decisions fixed there are none. The
# example's car ownership coefficients have no accessibility terms, so the cars don't respond to the roads either way.


# %%
def changed(model):
    persons, households = model.persons, model.households
    return {
        "usual work zone, or working from home": (persons.work_zone_id != base.persons.work_zone_id).sum(),
        "usual school zone": (persons.school_zone_id != base.persons.school_zone_id).sum(),
        "cars of the household": (households.cars != base.households.cars).sum(),
    }


pd.DataFrame({name: changed(models[name]) for name in ("fixed", "simulated")})

# %% [markdown]
# ## Tours
#
# Tours of each purpose a day:

# %%
tours = pd.DataFrame({name: model.tours.purpose.value_counts(sort=False) for name, model in models.items()})
tours.loc["all"] = tours.sum()
tours

# %% [markdown]
# Of the tours that the base also makes, those that change:


# %%
def response(model):
    both = base.tours.merge(model.tours, on="tour_id", suffixes=("_base", ""))
    other_time = (both.out_period != both.out_period_base) | (both.ret_period != both.ret_period_base)
    return {
        "tours also in the base": len(both),
        "another destination": (both.destination_id != both.destination_id_base).sum(),
        "another mode": (both["mode"] != both.mode_base).sum(),
        "another departure or return period": other_time.sum(),
    }


pd.DataFrame({name: response(models[name]) for name in ("fixed", "simulated")})

# %% [markdown]
# ## Mode shares
#
# Share of tours by mode (%), and the change from the base in percentage points:

# %%
shares = pd.DataFrame(
    {name: model.tours["mode"].value_counts(normalize=True, sort=False) for name, model in models.items()}
)
shares = 100 * shares
shares.round(2)

# %%
change = shares[["fixed", "simulated"]].sub(shares.base, axis=0)
ax = change.plot.bar(figsize=(8, 4), rot=0)
ax.axhline(0, color="grey", linewidth=0.8)
_ = ax.set(title="Change of the mode shares from the base", ylabel="percentage points")

# %% [markdown]
# ## Compared with the base
#
# [](`~simpletour.compare`) gives tours, trips, distances and parking payments of a scenario against its base, by
# purpose, mode or period. With the long-term decisions fixed, the vehicle km by purpose:

# %%
table = compare(base, models["fixed"], by=["purpose"])
table[["purpose", "vehicle_km_base", "vehicle_km_scenario", "vehicle_km_change"]].round(0)

# %% [markdown]
# [](`~simpletour.consumer_surplus`) values the change for the persons, from the logsums of the two runs, which need
# the same persons and long-term decisions: those of the scenario with them fixed. The surplus is in currency per day,
# negative for a loss ([welfare](../concepts/welfare.qmd)). The destinations of escort and social tours don't read the
# logsums here, so their surplus includes the moves between zones, as the warning says:

# %%
consumer_surplus(base, models["fixed"], by=["purpose"]).round(0)

# %% [markdown]
# ## Run times
#
# Both scenarios start from the base's skims. With the long-term decisions fixed, no iteration chooses work and school
# locations or car ownership. On a model this small those choices are a minor part of a run, most of whose time goes
# into making the synthetic population, so these times say little about what fixing them saves.

# %%
times = {name: {"iterations": n, "seconds": round(s, 1)} for name, (_, n, s) in runs.items()}
pd.DataFrame.from_dict(times, orient="index")
