# %% [raw]
# ---
# title: "Departure time and mode"
# description: "Mode shares and departure hours of every tour, and the response to a parking charge."
# categories: [Step by step]
# order: 6
# ---

# %% [markdown]
# Departure time and mode are one nested logit over (pair of outbound and return periods, mode) for each tour, simulated
# as a single utility maximisation. Departure and return hours are then drawn within the chosen periods, around the
# person's earlier tours.

# %%
import sys
import tempfile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from aequilibrae.project.project import Project

from simpletour.examples import create_example

temporary = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)  # removed when the example ends
root = create_example(temporary.name)  # the example's AequilibraE project
files = root / "demand_model"  # the demand model's files
sys.path.insert(0, str(root))  # for the run module
from run.simpletour_aequilibrae import last_run  # noqa: E402  # ty: ignore

# %% [markdown]
# ## Coefficients
#
# Nesting, level of service and constants (by car sufficiency: no car, fewer cars than adults, one per adult) of the
# coefficient file, then the hourly constants and duration term of work tours in its `departure` section.

# %%
coefficients = yaml.safe_load((files / "coefficients" / "departure_mode.yml").read_text(encoding="utf-8"))
for section in ("nesting", "utility", "constants"):
    print(yaml.safe_dump({section: coefficients[section]}, sort_keys=False, default_flow_style=None, width=110))

# %%
print(yaml.safe_dump({"work": coefficients["departure"]["work"]}, sort_keys=False, default_flow_style=None, width=110))

# %% [markdown]
# ## Run
#
# The model runs from the run module of its project ([setting up a model](../setup.qmd)).

# %%
with Project.open(root) as project:
    model = project.run["demand_model"]()

tours = model.tours
purposes = np.array(model.settings.purposes)
modes = model.modes  # the names of the modes by code, the `mode` of the tours
periods = np.array([p.name for p in model.settings.periods])
pd.DataFrame(
    {
        "tour_id": tours.tour_id,
        "purpose": purposes[tours.purpose],
        "mode": tours["mode"].map(modes),
        "out": periods[tours.out_period],
        "back": periods[tours.ret_period],
        "leaves": tours.out_clock_hour,
        "returns": tours.ret_clock_hour,
    }
).iloc[:: len(tours) // 8]

# %% [markdown]
# ## Mode shares
#
# Shares of the modes that the settings declare: Mount Isa has no public transport.

# %%
shares = pd.crosstab(purposes[tours.purpose], tours["mode"].map(modes), normalize="index")
shares = shares.reindex(index=purposes, columns=list(modes.values()), fill_value=0)
shares = shares.rename_axis(index="purpose", columns="mode")
shares.round(3)

# %% [markdown]
# Work tours next to the journey to work of the 2021 Census. The coefficients were estimated on Toowoomba and nothing is
# calibrated, so the two differ: [calibration](calibration.ipynb) closes the gap.

# %%
targets = yaml.safe_load((root / "development" / "calibration_targets.yml").read_text(encoding="utf-8"))
census = pd.Series(targets["mode_shares"]["work"])
pd.DataFrame({"model": shares.loc["work", census.index], "Census": census}).round(3)

# %% [markdown]
# ## Departure and return hours

# %%
fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharex=True, sharey=True)
for ax, purpose in zip(axes, ("work", "education", "shopping"), strict=True):
    of_purpose = tours[purposes[tours.purpose] == purpose]
    for column, label in (("out_clock_hour", "leaves home"), ("ret_clock_hour", "leaves the destination")):
        ax.plot(range(24), np.bincount(of_purpose[column], minlength=24) / len(of_purpose), label=label)
    ax.set(title=purpose, xlabel="hour of day")
axes[0].set_ylabel("share of tours")
axes[0].legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# Work tours by the periods in which they leave and return:

# %%
work = tours[purposes[tours.purpose] == "work"]
pairs = pd.crosstab(work.out_period, work.ret_period, normalize="all")
pairs = pairs.reindex(index=range(len(periods)), columns=range(len(periods)), fill_value=0)
fig, ax = plt.subplots(figsize=(6, 4.5))
image = ax.imshow(pairs, cmap="viridis")
ax.set_xticks(range(len(periods)), periods, rotation=45)
ax.set_yticks(range(len(periods)), periods)
ax.set(title="Work tours", xlabel="return", ylabel="outbound")
_ = fig.colorbar(image, ax=ax, label="share")

# %% [markdown]
# ## A parking charge
#
# Add 10, in the model's currency, to the daily parking cost of the five zones with most jobs, and run the model again
# on the same skims, those that the run saved. The errors are keyed, so every change comes from the charge: in mode and
# time of day, and through the logsums in destinations, tour frequency and car ownership.

# %%
landuse = pd.read_parquet(files / "inputs" / "landuse.parquet")
jobs = landuse[[f"emp_{sector}" for sector in model.settings.sectors]].sum(axis=1)
charged = landuse.zone_id[jobs.nlargest(5).index]
column = model.settings.parking_cost_column
landuse[column] = landuse[column] + 10 * landuse.zone_id.isin(charged)
landuse.to_parquet(files / "inputs" / "landuse_charged.parquet")
settings = yaml.safe_load((files / "settings.yml").read_text(encoding="utf-8"))
settings["inputs"]["landuse"] = "inputs/landuse_charged.parquet"
_ = (files / "settings_charged.yml").write_text(yaml.safe_dump(settings, sort_keys=False), encoding="utf-8")


def run(settings_file):
    """A run of the demand model on the skims of the run above"""
    demand_model = last_run(root, files / settings_file)
    demand_model.run()
    return demand_model.tours


before, after = run("settings.yml"), run("settings_charged.yml")
pd.DataFrame(
    {
        name: t["mode"][t.destination_id.isin(charged)].map(modes).value_counts()
        for name, t in (("before", before), ("after", after))
    }
).reindex(list(modes.values())).fillna(0).astype(int).assign(change=lambda t: t.after - t.before)

# %% [markdown]
# Of the tours to the charged zones, those that still go there change mode or not, and the others go elsewhere:

# %%
both = before.merge(after, on="tour_id", suffixes=("_before", "_after"))
charged_before = both[both.destination_id_before.isin(charged)]
stay = charged_before[charged_before.destination_id_after == charged_before.destination_id_before]
print(f"{len(charged_before):,} tours went to the charged zones: {len(stay):,} still do")
print(f"{(stay.mode_before != stay.mode_after).sum():,} of those change mode")
elsewhere = both[~both.destination_id_before.isin(charged)]
print(f"{(elsewhere.mode_before != elsewhere.mode_after).sum():,} of {len(elsewhere):,} other tours change mode")
pd.crosstab(stay.mode_before.map(modes), stay.mode_after.map(modes), rownames=["from"], colnames=["to"])
