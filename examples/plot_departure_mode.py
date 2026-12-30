# %% [raw]
# ---
# title: "Departure time and mode"
# description: "Mode shares and departure hours of every tour, departure terms by mode, and a parking charge."
# categories: [Step by step]
# order: 6
# ---

# %% [markdown]
# Departure time and mode are one nested logit over (pair of outbound and return periods, mode) for each tour, simulated
# as a single utility maximisation. Departure and return hours are then drawn within the chosen periods, around the
# person's earlier tours.

# %%
import shutil
import sys
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from aequilibrae.project.project import Project

from simpletour import departure_shares

temporary = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)  # removed when the example ends
root = Path(shutil.copytree("mount_isa", Path(temporary.name) / "mount_isa"))  # a copy of the example's project
files = root / "demand_model"  # the demand model's files
sys.path.insert(0, str(root))  # for the run module
from run.simpletour_aequilibrae import last_run  # noqa: E402  # ty: ignore

# %% [markdown]
# The coefficients are those of [`departure_mode.yml`](../files/departure-mode.qmd), whose page prints the example's:
# nesting, level of service, constants by car sufficiency, the hourly terms of each purpose and the
# [shifts of them by mode](../files/departure-mode.qmd#mode-departure), here of the car driver's departure hours.

# %% [markdown]
# ## Run
#
# The model runs from the run module of its project ([setting up a model](../setup.qmd)).

# %%
with Project.open(root) as project:
    model = project.run["demand_model"]()

tours = model.tours
columns = ["tour_id", "purpose", "mode", "out_period", "ret_period", "out_hour", "ret_hour"]
tours[columns].iloc[:: len(tours) // 8]

# %% [markdown]
# ## Mode shares
#
# Shares of the modes that the settings declare: Mount Isa has no public transport.

# %%
shares = pd.crosstab(tours.purpose, tours["mode"], normalize="index", dropna=False).fillna(0)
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
    of_purpose = tours[tours.purpose == purpose]
    for column, label in (("out_hour", "leaves home"), ("ret_hour", "leaves the destination")):
        ax.plot(range(24), np.bincount(of_purpose[column], minlength=24) / len(of_purpose), label=label)
    ax.set(title=purpose, xlabel="hour of day")
axes[0].set_ylabel("share of tours")
axes[0].legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# Work tours by the periods in which they leave and return:

# %%
work = tours[tours.purpose == "work"]
pairs = pd.crosstab(work.out_period, work.ret_period, normalize="all", dropna=False).fillna(0)
periods = [period.name for period in model.settings.periods]
fig, ax = plt.subplots(figsize=(6, 4.5))
image = ax.imshow(pairs, cmap="viridis")
ax.set_xticks(range(len(periods)), periods, rotation=45)
ax.set_yticks(range(len(periods)), periods)
ax.set(title="Work tours", xlabel="return", ylabel="outbound")
_ = fig.colorbar(image, ax=ax, label="share")

# %% [markdown]
# ## Departure terms by mode
#
# The hourly terms are shared by every mode, so modes differ in timing only as far as their times and costs differ by
# period. `mode_departure` names a CSV file that shifts them by mode, here the car driver's departure hours of escort,
# shopping, personal business and social tours. What the terms alone give, as though travel times were the same all day
# ([](`~simpletour.departure_shares`) with a `mode`):

# %%
purposes = ["escort", "shopping", "personal_business", "social"]
fig, axes = plt.subplots(1, 4, figsize=(12, 3.2), sharey=True, layout="constrained")
for ax, purpose in zip(axes, purposes, strict=True):
    for mode, label in ((None, "other modes"), ("car_driver", "car driver")):
        shares = departure_shares(files / "settings.yml", purpose, mode=mode)
        ax.plot(shares.sum(axis=1).to_numpy(), label=label)
    ax.set(title=purpose.replace("_", " "), xlabel="outbound hour")
    ax.set_xticks(range(0, 24, 4), shares.index[::4], rotation=45, fontsize=8)
axes[0].set_ylabel("share of tours")
_ = axes[0].legend(fontsize=8)

# %% [markdown]
# In a run, the shifts also act in the destination logsums, as they change what the mode is worth. Without them, on the
# same skims: the car driver's tours leaving home in each period. The shifts are positive on average, so they also act
# as a constant of the car driver, which the example doesn't offset: the total rises as well.

# %%
settings = yaml.safe_load((files / "settings.yml").read_text(encoding="utf-8"))
shutil.copytree(files / "coefficients", files / "unshifted")
file = files / "unshifted" / "departure_mode.yml"
coefficients = yaml.safe_load(file.read_text(encoding="utf-8"))
del coefficients["mode_departure"]
_ = file.write_text(yaml.safe_dump(coefficients, sort_keys=False), encoding="utf-8")
settings["coefficients"] = "unshifted"
_ = (files / "settings_unshifted.yml").write_text(yaml.safe_dump(settings, sort_keys=False), encoding="utf-8")


def run(settings_file):
    """A run of the demand model on the skims of the run above"""
    demand_model = last_run(root, files / settings_file)
    demand_model.run()
    return demand_model.tours


shifted, unshifted = run("settings.yml"), run("settings_unshifted.yml")
both = {
    name: t[t.purpose.isin(purposes) & (t["mode"] == "car_driver")].out_period.value_counts(sort=False)
    for name, t in (("without shifts", unshifted), ("with shifts", shifted))
}
table = pd.DataFrame(both)
table.index = table.index.astype(str)
table.loc["all"] = table.sum()
table.assign(change=table["with shifts"] - table["without shifts"])

# %% [markdown]
# ## A parking charge
#
# Add 10, in the model's currency, to the daily parking cost of the five zones with most jobs, and run the model again
# on the same skims, those that the run saved. The errors are keyed, so every change comes from the charge: in mode and
# time of day, and through the logsums in destinations, tour frequency and car ownership. The settings of this run
# take the land use from a file, in place of the project's zones layer.

# %%
landuse = model.landuse
charged = landuse[[f"emp_{sector}" for sector in model.settings.sectors]].sum(axis=1).nlargest(5).index
landuse.loc[charged, model.settings.parking_cost_column] += 10
landuse.reset_index().to_parquet(files / "landuse_charged.parquet")
settings = yaml.safe_load((files / "settings.yml").read_text(encoding="utf-8"))
settings["inputs"]["landuse"] = "landuse_charged.parquet"
_ = (files / "settings_charged.yml").write_text(yaml.safe_dump(settings, sort_keys=False), encoding="utf-8")

before, after = shifted, run("settings_charged.yml")
pd.DataFrame(
    {
        name: t["mode"][t.destination_id.isin(charged)].value_counts(sort=False)
        for name, t in (("before", before), ("after", after))
    }
).assign(change=lambda t: t.after - t.before)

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
pd.crosstab(stay.mode_before, stay.mode_after, rownames=["from"], colnames=["to"])
