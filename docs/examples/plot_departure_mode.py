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
import tempfile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from aequilibrae.project.project import Project

from simpletour import terms
from simpletour.examples import create_example
from simpletour.steps import departure_mode

temporary = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)  # removed when the example ends
root = create_example(temporary.name)  # the example's AequilibraE project
model = root / "demand_model"  # the model's files

# %% [markdown]
# ## Coefficients
#
# Nesting, level of service and constants (by car sufficiency: no car, fewer cars than adults, one per adult) of the
# coefficient file, then the hourly constants and duration term of work tours in its `departure` section.

# %%
coefficients = yaml.safe_load((model / "coefficients" / "departure_mode.yml").read_text(encoding="utf-8"))
for section in ("nesting", "utility", "constants"):
    print(yaml.safe_dump({section: coefficients[section]}, sort_keys=False, default_flow_style=None, width=110))

# %%
print(yaml.safe_dump({"work": coefficients["departure"]["work"]}, sort_keys=False, default_flow_style=None, width=110))

# %% [markdown]
# ## Run
#
# The model runs from the run module of its project ([setting up a model](../setup.qmd)). Departure time
# and mode then runs once more, on the skims of the run, with `expected=True`, which also sums the probabilities of the
# tours by purpose, as calibration compares them with its targets.

# %%
with Project.open(root) as project:
    ctx = project.run["demand_model"]()
departure_mode.run(ctx, expected=True)

tours, config = ctx.tours, ctx.settings
purposes = np.array(config.purposes)
modes = np.array(terms.MODES)
periods = np.array([p.name for p in config.periods])


def clock(hour):
    return (config.day_start + hour.astype(int)) % 24


pd.DataFrame(
    {
        "tour_id": tours.tour_id,
        "purpose": purposes[tours.purpose],
        "mode": modes[tours.mode],
        "out": periods[tours.out_period],
        "back": periods[tours.ret_period],
        "leaves": clock(tours.out_hour),
        "returns": clock(tours.ret_hour),
    }
).iloc[:: len(tours) // 8]

# %% [markdown]
# ## Mode shares
#
# Expected shares of the modes that the settings enable: Mount Isa has no public transport.

# %%
expected = ctx.expected_departure["mode"]
shares = pd.DataFrame(expected / expected.sum(axis=1, keepdims=True), index=purposes, columns=modes)
enabled = modes[config.modes_enabled.astype(bool)]
shares[enabled].round(3)

# %% [markdown]
# Work tours next to the journey to work of the 2021 Census. The coefficients were estimated on Toowoomba and nothing is
# calibrated, so the two differ: [calibration](calibration.ipynb) closes the gap.

# %%
targets = yaml.safe_load((model / "calibration_targets.yml").read_text(encoding="utf-8"))
census = pd.Series(targets["mode_shares"]["work"])
pd.DataFrame({"model": shares.loc["work", census.index], "Census": census}).round(3)

# %% [markdown]
# ## Departure and return hours

# %%
hours = (config.day_start + np.arange(24)) % 24
order = np.argsort(hours)
fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharex=True, sharey=True)
for ax, purpose in zip(axes, ("work", "education", "shopping"), strict=True):
    row = config.purposes.index(purpose)
    for measure, label in (("out_hour", "leaves home"), ("ret_hour", "leaves the destination")):
        sums = ctx.expected_departure[measure][row]
        ax.plot(hours[order], (sums / sums.sum())[order], label=label)
    ax.set(title=purpose, xlabel="hour of day")
axes[0].set_ylabel("share of tours")
axes[0].legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# Work tours by the periods in which they leave and return:

# %%
of_work = tours.purpose == config.purposes.index("work")
pairs = pd.crosstab(tours.out_period[of_work], tours.ret_period[of_work], normalize="all")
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
# Add 10, in the model's currency, to the daily parking cost of the five zones with most jobs, and choose departure time
# and mode again. Destinations stay, as in the short run; a full run would also pass the change through the logsums to
# destinations, tours and cars. The errors are keyed, so every change comes from the charge: tours to the charged
# zones, and a few other tours of the same persons, whose hours may not overlap the new ones.

# %%
jobs = ctx.landuse.size({f"emp_{sector}": 1.0 for sector in config.sectors})
charged = np.zeros(len(jobs), bool)
charged[np.argsort(jobs)[-5:]] = True
to_charged = charged[tours.destination]
before = tours.mode.copy()
ctx.landuse.columns[config.parking_cost_column] = ctx.landuse.column(config.parking_cost_column) + 10 * charged
departure_mode.run(ctx)
after = ctx.tours.mode

moved = before != after
print(f"{to_charged.sum():,} tours go to the charged zones, {moved[to_charged].sum():,} of them change mode")
print(f"{moved[~to_charged].sum()} tours to other zones change mode")
table = pd.DataFrame(
    {
        "before": pd.Series(modes[before[to_charged]]).value_counts(),
        "after": pd.Series(modes[after[to_charged]]).value_counts(),
    }
).reindex(enabled)
table = table.fillna(0).astype(int).assign(change=lambda t: t.after - t.before)
table

# %%
pd.crosstab(pd.Series(modes[before[moved]], name="from"), pd.Series(modes[after[moved]], name="to"))
