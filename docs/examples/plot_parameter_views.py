# %% [raw]
# ---
# title: "Parameter views"
# description: "The chain, choice tree, departure hours, values of time and distance decay, drawn from the files."
# categories: [Model parameters]
# order: 13
# ---

# %% [markdown]
# These functions read a model's settings, land use and coefficient files, without the population, so they show what
# the coefficients say before the model runs. Here they draw the Mount Isa example's.

# %%
import copy
import shutil
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from matplotlib.ticker import PercentFormatter

from simpletour import choice_tree, departure_shares, distance_decay, model_diagram, values_of_time

root = Path(shutil.copytree("mount_isa", Path(tempfile.mkdtemp()) / "mount_isa"))  # a copy of the example's project
settings = root / "demand_model" / "settings.yml"

# %% [markdown]
# ## The model
#
# [](`~simpletour.model_diagram`) draws the steps in the order they run, and the files that feed them.

# %%
model_diagram(settings)

# %% [markdown]
# ## The choice tree
#
# [](`~simpletour.choice_tree`) draws the nested logit of departure time and mode of one purpose: the nests with their
# scales, the modes, and under each mode its period pairs and hour pairs with the time scale. A nest with scale 1 adds
# no correlation between its modes.

# %%
choice_tree(settings, "work")

# %% [markdown]
# The tree follows the files. Give work tours their own nesting, with walk and bike in a nest of scale 0.6, and the two
# substitute for each other more than for the car modes:

# %%
file = settings.parent / "coefficients" / "departure_mode.yml"
coefficients = yaml.safe_load(file.read_text(encoding="utf-8"))
work = copy.deepcopy(coefficients["nesting"]["all"])
work["nest_scale"]["active"] = 0.6
coefficients["nesting"]["work"] = work
_ = file.write_text(yaml.safe_dump(coefficients, sort_keys=False), encoding="utf-8")
choice_tree(settings, "work")

# %% [markdown]
# Both diagrams are Mermaid text, which Jupyter, Quarto, GitHub and many editors draw.

# %% [markdown]
# ## Departure and return hours
#
# [](`~simpletour.departure_shares`) gives the shares of tours by outbound and return hour that
# the departure terms alone imply, as though travel times and costs were the same all day. A return is never earlier
# than the outbound leg, so half of the square is empty.

# %%
shares = departure_shares(settings, "work")

fig, ax = plt.subplots(figsize=(7, 5.5), layout="constrained")
image = ax.imshow(shares, origin="lower", cmap="viridis")
ax.set_xticks(range(0, 24, 3), shares.columns[::3])
ax.set_yticks(range(0, 24, 3), shares.index[::3])
ax.set(title="Work tours", xlabel="return hour", ylabel="outbound hour")
_ = fig.colorbar(image, ax=ax, label="share of tours", format=PercentFormatter(1, decimals=0))

# %% [markdown]
# ## Values of time
#
# [](`~simpletour.values_of_time`) puts each time coefficient over the cost coefficient, in currency per hour. The last
# row is a boarding beyond the first, in minutes of in-vehicle time. In this example they are the same for every
# purpose.

# %%
values_of_time(settings).round(1).T

# %% [markdown]
# ## Distance decay
#
# [](`~simpletour.distance_decay`) gives, for every destination choice, the factor by which distance multiplies the
# odds of a zone against an equal zone next door: here for the usual work and school locations, and for the
# destinations of the other tours.

# %%
distances = np.linspace(0, 20, 201)
before = distance_decay(settings, distances)

fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), sharey=True, layout="constrained")
usual = ["work", "primary", "secondary", "tertiary"]
others = ["escort", "shopping", "personal_business", "social"]
# Work and tertiary have the same coefficients, and escort and shopping nearly so: a dashed line shows both
before[usual].plot(ax=axes[0], style=["-", "-", "-", "--"], title="Usual locations")
before[others].plot(ax=axes[1], style=["-", "--", "-", "-"], title="Tour destinations")
axes[0].set_ylabel("factor on a zone's odds")
for ax in axes:
    ax.set_xlabel("road distance (km)")

# %% [markdown]
# ## Edit a coefficient
#
# The views follow the files. Make commuters less willing to travel, with a larger coefficient on the log of distance,
# and the work curve drops:

# %%
file = settings.parent / "coefficients" / "work_location.yml"
coefficients = yaml.safe_load(file.read_text(encoding="utf-8"))
coefficients["commute"]["distance"]["log"] = -1.2
_ = file.write_text(yaml.safe_dump(coefficients, sort_keys=False), encoding="utf-8")

work = pd.DataFrame({"estimated": before["work"], "edited": distance_decay(settings, distances)["work"]})
_ = work.plot(figsize=(8, 3.5), title="Work", xlabel="road distance (km)", ylabel="factor on a zone's odds")
