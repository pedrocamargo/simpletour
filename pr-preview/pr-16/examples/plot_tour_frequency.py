# %% [raw]
# ---
# title: "Tour frequency"
# description: "How many tours of each purpose every person makes, by person type."
# categories: [Step by step]
# order: 4
# ---

# %% [markdown]
# For each purpose, a chain of binary logits decides whether a person makes a first tour, then another, up to the
# purpose's maximum. Purposes are chosen in the order of the settings, so tours already chosen enter the later ones.
# A logsum links tour-making to accessibility: for work and education, the mode and departure-time logsum from home to
# the person's usual location (persons without one, such as those who work from home, make no such tours); for the other
# purposes, the destination logsum of the home zone.

# %%
import tempfile

import numpy as np
import pandas as pd
from aequilibrae.project.project import Project

from simpletour import PERSON_TYPES, read_person_types
from simpletour.examples import create_example

temporary = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)  # removed when the example ends
root = create_example(temporary.name)  # the example's AequilibraE project
files = root / "demand_model"  # the demand model's files

# %% [markdown]
# ## Coefficients
#
# The values under `all` apply to every purpose unless the purpose has its own.

# %%
print((files / "coefficients" / "tour_frequency.yml").read_text(encoding="utf-8"))

# %% [markdown]
# ## Run
#
# The model runs from the run module of its project ([setting up a model](../setup.qmd)). The tours are
# those of its last iteration, less any without an available destination or mode.

# %%
with Project.open(root) as project:
    model = project.run["demand_model"]()

tours = model.tours
purposes = np.array(model.settings.purposes)
print(f"{len(tours):,} tours, {len(tours) / len(model.persons):.2f} per person")
tours.assign(purpose=purposes[tours.purpose])[["tour_id", "person_id", "purpose", "instance"]].head(8)

# %% [markdown]
# ## Rates by person type
#
# Tours per person and day. [`read_person_types`](`~simpletour.read_person_types`) gives the type that the model gives
# each person.

# %%
types = read_person_types(
    files / "settings.yml",
    files / "inputs" / "households.parquet",
    files / "inputs" / "persons.parquet",
    model.zone_ids,
).astype(str)
kind = types.loc[tours.person_id].to_numpy()
persons = types.value_counts()
rates = pd.crosstab(kind, purposes[tours.purpose]).div(persons, axis=0)
rates = rates.reindex(index=list(PERSON_TYPES), columns=list(purposes)).fillna(0)
rates = rates.rename_axis(index="person type", columns="purpose")
rates.assign(persons=persons).round(3)

# %%
ax = rates.plot.barh(stacked=True, figsize=(9, 4.5), width=0.8, colormap="tab10")
ax.invert_yaxis()
ax.set(title="Tours per person and day, by purpose", xlabel="tours", ylabel="")
_ = ax.legend(title="", fontsize=8)

# %% [markdown]
# ## Tours per person

# %%
count = tours.person_id.value_counts().reindex(types.index, fill_value=0)
daily = pd.crosstab(types.to_numpy(), np.minimum(count.to_numpy(), 4), normalize="index").reindex(list(PERSON_TYPES))
daily = daily.rename(columns={4: "4+"})
ax = daily.plot.barh(stacked=True, figsize=(9, 4.5), width=0.8, colormap="viridis")
ax.invert_yaxis()
ax.set(title="How many tours a person makes", xlabel="share of persons", ylabel="")
_ = ax.legend(title="tours", fontsize=8, loc="center left", bbox_to_anchor=(1, 0.5))
