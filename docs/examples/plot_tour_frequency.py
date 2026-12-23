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

from simpletour import terms
from simpletour.examples import create_example

temporary = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)  # removed when the example ends
root = create_example(temporary.name)  # the example's AequilibraE project
model = root / "demand_model"  # the model's files

# %% [markdown]
# ## Coefficients
#
# The values under `all` apply to every purpose unless the purpose has its own.

# %%
print((model / "coefficients" / "tour_frequency.yml").read_text(encoding="utf-8"))

# %% [markdown]
# ## Run
#
# The model runs from the run module of its project ([setting up a model](../setup.qmd)). The tours are
# those of its last iteration, less any without an available destination or mode.

# %%
with Project.open(root) as project:
    ctx = project.run["demand_model"]()

tours, population = ctx.tours, ctx.population
purposes = np.array(ctx.settings.purposes)
print(f"{len(tours):,} tours, {len(tours) / len(population.person_id):.2f} per person")
pd.DataFrame(
    {
        "tour_id": tours.tour_id,
        "person_id": population.person_id[tours.person_index],
        "purpose": purposes[tours.purpose],
        "instance": tours.instance,
    }
).head(8)

# %% [markdown]
# ## Rates by person type
#
# Tours per person and day.

# %%
kind = np.array(terms.PERSON_TYPES)[population.person_type]
persons = pd.Series(kind).value_counts()
rates = pd.crosstab(kind[tours.person_index], purposes[tours.purpose]).div(persons, axis=0)
rates = rates.reindex(index=list(terms.PERSON_TYPES), columns=list(purposes)).fillna(0)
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
count = np.bincount(tours.person_index, minlength=len(population.person_id))
daily = pd.crosstab(kind, np.minimum(count, 4), normalize="index").reindex(list(terms.PERSON_TYPES))
daily = daily.rename(columns={4: "4+"})
ax = daily.plot.barh(stacked=True, figsize=(9, 4.5), width=0.8, colormap="viridis")
ax.invert_yaxis()
ax.set(title="How many tours a person makes", xlabel="share of persons", ylabel="")
_ = ax.legend(title="tours", fontsize=8, loc="center left", bbox_to_anchor=(1, 0.5))
