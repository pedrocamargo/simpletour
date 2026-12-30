# %% [raw]
# ---
# title: "A survey for estimation"
# description: "Make a survey from a run of the model, and check each step's likelihood against the engine."
# categories: [Estimation]
# order: 20
# ---

# %% [markdown]
# [`simpletour.estimation`](`~simpletour.estimation.Survey`) estimates coefficients from a household travel survey with
# Biogeme, on data that the model's own code computes ([estimation](../concepts/estimation.qmd)). Mount Isa has no
# survey, so the estimation examples take a sample of a run of the model as one. The coefficients that generated the
# choices are then known, and the estimates should be close to them. The module `sample_survey.py`, beside the examples,
# makes the run and the sample.

# %%
import inspect

import pandas as pd
import sample_survey
from IPython.display import Markdown

from simpletour import estimation

# %% [markdown]
# ## The run
#
# Estimation works on the skims of a run. `sample_survey.run` runs a copy of the example's project, loads the model of
# that run with the run module's `last_run`, and lets it make its choices once more on the saved skims, those that the
# estimation will use:

# %%
Markdown(f"```python\n{inspect.getsource(sample_survey.run)}```")

# %%
root, model = sample_survey.run()

# %% [markdown]
# ## The survey
#
# A [`Survey`](`~simpletour.estimation.Survey`) is three tables: households and persons in the population's layout,
# with the observed cars, and tours like those of `tours.parquet`
# ([the survey](../concepts/estimation.qmd#the-survey)). This is how `sample_survey` takes them from the run:

# %%
Markdown(f"```python\n{inspect.getsource(sample_survey.tables)}```")

# %% [markdown]
# The sample is 4,000 of the run's roughly 6,300 households, around 60%, where a household travel survey has 1 to 3%.
# The standard errors in these examples are therefore several times smaller than those of a real survey of the town.

# %%
households, persons, tours = sample_survey.tables(model)
survey = estimation.Survey(model, households, persons, tours)  # tables, or the paths of Parquet or CSV files
households.head()

# %%
persons.head()

# %%
tours.head()

# %%
departures = tours.groupby(["out_hour", "purpose"]).size().unstack(fill_value=0)
departures = departures.reindex([(model.settings.day_start + hour) % 24 for hour in range(24)], fill_value=0)
ax = departures.plot.bar(stacked=True, figsize=(8, 3.8), width=0.8, rot=0)
_ = ax.set(title="Tours of the survey by hour of departure", xlabel="hour of departure", ylabel="tours")

# %% [markdown]
# ## The likelihood is checked
#
# Each step has a data function, which returns one row per observation and the step's log-likelihood as a Biogeme
# expression. [`check_likelihood`](`~simpletour.estimation.check_likelihood`) evaluates it at the coefficients of the
# files and returns the largest difference from the engine's log-probability of the observed choices, which should be
# rounding error. [`estimate`](`~simpletour.estimation.estimate`) makes the same check and raises above 1e-4. `dropped`
# counts the observations that a data function leaves out, by reason.

# %%
steps = {
    "departure time, shopping": estimation.departure_time(survey, "shopping"),
    "mode": estimation.mode_choice(survey),
    "destination, shopping": estimation.tour_destination(survey, "shopping"),
    "usual work location": estimation.work_location(survey),
    "car ownership": estimation.car_ownership(survey),
}
pd.DataFrame(
    [
        (name, len(data.table), sum(data.dropped.values()), estimation.check_likelihood(data))
        for name, data in steps.items()
    ],
    columns=["step", "observations", "dropped", "largest difference"],
).set_index("step")

# %% [markdown]
# The usual work location leaves these out:

# %%
steps["usual work location"].dropped

# %% [markdown]
# The other estimation examples free some of the coefficients and estimate them.
