# %% [raw]
# ---
# title: "Estimating on a large survey"
# description: "Estimate a number of rows at a time with rows_at_a_time, next to Biogeme's own estimate."
# categories: [Estimation]
# order: 60
# ---

# %% [markdown]
# Biogeme evaluates the likelihood and its derivatives on all the rows at once, so its memory grows with the rows and
# the columns of the data. With `rows_at_a_time`, [`estimate`](`~simpletour.estimation.estimate`) evaluates the same
# Biogeme expression that many rows at a time, and SciPy maximises it
# ([large surveys](../concepts/estimation.qmd#large-surveys)).
#
# Mount Isa's data is small enough for Biogeme, so this example shows that the two give the same estimates and standard
# errors, and how the time varies with the rows at a time. The estimation page has the time and memory of larger
# surveys. The survey takes every household of [a run](estimation_survey.ipynb) of the model.

# %%
import time

import matplotlib.pyplot as plt
import pandas as pd
import sample_survey

from simpletour import estimation

root, model = sample_survey.run()
survey = estimation.Survey(model, *sample_survey.tables(model, len(model.households)))  # every household
data = estimation.mode_choice(survey)
print(f"{len(data.table):,} tours and {data.table.shape[1]:,} columns")

# %% [markdown]
# The specification frees the walk and bike times, shared by all purposes, and the walk and bike constants of every
# purpose for households with fewer cars than adults and with one per adult. The free values start at 0.


# %%
def specification():
    spec = estimation.Spec(data)
    for term in ("walk_time", "bike_time"):
        spec.set(f"utility.all.{term}", spec.beta(term))
    for purpose in model.settings.purposes:
        for mode in ("walk", "bike"):
            key = f"constants.{purpose}.{mode}"
            names = [f"{mode}, {purpose}, fewer cars", f"{mode}, {purpose}, car per adult"]
            spec.set(key, [spec[key][0], *(spec.beta(name) for name in names)])
    return spec


# %% [markdown]
# ## The two estimates
#
# Biogeme's estimate, then the same specification 1,000 rows at a time. They are the same, to well within a standard
# error:

# %%
seconds, results = {}, {}
for rows in (None, 1000):
    spec = specification()
    start = time.perf_counter()
    results[rows] = estimation.estimate(data, spec, rows_at_a_time=rows)
    seconds["Biogeme" if rows is None else f"{rows:,} rows"] = time.perf_counter() - start

biogeme, by_rows = results[None].estimates, results[1000].estimates
pd.DataFrame(
    {
        "Biogeme": biogeme.value,
        "1,000 rows at a time": by_rows.value,
        "difference in standard errors": (by_rows.value - biogeme.value) / biogeme.robust_std_err,
        "ratio of standard errors": by_rows.robust_std_err / biogeme.robust_std_err,
    }
).round(4)

# %% [markdown]
# And so are the log-likelihoods:

# %%
print(f"log-likelihood: Biogeme {results[None].loglike:.4f}, by rows {results[1000].loglike:.4f}")

# %% [markdown]
# With `rows_at_a_time`, `result.raw` is SciPy's `OptimizeResult`, and `converged` says that one more Newton step would
# gain less than 1e-8 in log-likelihood:

# %%
raw = results[1000].raw
print(f"converged: {results[1000].converged}, L-BFGS-B iterations: {raw.nit}, Newton steps: {raw.newton_steps}")

# %% [markdown]
# ## The rows at a time
#
# Fewer rows at a time take less memory, and here hardly change the time:

# %%
for rows in (250, 4000):
    spec = specification()
    start = time.perf_counter()
    estimation.estimate(data, spec, rows_at_a_time=rows)
    seconds[f"{rows:,} rows"] = time.perf_counter() - start

fig, ax = plt.subplots(figsize=(8, 3))
ax.barh(list(seconds), list(seconds.values()))
ax.invert_yaxis()
_ = ax.set(title=f"Estimating {len(data.table):,} tours", xlabel="seconds")
