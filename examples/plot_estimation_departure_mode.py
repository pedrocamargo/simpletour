# %% [raw]
# ---
# title: "Estimating departure hours and modes"
# description: "Estimate departure hours, mode constants and walk and bike times, and run the model with them."
# categories: [Estimation]
# order: 30
# ---

# %% [markdown]
# This example estimates the departure hours and the modes of shopping tours on [a survey made from a
# run](estimation_survey.ipynb) of the model, so that the coefficients that generated the choices are known.

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sample_survey

from simpletour import estimation

root, model = sample_survey.run()
households, persons, tours = sample_survey.tables(model)
survey = estimation.Survey(model, households, persons, tours)

# %% [markdown]
# ## Departure hours
#
# [`departure_time`](`~simpletour.estimation.departure_time`) returns one row per shopping tour, a choice among the 300
# pairs of departure and return hours. The specification puts the 24 hourly constants of departure, of return and of
# duration on [piecewise linear](`~simpletour.estimation.piecewise_linear`) bases, with knots at a few clock hours, and
# the durations at a few hours from 0. [`estimate`](`~simpletour.estimation.estimate`) checks the likelihood, then runs
# Biogeme. [`write`](`~simpletour.estimation.Result.write`) puts the estimates in a copy of the coefficient files and
# gives them to the model, so that the next data function reads them.

# %%
data = estimation.departure_time(survey, "shopping")
spec = estimation.Spec(data)
spec.hours(
    "shopping",
    out_hour=estimation.piecewise_linear([6, 8, 12, 16, 20]),
    ret_hour=estimation.piecewise_linear([8, 12, 15, 18, 21]),
    duration=estimation.piecewise_linear([0, 1, 3, 6]),
)
departure = estimation.estimate(data, spec)

estimated = root / "demand_model" / "estimated"
departure.write(estimated)

# %% [markdown]
# The hours don't identify each of the three curves, only their sum for a pair of departure and return, and that up to a
# constant. So compare the sum: the utility of leaving at each hour and returning an hour later, less its mean, with the
# estimated coefficients and with those that generated the survey. The two curves differ: the bases can't follow the
# generating one exactly, and the standard errors of the hour terms are about 0.5 to 1.5.

# %%
generating = sample_survey.coefficients(root, "departure_mode")
clock = np.arange(7, 20)
leave = clock - model.settings.day_start


def pair_utility(value):
    """The utility of leaving at each hour of `clock` and returning an hour later, less its mean"""
    out_hour, ret_hour, duration = (np.array(value(term)) for term in ("out_hour", "ret_hour", "duration"))
    utility = out_hour[leave] + ret_hour[leave + 1] + duration[1]
    return utility - utility.mean()


fig, ax = plt.subplots(figsize=(8, 3.8))
ax.plot(clock, pair_utility(lambda term: generating["departure"]["shopping"][term]), label="generating")
ax.plot(clock, pair_utility(lambda term: departure.values[f"departure.shopping.{term}"]), "o--", label="estimated")
ax.set(title="Shopping tours that last an hour", xlabel="hour of departure", ylabel="utility less its mean")
_ = ax.legend()

# %% [markdown]
# ## Mode
#
# [`mode_choice`](`~simpletour.estimation.mode_choice`) holds the tours of all purposes. The walk and bike times are
# shared by all of them; the constants freed are those of shopping. Each constant has a value by car sufficiency: no
# car, fewer cars than adults, one per adult. The first stays as it is: without a car there is no car driver to
# compare the other modes with. The free values start at 0, not at the values to recover.

# %%
data = estimation.mode_choice(survey)
spec = estimation.Spec(data)
truth = {}  # the generating value of each beta
for term in ("walk_time", "bike_time"):
    spec.set(f"utility.all.{term}", spec.beta(term))
    truth[term] = generating["utility"]["all"][term]
for mode in ("car_passenger", "walk", "bike"):
    key = f"constants.shopping.{mode}"
    names = [f"{mode}, fewer cars", f"{mode}, car per adult"]
    spec.set(key, [spec[key][0], *(spec.beta(name) for name in names)])
    truth.update(zip(names, generating["constants"]["shopping"][mode][1:], strict=True))
mode_result = estimation.estimate(data, spec)
mode_result.write(estimated)

# %% [markdown]
# With real data, estimate the departure hours and the modes once more, as each reads the other's coefficients. Here the
# freed mode terms don't change with the time of day, so a second pass would give the same estimates.

# %% [markdown]
# ## Estimates against the generating values
#
# An estimate from a sample is not the generating value: it should be within about two robust standard errors of it.
# The wider the standard error, the less this survey says about the coefficient. With
# [most of the population surveyed](estimation_survey.ipynb#the-survey), they are far smaller than a real survey's.

# %%
comparison = sample_survey.compare(truth, mode_result)
comparison.round(3)

# %%
sample_survey.plot_errors(comparison)

# %% [markdown]
# ## The estimated model
#
# The model already holds the estimates, so it runs with them. Shares of the modes of the shopping tours, next to the
# survey's, which are close by construction, as the persons and their draws are the same:

# %%
model.run()
shares = {
    name: table["mode"][table.purpose == "shopping"].value_counts(normalize=True)
    for name, table in (("survey", tours), ("estimated model", model.tours))
}
pd.DataFrame(shares).round(3)

# %% [markdown]
# With a real survey, [calibration](calibration.ipynb) on the skims of a run of the estimated model comes next. Where
# those skims differ much from the ones used here, estimate again on them.
