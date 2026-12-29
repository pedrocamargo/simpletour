# %% [raw]
# ---
# title: "Estimating usual locations and car ownership"
# description: "Estimate the usual work location with its shadow prices, and car ownership."
# categories: [Estimation]
# order: 38
# ---

# %% [markdown]
# This example estimates the usual work location and car ownership on [a survey made from a
# run](estimation_survey.ipynb) of the model, so that the coefficients that generated the choices are known.

# %%
import sample_survey

from simpletour import estimation

root, model = sample_survey.run()
survey = estimation.Survey(model, *sample_survey.tables(model))
estimated = root / "demand_model" / "estimated"

# %% [markdown]
# ## Usual work location
#
# The shadow prices of the usual locations depend on the coefficients being estimated, so
# [`estimate_usual_location`](`~simpletour.estimation.estimate_usual_location`) prices the zones again at every trial
# value and takes the likelihood at those prices. It needs the prices of the current coefficients to start from, which
# `run_long_term` gives. Free are the log of the distance and the intrazonal constant, from 0.

# %%
model.run_long_term()
data = estimation.work_location(survey)
spec = estimation.Spec(data)
spec.free("commute.distance.log", "commute.intrazonal", start=0.0)
work = estimation.estimate_usual_location(data, spec)
work.write(estimated)

commute = sample_survey.coefficients(root, "work_location")["commute"]
truth = {"commute.distance.log": commute["distance"]["log"], "commute.intrazonal": commute["intrazonal"]}

# %% [markdown]
# ## Car ownership
#
# [`car_ownership`](`~simpletour.estimation.car_ownership`) has a value of each term for 0, 1, 2 and 3 or more cars,
# the first of which stays at 0. Free are the workers' values, starting at 0.

# %%
model.run_long_term()  # the prices of the estimated work location, which the accessibilities read
data = estimation.car_ownership(survey)
spec = estimation.Spec(data)
spec.free("terms.workers[1]", "terms.workers[2]", "terms.workers[3]", start=0.0)
cars = estimation.estimate(data, spec)
cars.write(estimated)

workers = sample_survey.coefficients(root, "car_ownership")["terms"]["workers"]
truth |= {f"terms.workers[{i}]": workers[i] for i in (1, 2, 3)}

# %% [markdown]
# ## Estimates against the generating values
#
# The estimates should be within about two robust standard errors of the generating values, errors far smaller here
# than [a real survey's](estimation_survey.ipynb#the-survey).

# %%
comparison = sample_survey.compare(truth, work, cars)
comparison.round(3)

# %%
sample_survey.plot_errors(comparison)
