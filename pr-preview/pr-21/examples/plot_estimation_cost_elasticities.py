# %% [raw]
# ---
# title: "Estimating the elasticities of cost"
# description: "Estimate how the sensitivity to cost falls with the length of a trip and with household income."
# categories: [Estimation]
# order: 35
# ---

# %% [markdown]
# The [forms of cost](../files/departure-mode.qmd#cost-forms) make the sensitivity to cost fall with road distance and
# with household income, and mode choice estimates
# [both elasticities](../concepts/estimation.qmd#cost-elasticities). Mount Isa's trips are short and cost little, so
# this example gives it a cost coefficient of -0.8 per AUD, ten times its own (about -0.085), with both elasticities,
# and draws [a survey](estimation_survey.ipynb) from a run of that model: the values to recover.
# `sample_survey.load_changed` writes a changed copy of the coefficient files and loads it into the model with
# [`load_coefficients`](`~simpletour.DemandModel.load_coefficients`).

# %%
import matplotlib.pyplot as plt
import numpy as np
import sample_survey

from simpletour import estimation

root, model = sample_survey.run()
REFERENCE_KM, MINIMUM_KM = 3.0, 0.5  # of the distance elasticity, fixed
truth = {
    "utility.all.cost": -0.8,
    "utility.all.cost_distance_elasticity": 0.5,
    "utility.all.cost_income_elasticity": 0.6,
}


def cost_forms(cost, distance_elasticity, income_elasticity):
    """A change of `departure_mode.yml` to these values, with fixed references"""

    def change(entries):
        entries["utility"]["all"] |= {
            "cost": cost,
            "cost_distance_elasticity": distance_elasticity,
            "cost_distance_reference": REFERENCE_KM,
            "cost_distance_minimum": MINIMUM_KM,
            "cost_income_elasticity": income_elasticity,
            "income_reference": 150_000,  # in the households' income unit
        }

    return change


sample_survey.load_changed(root, model, "departure_mode", cost_forms(*truth.values()))
model.run()
survey = estimation.Survey(model, *sample_survey.tables(model, 2_000))  # households, for time

# %% [markdown]
# ## The estimation
#
# The estimation starts with a weaker cost and both elasticities at 0. The file must give the two references even so.

# %%
sample_survey.load_changed(root, model, "departure_mode", cost_forms(-0.3, 0.0, 0.0))
data = estimation.mode_choice(survey)
spec = estimation.Spec(data)
spec.free(*truth)
result = estimation.estimate(data, spec)
comparison = sample_survey.compare(truth, result)
comparison.round(3)

# %% [markdown]
# Mount Isa has no station-access modes and no parking charges, so the likelihood is exact at any value. Where station
# access or hourly parking carries many tours,
# [`write`](`~simpletour.estimation.Result.write`) the estimates, build the data again and estimate again until the
# elasticities stop moving, above all after starting at 0.

# %% [markdown]
# ## The cost coefficient by distance
#
# The coefficient of a household at the reference income, $\beta (\max(d, d_{min}) / d_0)^{-\alpha}$:

# %%
km = np.linspace(0.1, 10, 200)


def by_distance(values):
    cost, elasticity = values["utility.all.cost"], values["utility.all.cost_distance_elasticity"]
    return cost * (np.maximum(km, MINIMUM_KM) / REFERENCE_KM) ** -elasticity


fig, ax = plt.subplots(figsize=(8, 3.8))
ax.plot(km, by_distance(truth), label="generating")
ax.plot(km, by_distance(comparison.value), "--", label="estimated")
ax.set(title="Cost coefficient by the length of the leg", xlabel="road km", ylabel="utility per AUD")
_ = ax.legend()

# %% [markdown]
# The strong cost is what makes this work. At Mount Isa's own cost the same survey gives standard errors of about 0.5
# for the distance elasticity and 0.2 for the income elasticity: neither is identified. An elasticity needs strong,
# varied prices. And this survey, though smaller than the other examples', is still far more of the population than
# [a real one](estimation_survey.ipynb#the-survey).
