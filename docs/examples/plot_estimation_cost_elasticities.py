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
# this example gives it a much stronger cost coefficient, with both elasticities, and draws
# [a survey](estimation_survey.ipynb) from a run of that model: the values to recover.

# %%
import matplotlib.pyplot as plt
import numpy as np
import sample_survey

from simpletour import estimation

root, model = sample_survey.run()
truth = {
    "utility.all.cost": -0.8,
    "utility.all.cost_distance_elasticity": 0.5,
    "utility.all.cost_income_elasticity": 0.6,
}


def cost_forms(cost, distance_elasticity, income_elasticity):
    """A change of `departure_mode.yml` to these values; the references are fixed"""

    def change(entries):
        entries["utility"]["all"] |= {
            "cost": cost,
            "cost_distance_elasticity": distance_elasticity,
            "cost_distance_reference": 3.0,  # km
            "cost_distance_minimum": 0.5,  # km
            "cost_income_elasticity": income_elasticity,
            "income_reference": 150_000,  # in the households' income unit
        }

    return change


sample_survey.load_changed(root, model, "departure_mode", cost_forms(*truth.values()))
model.run()
survey = estimation.Survey(model, *sample_survey.tables(model, 2_000))  # households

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
# Mount Isa has no station-access modes, so the likelihood is exact at any value. Where those modes carry many tours,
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
    return cost * (np.maximum(km, 0.5) / 3.0) ** -elasticity


fig, ax = plt.subplots(figsize=(8, 3.8))
ax.plot(km, by_distance(truth), label="generating")
ax.plot(km, by_distance(comparison.value), "--", label="estimated")
ax.set(title="Cost coefficient by the length of the leg", xlabel="road km", ylabel="utility per AUD")
_ = ax.legend()

# %% [markdown]
# A survey tells the elasticities from the coefficient only where cost matters to the choice and distances and incomes
# vary: check the standard errors.
