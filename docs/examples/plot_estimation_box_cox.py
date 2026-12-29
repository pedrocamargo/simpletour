# %% [raw]
# ---
# title: "Estimating a Box-Cox power"
# description: "Estimate the power of a distance term with its coefficient, next to the profile over fixed powers."
# categories: [Estimation]
# order: 45
# ---

# %% [markdown]
# The power of a [`box_cox` term](../files/forms.qmd#box_cox) can be estimated with the other coefficients
# ([Box-Cox powers](../concepts/estimation.qmd#box-cox)). To know the truth, this example gives the distance of escort
# tours a Box-Cox with a power of 0.4, and draws [a survey](estimation_survey.ipynb) from a run of that model.

# %%
import matplotlib.pyplot as plt
import pandas as pd
import sample_survey
import yaml

from simpletour import estimation

root, model = sample_survey.run()


def box_cox(power, value):
    """A change of `tour_destination.yml` that gives escort tours this distance term"""

    def change(entries):
        entries["escort"]["distance"] = {"form": "box_cox", "power": power, "value": value}

    return change


sample_survey.load_changed(root, model, "tour_destination", box_cox(0.4, -1.5))  # the truth
model.run()
survey = estimation.Survey(model, *sample_survey.tables(model, len(model.households)))  # every household

# %% [markdown]
# The estimation starts elsewhere, from a linear term: a power of 1.

# %%
sample_survey.load_changed(root, model, "tour_destination", box_cox(1.0, -0.5))
data = estimation.tour_destination(survey, "escort")

# %% [markdown]
# ## A profile over fixed powers
#
# With the power set to a number, the term is linear in its coefficient. Estimate it, and the intrazonal constant, at
# each of a few powers. The term has the default shift of 1 km: a power of 0 is $\ln(d + 1)$, and 1 is linear. Only the
# log-likelihoods are needed here, so take Biogeme's quick estimate, without standard errors
# ([`to_biogeme`](`~simpletour.estimation.to_biogeme`)):


# %%
def specification():
    spec = estimation.Spec(data)
    spec.free("escort.distance.value", "escort.intrazonal")
    return spec


profile = {}
for power in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
    spec = specification()
    spec.set("escort.distance.power", power)
    profile[power] = estimation.to_biogeme(data, spec).quick_estimate().final_loglikelihood

# %% [markdown]
# ## The power as a beta
#
# Freeing `.power` estimates it in one go, with a standard error. Here it starts at 0, the log form.
# [`free`](`~simpletour.estimation.Spec.free`) takes bounds, `lower` and `upper`, for a power that runs away.

# %%
spec = specification()
spec.free("escort.distance.power", start=0.0)
result = estimation.estimate(data, spec)
truth = {"escort.distance.value": -1.5, "escort.distance.power": 0.4, "escort.intrazonal": -0.7265}
sample_survey.compare(truth, result).round(3)

# %% [markdown]
# The estimate is the top of the profile:

# %%
estimate = result.estimates.loc["escort.distance.power"]
fig, ax = plt.subplots(figsize=(8, 3.8))
ax.plot(pd.Series(profile) - result.loglike, "o-", label="fixed powers")
ax.plot(estimate.value, 0, "*", markersize=14, label="estimated, with 2 standard errors")
ax.axvspan(*(estimate.value + side * 2 * estimate.robust_std_err for side in (-1, 1)), color="grey", alpha=0.15)
ax.axvline(0.4, color="grey", linestyle=":", label="generating")
ax.set(title="Escort tours: the power of distance", xlabel="power", ylabel="log-likelihood less the highest")
_ = ax.legend()

# %% [markdown]
# [`write`](`~simpletour.estimation.Result.write`) puts the power back into the term:

# %%
estimated = root / "demand_model" / "estimated"
result.write(estimated)
written = yaml.safe_load((estimated / "tour_destination.yml").read_text(encoding="utf-8"))["escort"]
print(yaml.safe_dump(written["distance"], sort_keys=False, default_flow_style=None))

# %% [markdown]
# The power and the coefficient are correlated, and distances that vary little identify neither well: check the
# standard errors before trusting a power.
