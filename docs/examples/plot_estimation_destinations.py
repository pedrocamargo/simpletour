# %% [raw]
# ---
# title: "Estimating destinations and distance forms"
# description: "Estimate where shopping tours go, and the distance spline of escort tours."
# categories: [Estimation]
# order: 40
# ---

# %% [markdown]
# This example estimates the destinations of shopping and escort tours on [a survey made from a
# run](estimation_survey.ipynb) of the model, so that the coefficients that generated the choices are known.

# %%
import matplotlib.pyplot as plt
import numpy as np
import sample_survey
import yaml

from simpletour import estimation

root, model = sample_survey.run()
survey = estimation.Survey(model, *sample_survey.tables(model))
generating = sample_survey.coefficients(root, "tour_destination")
estimated = root / "demand_model" / "estimated"

# %% [markdown]
# ## Destination
#
# [`tour_destination`](`~simpletour.estimation.tour_destination`) reads the logsums of the mode choice, here with the
# coefficients that generated the survey. With a real survey,
# [estimate the departure hours and modes](estimation_departure_mode.ipynb) first. Free are the logsum, the log of the
# distance and the intrazonal constant.

# %%
data = estimation.tour_destination(survey, "shopping")
spec = estimation.Spec(data)
spec.set("shopping.logsum", spec.beta("shopping logsum", 1.0))
spec.set("shopping.distance.log", spec.beta("shopping log of distance"))
spec.set("shopping.intrazonal", spec.beta("shopping intrazonal"))
destination = estimation.estimate(data, spec)
destination.write(estimated)

shopping = generating["shopping"]
truth = {
    "shopping logsum": shopping["logsum"],
    "shopping log of distance": shopping["distance"]["log"],
    "shopping intrazonal": shopping["intrazonal"],
}

# %% [markdown]
# ## A distance spline
#
# A term with a [form](../files/forms.qmd) has a key for each coefficient
# ([distance and time terms](../concepts/estimation.qmd#distance-time)). Escort tours have a spline of distance with
# knots at 1, 2.5 and 5 km, so four slopes, `escort.distance.values.0` to `.3`. Free them and the intrazonal constant,
# from 0.
# The knots are fixed: to choose them, estimate with each candidate and compare the log-likelihoods.

# %%
data = estimation.tour_destination(survey, "escort")
spec = estimation.Spec(data)
keys = [f"escort.distance.values.{i}" for i in range(4)]
spec.free(*keys, "escort.intrazonal", start=0.0)
spline = estimation.estimate(data, spec)
spline.write(estimated)

escort = generating["escort"]
truth |= dict(zip(keys, escort["distance"]["values"], strict=True)) | {"escort.intrazonal": escort["intrazonal"]}

# %% [markdown]
# The utility of distance that the estimates give, next to the generating one:

# %%
knots = escort["distance"]["knots"]
km = np.linspace(0, 10, 201)
limits = [0, *knots, np.inf]


def distance_utility(slopes):
    """The spline with these slopes, at `km`"""
    return sum(
        slope * np.clip(km - low, 0, high - low)
        for low, high, slope in zip(limits[:-1], limits[1:], slopes, strict=True)
    )


fig, ax = plt.subplots(figsize=(8, 3.8))
ax.plot(km, distance_utility(escort["distance"]["values"]), label="generating")
ax.plot(km, distance_utility([spline.values[key] for key in keys]), "--", label="estimated")
for knot in knots:
    ax.axvline(knot, color="grey", linestyle=":", linewidth=0.8)
ax.set(title="Escort tours: utility of distance", xlabel="road km from home", ylabel="utility")
_ = ax.legend()

# %% [markdown]
# ## Estimates against the generating values
#
# The estimates should be within about two robust standard errors of the generating values, errors far smaller here
# than [a real survey's](estimation_survey.ipynb#the-survey). The logsum is the least known of the destination's, here
# not distinguishable from 0, as it and the log of the distance both tell near zones from far ones.

# %%
comparison = sample_survey.compare(truth, destination, spline)
comparison.round(3)

# %%
sample_survey.plot_errors(comparison)

# %% [markdown]
# ## The written files
#
# The folder holds the model's coefficient files with the estimates in them:

# %%
written = yaml.safe_load((estimated / "tour_destination.yml").read_text(encoding="utf-8"))
print(yaml.safe_dump({p: written[p] for p in ("shopping", "escort")}, sort_keys=False, default_flow_style=None))
