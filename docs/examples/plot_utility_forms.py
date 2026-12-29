# %% [raw]
# ---
# title: "Utility forms"
# description: "What a log, a spline and bands do to utility, drawn from the terms of the example's coefficient files."
# categories: [Model parameters]
# order: 14
# ---

# %% [markdown]
# A term of a coefficient file is a number, its coefficient times the variable, or a mapping with a `form`: a log, a
# spline, bands and others ([functional forms](../files/forms.qmd)). Each is linear in its coefficients, so it can be
# estimated and calibrated like a number. Here are five terms of the Mount Isa example, read from its files and drawn
# without running the model.

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

files = Path("mount_isa") / "demand_model"


def read(file):
    return yaml.safe_load((files / file).read_text(encoding="utf-8"))


out_of_home = read("coefficients/out_of_home.yml")["destination"]["all"]["distance"]
escort = read("coefficients/tour_destination.yml")["escort"]["distance"]
departure_mode = read("coefficients/departure_mode.yml")
walk = departure_mode["distance"]["walk"]
log_income = read("coefficients/car_ownership.yml")["terms"]["log_income"]
social_income = read("coefficients/tour_frequency.yml")["social"]["income"]
for term in (out_of_home, escort, walk, log_income, social_income):
    print(term)

# %% [markdown]
# A spline has a slope between each two knots, and bands have a constant between each two edges. These functions give
# their utility, as the model computes it:


# %%
def linear_log(term, x):
    return term["linear"] * x + term["log"] * np.log1p(x)


def spline(term, x):
    """With slopes that are lists, one per alternative, the result has a column for each"""
    knots = [*term["knots"], np.inf]
    first = np.multiply.outer(np.minimum(x, knots[0]), term["values"][0])  # the first slope holds below 0 too
    pieces = zip(knots[:-1], knots[1:], term["values"][1:], strict=True)
    return first + sum(np.multiply.outer(np.clip(x - low, 0, high - low), slope) for low, high, slope in pieces)


def bands(term, x):
    return np.asarray(term["values"])[np.searchsorted(term["edges"], x, side="right")]


# %% [markdown]
# ## Destination distance: a log and a spline
#
# The destinations of out-of-home tours have a linear plus a log term, `{linear, log}`: the first kilometres deter much
# more than later ones. Escort tours have a spline, whose slope changes at its knots (dotted lines).

# %%
# thumbnail: 1
km = np.linspace(0, 10, 201)
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(km, linear_log(out_of_home, km), label="out-of-home: linear plus log")
ax.plot(km, spline(escort, km), label="escort: spline")
for knot in escort["knots"]:
    ax.axvline(knot, color="grey", linestyle=":", linewidth=0.8)
ax.set(title="Utility of a destination's distance", xlabel="road km", ylabel="utility")
_ = ax.legend()

# %% [markdown]
# ## A distance term of a mode
#
# The utility of walking a leg is that of its minutes, linear in distance, plus the walk
# [distance term](../files/departure-mode.qmd#distance), a spline that is flat up to its knot: walks of more than 1 km
# are less attractive than their minutes say. The knot, at 1 km, is assumed.

# %%
km = np.linspace(0, 5, 101)
speed = read("settings.yml")["skims"]["walk_speed_kmh"]
minutes = departure_mode["utility"]["all"]["walk_time"] * 60 * km / speed

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(km, minutes, label="walk_time × minutes")
ax.plot(km, spline(walk, km), label="distance term")
ax.plot(km, minutes + spline(walk, km), label="both", color="black")
ax.set(title="Utility of walking one leg", xlabel="km", ylabel="utility")
_ = ax.legend()

# %% [markdown]
# ## Income: a capped spline and bands
#
# Car ownership takes the log of income, and the spline's last slope of 0 stops it at $150,000 a year. Its coefficients
# are one per number of cars, against no car. Social tours take bands of household income: a constant for each band.

# %%
income = np.linspace(10_000, 250_000, 481)
x = np.log(income / 10_000)
capped = spline(log_income, x)
uncapped = np.multiply.outer(x, log_income["values"][0])

fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
for cars, label in ((1, "1 car"), (2, "2 cars"), (3, "3 or more cars")):
    (line,) = axes[0].plot(income / 1000, capped[:, cars], label=label)
    axes[0].plot(income / 1000, uncapped[:, cars], "--", color=line.get_color(), linewidth=0.8)
axes[0].set(title="Car ownership (dashed: without the cap)", ylabel="utility against no car")
axes[0].legend()
axes[1].step(income / 1000, bands(social_income, income), where="post")
axes[1].set(title="A social tour: bands", ylabel="utility")
for ax in axes:
    ax.set_xlabel("household income ($ thousand a year)")

# %% [markdown]
# ## The coefficients
#
# [Estimation](estimation_destinations.ipynb) and [calibration](calibration.ipynb) move the coefficients, not the
# knots or edges. Each has its own estimation key, numbered from 0:

# %%
pd.DataFrame(
    [
        ("out_of_home.yml", "destination.all.distance.linear, destination.all.distance.log"),
        ("tour_destination.yml", f"escort.distance.values.0 to .{len(escort['values']) - 1}"),
        ("departure_mode.yml", "distance.walk.values.0, distance.walk.values.1"),
        ("car_ownership.yml", "terms.log_income.values.0[c], terms.log_income.values.1[c]"),
        ("tour_frequency.yml", f"social.income.values.0 to .{len(social_income['values']) - 1}"),
    ],
    columns=["file", "keys"],
)
