# %% [raw]
# ---
# title: "Estimating from a survey"
# description: "Estimate departure hours, modes, destinations with a distance spline, work locations and cars."
# categories: [Estimation]
# order: 16
# ---

# %% [markdown]
# [`simpletour.estimation`](`~simpletour.estimation.Survey`) estimates coefficients from a household travel survey with
# Biogeme, on data that the model's own code computes ([estimation](../concepts/estimation.qmd)). Mount Isa has no
# survey, so this example takes a sample of a run of the model as one. The coefficients that generated the choices are
# then known, and the estimates should be close to them. It goes through the departure hours, mode and destination of
# shopping tours, the distance spline of escort tours, the usual work location and car ownership.

# %%
import shutil
import sys
import tempfile
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from aequilibrae.project.project import Project

from simpletour import estimation

temporary = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)  # removed when the example ends
root = Path(shutil.copytree("mount_isa", Path(temporary.name) / "mount_isa"))  # a copy of the example's project
files = root / "demand_model"  # the demand model's files
sys.path.insert(0, str(root))  # for the run module
from run.simpletour_aequilibrae import last_run  # noqa: E402  # ty: ignore

warnings.filterwarnings("ignore", message="IProgress not found")  # of the progress bar that Biogeme imports

# %% [markdown]
# ## The survey
#
# Estimation works on the skims of a run. After the full run, the model makes its choices once more on the saved skims,
# those that the estimation will use.

# %%
with Project.open(root) as project:
    project.run["demand_model"]()

model = last_run(root)
model.run()

# %% [markdown]
# A [`Survey`](`~simpletour.estimation.Survey`) is three tables: households and persons in the population's layout,
# with the observed cars, and tours like those of `tours.parquet`. Here they are 4,000 households of the run, with all
# their persons and tours, and the run's choices as the observed ones.

# %%
households = pd.read_parquet(model.settings.households_path).drop(columns="cars").sample(4_000, random_state=1)
households = households.merge(model.households[["household_id", "cars"]], on="household_id")
persons = pd.read_parquet(model.settings.persons_path)
usual = model.persons[["person_id", "work_zone_id", "school_zone_id", "works_from_home"]]
persons = persons[persons.household_id.isin(households.household_id)].merge(usual, on="person_id")
columns = ["person_id", "purpose", "instance", "destination_id", "mode", "out_hour", "ret_hour"]
tours = model.tours.loc[model.tours.person_id.isin(persons.person_id), columns]

survey = estimation.Survey(model, households, persons, tours)  # tables, or the paths of Parquet or CSV files
tours.head()

# %% [markdown]
# ## Departure hours
#
# [`departure_time`](`~simpletour.estimation.departure_time`) returns one row per shopping tour, a choice among the 300
# pairs of departure and return hours. [`check_likelihood`](`~simpletour.estimation.check_likelihood`) evaluates its
# likelihood at the coefficients of the files and returns the largest difference from the engine's log-probability of
# the observed choices, which should be rounding error.

# %%
data = estimation.departure_time(survey, "shopping")
print(f"{len(data.table)} tours, largest difference {estimation.check_likelihood(data):.1e}")

# %% [markdown]
# The specification puts the 24 hourly constants of departure, of return and of duration on
# [piecewise linear](`~simpletour.estimation.piecewise_linear`) bases, with knots at a few clock hours, and the
# durations at a few hours from 0. [`estimate`](`~simpletour.estimation.estimate`) checks again, then runs Biogeme.
# [`write`](`~simpletour.estimation.Result.write`) puts the estimates in a copy of the coefficient files and gives them
# to the model, so that the next data function reads them.

# %%
spec = estimation.Spec(data)
spec.hours(
    "shopping",
    out_hour=estimation.piecewise_linear([6, 8, 12, 16, 20]),
    ret_hour=estimation.piecewise_linear([8, 12, 15, 18, 21]),
    duration=estimation.piecewise_linear([0, 1, 3, 6]),
)
departure = estimation.estimate(data, spec)

estimated = files / "estimated"
departure.write(estimated)

# %% [markdown]
# The hours don't identify each of the three curves, only their sum for a pair of departure and return, and that up to a
# constant. So compare the sum: the utility of leaving at each hour and returning an hour later, less its mean, with the
# estimated coefficients and with those that generated the survey.

# %%
generating = yaml.safe_load((files / "coefficients" / "departure_mode.yml").read_text(encoding="utf-8"))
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
#
# ## Destination
#
# [`tour_destination`](`~simpletour.estimation.tour_destination`) reads the logsums of the mode choice, now with the
# estimated coefficients. Free are the logsum, the log of the distance and the intrazonal constant.

# %%
data = estimation.tour_destination(survey, "shopping")
spec = estimation.Spec(data)
spec.set("shopping.logsum", spec.beta("logsum", 1.0))
spec.set("shopping.distance.log", spec.beta("log of distance"))
spec.set("shopping.intrazonal", spec.beta("intrazonal"))
destination = estimation.estimate(data, spec)
destination.write(estimated)

shopping = yaml.safe_load((files / "coefficients" / "tour_destination.yml").read_text(encoding="utf-8"))["shopping"]
truth |= {
    "logsum": shopping["logsum"],
    "log of distance": shopping["distance"]["log"],
    "intrazonal": shopping["intrazonal"],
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

escort = yaml.safe_load((files / "coefficients" / "tour_destination.yml").read_text(encoding="utf-8"))["escort"]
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
# ## Usual work location
#
# The shadow prices of the usual locations depend on the coefficients being estimated, so
# [`estimate_usual_location`](`~simpletour.estimation.estimate_usual_location`) prices the zones again at every trial
# value and takes the likelihood at those prices. It needs the prices of the current coefficients to start from, which
# `run_long_term` gives. Free are the log of the distance and the intrazonal constant.

# %%
model.run_long_term()
data = estimation.work_location(survey)
spec = estimation.Spec(data)
spec.free("commute.distance.log", "commute.intrazonal")
work = estimation.estimate_usual_location(data, spec)
work.write(estimated)

commute = yaml.safe_load((files / "coefficients" / "work_location.yml").read_text(encoding="utf-8"))["commute"]
truth |= {"commute.distance.log": commute["distance"]["log"], "commute.intrazonal": commute["intrazonal"]}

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

workers = yaml.safe_load((files / "coefficients" / "car_ownership.yml").read_text(encoding="utf-8"))["terms"]["workers"]
truth |= {f"terms.workers[{i}]": workers[i] for i in (1, 2, 3)}

# %% [markdown]
# ## Estimates against the generating values
#
# An estimate from a sample is not the generating value: it should be within about two robust standard errors of it.
# The wider the standard error, the less this survey says about the coefficient. The logsum is the least known of the
# destination's, as it and the log of the distance both tell near zones from far ones.

# %%
results = pd.concat([mode_result.estimates, destination.estimates, spline.estimates, work.estimates, cars.estimates])
comparison = results[["value", "robust_std_err"]].assign(generating=pd.Series(truth))
comparison["errors_away"] = (comparison.value - comparison.generating) / comparison.robust_std_err
comparison.round(3)

# %%
fig, ax = plt.subplots(figsize=(8, 6))
ax.axvspan(-2, 2, color="grey", alpha=0.15, label="within 2 standard errors")
ax.axvline(0, color="grey", linewidth=0.8)
ax.plot(comparison.errors_away, comparison.index, "o")
ax.invert_yaxis()
ax.set(title="Estimate less generating value", xlabel="robust standard errors", xlim=(-4, 4))
_ = ax.legend(loc="lower right", fontsize=8)

# %% [markdown]
# ## The estimated model
#
# The folder holds the model's coefficient files with the estimates in them:

# %%
written = yaml.safe_load((estimated / "tour_destination.yml").read_text(encoding="utf-8"))
print(yaml.safe_dump({p: written[p] for p in ("shopping", "escort")}, sort_keys=False, default_flow_style=None))

# %% [markdown]
# The model already holds them, so it runs with them. Shares of the modes of the shopping tours, next to the survey's:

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
