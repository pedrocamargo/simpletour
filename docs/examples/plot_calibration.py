# %% [raw]
# ---
# title: "Calibrating a base year"
# description: "Calibrate on the skims of a base run, run the calibrated model, and calibrate to the other targets."
# categories: [Calibration]
# order: 15
# ---

# %% [markdown]
# Calibration adjusts constants, distance terms and hourly terms until the model reproduces base-year targets. It runs
# the application steps as they are on fixed skims, without assignment: here the skims of a base run. The base run
# and the calibration are both functions of the project's run module ([setting up a model](../setup.qmd)).

# %%
import logging
import shutil
import sys
import tempfile
from pathlib import Path

import pandas as pd
import yaml
from aequilibrae.project.project import Project

temporary = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)  # removed when the example ends
root = Path(shutil.copytree("mount_isa", Path(temporary.name) / "mount_isa"))  # a copy of the example's project
files = root / "demand_model"  # the demand model's files
sys.path.insert(0, str(root))  # for the run module
from run.simpletour_aequilibrae import last_run  # noqa: E402  # ty: ignore

# %% [markdown]
# ## The base run
#
# A run saves its averaged skims in `matrices/`, and its shadow prices and the candidate stations of its station-access
# modes in `demand_results/`.

# %%
with Project.open(root) as project:
    project.run["demand_model"]()

# %% [markdown]
# ## Targets
#
# A YAML file of targets. Every section, purpose and entry is optional: what is not listed is not calibrated.
#
# | Measure | Meaning | Adjusts |
# | --- | --- | --- |
# | `tour_rates` | tours per person and day, overall or by person type | frequency constants or person-type terms |
# | `mode_shares` | share of a purpose's tours by mode; under `all`, of all tours | mode constants |
# | `tour_distances` | mean road km to the primary destination | destination distance terms |
# | `same_district_shares`, `district_pair_shares` | share of tours within a district, or between two | district terms |
# | `departure_hours`, `return_hours` | share of a purpose's departures and returns by clock hour | hour terms |
# | `tour_durations` | share of a purpose's tours by hours from the outbound to the return departure | duration terms |
# | `stop_rates` | share of tours with stops on the way out and back | stop frequency constants |
# | `stops_per_leg` | share of legs with 0 to 3 stops | stop number constants and, with 0, frequency constants |
# | `car_ownership` | share of households with 0, 1, 2 and 3 or more cars | car ownership constants |
# | `zone_arrivals` | trips per day arriving at a zone (special generators) | destination and stop zone constants |
# | `work_from_home` | share of workers at home, full time, by hybrid tier or on the day | work-from-home constants |
# | `trip_mode_shares`, `trip_distances`, `trip_departure_hours` | the same of trips | as those of tours |
# | `out_of_home_rates`, `_purposes` | out-of-home tours per anchor, and their purposes | number constants, weights |
# | `out_of_home_mode_shares`, `_distances`, `_hours` | of out-of-home tours | mode, distance and departure terms |
#
# Targets are positive, and shares add up to at most 1; the modes, hours or numbers of cars not listed share the rest.
# Several of them can also be by segment, column or district. The [reference](../files/calibration-targets.qmd) has
# every section.

# %% [markdown]
# The example's targets are the mode shares of the journey to work in the 2021 Census.

# %%
targets = root / "development" / "calibration_targets.yml"
print(targets.read_text(encoding="utf-8"))

# %% [markdown]
# ## Calibrate
#
# The run module's `calibrate` takes the model with the skims and shadow prices of the last run, calls
# [`DemandModel.calibrate`](`~simpletour.DemandModel.calibrate`) and writes the calibrated coefficients and the report
# to `demand_model/calibrated/`. The calibrated model makes other tours than the one the skims came from, so its
# congestion differs. With more than one round, `calibrate` runs the model with the new coefficients and calibrates
# them again on its skims:
#
# ```python
# for number in range(rounds):
#     model = last_run(folder, settings_path)
#     if number:
#         model.load_coefficients(folder / output_path)  # those of the round before
#     report = model.calibrate(folder / targets_path, max_iterations=max_iterations)
#     model.write_coefficients(folder / output_path)
#     if rounds > 1:
#         demand_model(project, settings_path, warm_start=".", coefficients=output_path)
# ```
#
# Each calibration iterates until every value is within 1% of its target, at most `max_iterations` times (30 in
# `parameters.yml`), and logs the errors of each iteration. Here with two rounds:


# %%
class Errors(logging.Handler):
    """Collects the largest and median relative error of each iteration"""

    def __init__(self):
        super().__init__()
        self.rows = []

    def emit(self, record):
        if "calibration iteration %d" in str(record.msg):
            self.rows.append(record.args)


errors = Errors()
log = logging.getLogger("simpletour")
log.setLevel(logging.INFO)
log.addHandler(errors)

with Project.open(root) as project:
    report = project.run["calibrate"](rounds=2)

# %%
trajectory = pd.DataFrame(errors.rows, columns=["iteration", "largest", "median"])
ax = trajectory[["largest", "median"]].plot(logy=True, figsize=(8, 4), marker="o")
ax.axhline(0.01, color="grey", linestyle=":")
for start in trajectory.index[trajectory.iteration.diff() < 0]:  # where the next round starts
    ax.axvline(start - 0.5, color="grey", linewidth=0.8)
_ = ax.set(title="Relative error over all targets", xlabel="iteration of both rounds", ylabel="|model / target - 1|")

# %% [markdown]
# ## The report
#
# One row per target, with the model value before the first round and after the last. `goal` is the value that a
# target was met against where that differs from the target, as where listed shares are rescaled.

# %%
report["goal"] = report.goal.fillna(report.target)
report.round(4)

# %%
# thumbnail: 2
values = report.set_index(report.purpose + ": " + report.category)[["goal", "initial", "final"]]
ax = values.plot.barh(figsize=(8, 1 + 0.5 * len(values)), width=0.8)
ax.invert_yaxis()
_ = ax.set(title="Goals, and the model before and after", ylabel="")

# %% [markdown]
# ## What changed
#
# The coefficient files of `demand_model/coefficients/` are left alone. The copy in `demand_model/calibrated/` has the
# calibrated values; the files with such values are rewritten and lose their comments.

# %%
sorted(path.name for path in (files / "calibrated").iterdir())

# %% [markdown]
# The mode constants of households with a car per adult, the third of each mode's three, for the purposes with mode
# share targets:

# %%
constants = {}
for name, folder in (("before", "coefficients"), ("after", "calibrated")):
    section = yaml.safe_load((files / folder / "departure_mode.yml").read_text(encoding="utf-8"))["constants"]
    for purpose in report.purpose[report.measure == "mode_shares"].unique():
        entry = section.get("all", {}) | section.get(purpose, {})
        constants[purpose, name] = {mode: entry.get(mode, [0.0, 0.0, 0.0])[2] for mode in entry}
pd.DataFrame(constants).T.round(3)

# %% [markdown]
# ## The calibrated run
#
# The last round ran the model with the calibrated coefficients, so the project holds its results. To run it again, as
# for a scenario, `demand_model` takes their folder:
#
# ```python
# project.run["demand_model"](coefficients="demand_model/calibrated", warm_start=".")
# ```

# %% [markdown]
# Mode shares of its tours, from the summary of its last iteration, for the purposes with targets:

# %%
goals = yaml.safe_load(targets.read_text(encoding="utf-8"))["mode_shares"]
summary = pd.read_parquet(sorted((root / "demand_results").glob("summary_iter_*.parquet"))[-1])
tours = summary.groupby(["purpose", "mode"]).tours.sum()
shares = tours / tours.groupby("purpose").transform("sum")
both = pd.DataFrame({"run": shares, "target": pd.DataFrame(goals).T.stack()}).dropna()
both.index = both.index.map(": ".join)
both.round(3)

# %%
ax = both.plot.barh(figsize=(8, 1 + 0.35 * len(both)), width=0.8)
ax.invert_yaxis()
_ = ax.set(title="Mode shares of the calibrated run", xlabel="share of the purpose's tours", ylabel="")

# %% [markdown]
# ## Other targets
#
# A second file has targets of the other kinds: by the household's car sufficiency and by person type, shares of tours
# staying in their [district](tour_destination.ipynb) and going from one to another, stops per leg, trips, with the
# trips of [out-of-home tours](out_of_home.ipynb) left out or counted, and out-of-home tours. Their values are
# assumptions, not data of Mount Isa.

# %%
more = root / "development" / "calibration_targets_features.yml"
print(more.read_text(encoding="utf-8"))

# %% [markdown]
# It goes on from the calibrated coefficients, on the skims of the calibrated run:

# %%
model = last_run(root)
model.load_coefficients(files / "calibrated")
report = model.calibrate(more, max_iterations=30)
report["goal"] = report.goal.fillna(report.target)
largest = (report.final / report.goal - 1).abs().max()
print(f"{report.attrs['history'].shape[1] - 1} iterations, largest error {largest:.2%}")
report.round(4)

# %% [markdown]
# The relative error of each target against its goal, before and after, on a log scale: all end within the tolerance of
# 1%. A target of a small group is coarse, as one tour of the households without a car is 4% of their shopping tour
# rate, so such a target may stay outside the tolerance; `calibrate` then warns.

# %%
labels = report.measure + ": " + report.purpose + " " + report.category.astype(str)
error = pd.DataFrame(
    {name: (report[column] / report.goal - 1).abs() for name, column in (("before", "initial"), ("after", "final"))}
).set_index(labels)
ax = error.plot.barh(figsize=(8, 1 + 0.3 * len(error)), width=0.8, logx=True)
ax.axvline(0.01, color="grey", linestyle=":")
ax.invert_yaxis()
_ = ax.set(title="Error of each target", xlabel="|model / goal - 1|", ylabel="")
