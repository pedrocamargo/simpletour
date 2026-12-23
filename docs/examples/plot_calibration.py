# %% [raw]
# ---
# title: "Calibrating a base year"
# description: "Calibrate on the skims of a base run, save the coefficients and run the calibrated model."
# categories: [Calibration]
# order: 14
# ---

# %% [markdown]
# Calibration adjusts constants, distance terms and hourly terms until the model reproduces base-year targets. It runs
# the application steps as they are on fixed skims, without assignment: here the skims of a base run. The base run
# and the calibration are both functions of the project's run module ([setting up a model](../setup.qmd)).

# %%
import logging
import tempfile

import pandas as pd
import yaml
from aequilibrae.project.project import Project

from simpletour import MODES
from simpletour.examples import create_example

temporary = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)  # removed when the example ends
root = create_example(temporary.name)  # the example's AequilibraE project
files = root / "demand_model"  # the demand model's files

# %% [markdown]
# ## The base run
#
# A run saves its averaged skims, shadow prices and park-and-ride and kiss-and-ride candidates in its output folder.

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
# | `mode_shares` | share of a purpose's tours by mode | mode constants |
# | `tour_distances` | mean road km to the primary destination | destination distance terms |
# | `departure_hours`, `return_hours` | share of a purpose's departures and returns by clock hour | hour terms |
# | `stop_rates` | stops per tour on the way out and back | stop frequency constants |
# | `car_ownership` | share of households with 0, 1, 2 and 3 or more cars | car ownership constants |
# | `zone_arrivals` | trips per day arriving at a zone (special generators) | destination and stop zone constants |
#
# Targets are positive, and shares add up to at most 1; the modes, hours or numbers of cars not listed share the rest.

# %% [markdown]
# The example's targets are the mode shares of the journey to work in the 2021 Census.

# %%
targets = files / "calibration_targets.yml"
print(targets.read_text(encoding="utf-8"))

# %% [markdown]
# ## Calibrate
#
# The run module's `calibrate` loads the state of the last run, calls
# [`DemandModel.calibrate`](`~simpletour.DemandModel.calibrate`) and writes the calibrated coefficients and the report
# to `demand_model/calibrated/`:
#
# ```python
# model = DemandModel(folder / settings_path)
# model.load_state(model.settings.output_folder)
# report = model.calibrate(folder / targets_path, max_iterations=max_iterations)
# model.write_coefficients(folder / output_path)
# report.to_csv(folder / output_path / "calibration_report.csv", index=False)
# ```
#
# Calibration iterates until every value is within 1% of its target, at most `max_iterations` times (30 in
# `parameters.yml`), and logs the errors of each iteration.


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
    report = project.run["calibrate"]()

# %%
trajectory = pd.DataFrame(errors.rows, columns=["iteration", "largest", "median"]).set_index("iteration")
ax = trajectory.plot(logy=True, figsize=(8, 4), marker="o")
ax.axhline(0.01, color="grey", linestyle=":")
_ = ax.set(title="Relative error over all targets", xlabel="iteration", ylabel="|model / target - 1|")

# %% [markdown]
# ## The report
#
# One row per target, with the model value before and after.

# %%
report.round(4)

# %%
# thumbnail: 2
values = report.set_index(report.purpose + ": " + report.category)[["target", "initial", "final"]]
ax = values.plot.barh(figsize=(8, 1 + 0.5 * len(values)), width=0.8)
ax.invert_yaxis()
_ = ax.set(title="Targets, and the model before and after", ylabel="")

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
# ## Running with them
#
# A copy of the settings points at the calibrated coefficients, and the run starts from the road skims and shadow prices
# of the base run. The calibrated model makes other tours than the one the skims came from, so its congestion differs.
# Running it with the feedback, and calibrating again on the new skims, closes that gap.

# %%
settings = yaml.safe_load((files / "settings.yml").read_text(encoding="utf-8"))
_ = (files / "settings_calibrated.yml").write_text(
    yaml.safe_dump(settings | {"coefficients": "calibrated", "output": "output_calibrated"}, sort_keys=False),
    encoding="utf-8",
)
with Project.open(root) as project:
    model = project.run["demand_model"](
        settings_path="demand_model/settings_calibrated.yml", warm_start="demand_model/output"
    )

# %% [markdown]
# Mode shares of the run's tours, for the purposes with targets:

# %%
goals = yaml.safe_load(targets.read_text(encoding="utf-8"))["mode_shares"]
tours = model.tours
purpose = pd.Series(model.settings.purposes).to_numpy()[tours.purpose]
shares = pd.crosstab(purpose, pd.Series(MODES).to_numpy()[tours["mode"]], normalize="index")
shares = shares.reindex(columns=list(MODES), fill_value=0)
both = pd.DataFrame({"run": shares.stack(), "target": pd.DataFrame(goals).T.stack()}).dropna()
both.index = both.index.map(": ".join)
both.round(3)

# %%
ax = both.plot.barh(figsize=(8, 1 + 0.35 * len(both)), width=0.8)
ax.invert_yaxis()
_ = ax.set(title="Mode shares of the calibrated run", xlabel="share of the purpose's tours", ylabel="")
