# %% [raw]
# ---
# title: "Calibrating a base year"
# description: "Run the base year, calibrate on its skims to the example's targets and save the coefficients."
# categories: [Calibration]
# order: 12
# ---

# %% [markdown]
# Calibration adjusts constants, distance terms and hourly terms until the model reproduces base-year targets. It runs
# the application steps as they are on fixed skims, without assignment: here the skims of a base run. The base run
# and the calibration are both functions of the project's run module ([setting up a model](../setup.qmd)).

# %%
import dataclasses
import logging
import tempfile

import numpy as np
import pandas as pd
from aequilibrae.project.project import Project

from simpletour import terms
from simpletour.data.settings import load_coefficients
from simpletour.examples import create_example
from simpletour.model import entry

temporary = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)  # removed when the example ends
root = create_example(temporary.name)  # the example's AequilibraE project
model = root / "demand_model"  # the model's files

# %% [markdown]
# ## The base run
#
# A run saves its averaged skims, shadow prices and station candidates in its output folder.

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
targets = model / "calibration_targets.yml"
print(targets.read_text(encoding="utf-8"))

# %% [markdown]
# ## Calibrate
#
# The run module's `calibrate` takes the skims, shadow prices and station candidates of the last run, calls
# [](`~simpletour.calibration.calibrate`) and writes the calibrated coefficients and the report to
# `demand_model/calibrated/`. The calibration iterates until every value is within 1% of its target, at most
# `max_iterations` times (30 in `parameters.yml`), and logs the errors of each iteration.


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
log = logging.getLogger("simpletour.calibration")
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
sorted(path.name for path in (model / "calibrated").iterdir())

# %% [markdown]
# The mode constants of households with a car per adult, for the purposes with mode share targets:

# %%
ctx = entry.load(model / "settings.yml")  # with the original coefficients
calibrated = dataclasses.replace(ctx.settings, coefficients_folder=model / "calibrated")
before = ctx.coefficients.departure_mode.asc
after = load_coefficients(calibrated, ctx.landuse).departure_mode.asc
purposes = list(report.purpose[report.measure == "mode_shares"].unique())
rows = [ctx.settings.purposes.index(purpose) for purpose in purposes]
enabled = np.flatnonzero(ctx.settings.modes_enabled)
pd.concat(
    {
        name: pd.DataFrame(asc[rows, 2][:, enabled], index=purposes, columns=np.array(terms.MODES)[enabled])
        for name, asc in (("before", before), ("after", after))
    }
).round(3)

# %% [markdown]
# ## Running with them
#
# Point `coefficients` in the settings at the new folder. The calibrated model makes other tours than the one the skims
# came from, so its congestion differs. Running it with the feedback and calibrating again on the new skims closes that
# gap. The [command-line version](calibration_command_line.ipynb) calibrates and then runs the result.
