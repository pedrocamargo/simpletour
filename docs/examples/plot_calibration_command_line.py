# %% [raw]
# ---
# title: "Calibrating from the command line"
# description: "The base run, the calibration and the calibrated run, each as an `aeq` command."
# categories: [Calibration]
# order: 13
# ---

# %% [markdown]
# AequilibraE's `aeq` runs the functions of a project's run module ([setting up a model](../setup.qmd)) from the
# command line, with the arguments of `parameters.yml`, which the command line can replace:
#
# ```bash
# aeq -p PROJECT list
# aeq -p PROJECT run FUNCTION [ARGUMENTS]
# ```

# %%
import subprocess
import tempfile

import pandas as pd
import yaml

from simpletour import terms
from simpletour.examples import create_example

temporary = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)  # removed when the example ends
root = create_example(temporary.name)  # the example's AequilibraE project
model = root / "demand_model"  # the model's files


def aeq(*arguments):
    """Run `aeq -p <the example's project> arguments` and print what it prints"""
    command = ["aeq", "-p", str(root), *arguments]
    print(subprocess.run(command, capture_output=True, text=True, check=True).stdout)


# %% [markdown]
# ## The base run
#
# `demand_model` runs the model with feedback and writes its skims and shadow prices to the output folder of the
# settings, `demand_model/output/`.

# %%
aeq("list")
aeq("run", "demand_model")

# %%
pd.read_csv(model / "output" / "convergence.csv").set_index("iteration").round(5)

# %% [markdown]
# ## Calibrate on its skims
#
# `calibrate` calibrates on the skims of that run, and writes the calibrated coefficient files and a report to
# `demand_model/calibrated/`.

# %%
aeq("run", "calibrate")

# %%
sorted(path.name for path in (model / "calibrated").iterdir())

# %% [markdown]
# ## Run the calibrated model
#
# A copy of the settings points at the calibrated coefficients. The first argument of `demand_model` is its settings
# file, and `--warm_start` begins from the road skims and shadow prices of the base run.

# %%
config = yaml.safe_load((model / "settings.yml").read_text(encoding="utf-8"))
_ = (model / "settings_calibrated.yml").write_text(
    yaml.safe_dump(config | {"coefficients": "calibrated", "output": "output_calibrated"}, sort_keys=False),
    encoding="utf-8",
)
aeq("run", "demand_model", "demand_model/settings_calibrated.yml", "--warm_start", "demand_model/output")

# %% [markdown]
# Mode shares of the run's tours, for the purposes with targets:

# %%
tours = pd.read_parquet(model / "output_calibrated" / "tours.parquet")
goals = yaml.safe_load((model / "calibration_targets.yml").read_text(encoding="utf-8"))["mode_shares"]
purpose = pd.Series(list(config["purposes"]))[tours.purpose].to_numpy()
mode = pd.Series(terms.MODES)[tours["mode"]].to_numpy()
shares = pd.crosstab(purpose, mode, normalize="index").reindex(columns=list(terms.MODES), fill_value=0)
both = pd.DataFrame({"run": shares.stack(), "target": pd.DataFrame(goals).T.stack()}).dropna()
both.index = both.index.map(": ".join)
both.round(3)

# %%
ax = both.plot.barh(figsize=(8, 1 + 0.35 * len(both)), width=0.8)
ax.invert_yaxis()
_ = ax.set(title="Mode shares of the calibrated run", xlabel="share of the purpose's tours", ylabel="")
