# %% [raw]
# ---
# title: "Choice tree"
# description: "The nested logit of departure time and mode, drawn from a model's settings and coefficient files."
# categories: [Model parameters]
# order: 13
# ---

# %% [markdown]
# [](`~simpletour.choice_tree`) reads a model's settings file and its coefficient files, without the population, and
# draws the nested logit of departure time and mode of one purpose: the nests with their scales, the declared modes, and
# under each mode its period pairs and hour pairs with the time scale. A nest with scale 1 adds no correlation between
# its modes.

# %%
import copy
import tempfile

import yaml

from simpletour import choice_tree
from simpletour.examples import create_example

settings = create_example(tempfile.mkdtemp()) / "demand_model" / "settings.yml"
choice_tree(settings, "work")

# %% [markdown]
# The tree follows the files. Give work tours their own nesting, with walk and bike in a nest of scale 0.6, and the two
# substitute for each other more than for the car modes:

# %%
file = settings.parent / "coefficients" / "departure_mode.yml"
coefficients = yaml.safe_load(file.read_text(encoding="utf-8"))
work = copy.deepcopy(coefficients["nesting"]["all"])
work["nest_scale"]["active"] = 0.6
coefficients["nesting"]["work"] = work
file.write_text(yaml.safe_dump(coefficients, sort_keys=False), encoding="utf-8")
choice_tree(settings, "work")

# %% [markdown]
# The diagram is Mermaid text, which Jupyter, Quarto, GitHub and many editors draw:

# %%
print(choice_tree(settings, "shopping"))
