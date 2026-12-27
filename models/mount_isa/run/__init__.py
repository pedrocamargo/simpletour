"""The code of the Mount Isa model.

AequilibraE runs the functions that `parameters.yml` lists under `run`, as `project.run["demand_model"]()` or
`aeq -p PROJECT run demand_model`, and passes them the open project and the arguments listed there. Paths are relative
to the project folder. `simpletour_aequilibrae.py`, beside this file, runs the model, with the synthetic population of
`population.py`: adapt them to your own.
"""

from .population import synthesise_population  # noqa: F401, parameters.yml lists them
from .simpletour_aequilibrae import calibrate, demand_model, elasticities  # noqa: F401
