"""The code of the Toowoomba model.

AequilibraE runs the functions that `parameters.yml` lists under `run`, as `project.run["demand_model"]()` or
`aeq -p PROJECT run demand_model`, and passes them the open project and the arguments listed there. Paths are relative
to the project folder, or to that of the scenario in use. `simpletour_aequilibrae.py` runs the model, with the synthetic
population of `population.py`, the vehicles of `vehicles.py`, the public transport of `transit.py` and the cyclists of
`cycling.py`. Only `simpletour_api.py` imports SimpleTour.
"""

from .population import synthesise_population  # noqa: F401, parameters.yml lists them
from .simpletour_aequilibrae import calibrate, demand_model, elasticities  # noqa: F401
