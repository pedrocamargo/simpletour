# simpletour

A simple tour-based travel demand model, designed to be highly performant, easy to estimate and calibrate, and to serve
the planning needs of most small-to-medium cities. Every person of a synthetic population makes discrete choices with
explicit error terms. simpletour is the demand model, its estimation and its calibration: it takes skims and gives
trips. The preferred tool around it is [AequilibraE](https://www.aequilibrae.com) 2.0, for skims, assignment and the
demand and supply loop.

- Coefficients [estimated](https://pedrocamargo.github.io/simpletour/concepts/estimation.html) from a household travel
  survey with [Biogeme](https://biogeme.epfl.ch), on data that the model's own code computes.
- [Calibration](https://pedrocamargo.github.io/simpletour/files/calibration-targets.html) to the base
  year.
- [Parking priced by the hour](https://pedrocamargo.github.io/simpletour/concepts/departure-time.html#parking), with a
  daily cap and free parking at work, which the long-term choices respond to too.
- [Scenarios and elasticities](https://pedrocamargo.github.io/simpletour/concepts/scenarios.html): the differences
  from a base and the response to costs and times, with the [consumer
  surplus](https://pedrocamargo.github.io/simpletour/concepts/welfare.html).

The [documentation](https://pedrocamargo.github.io/simpletour/) covers the concepts, every model file, a gallery of
examples on a small model of Mount Isa (Queensland), and the API reference. The example models, of Mount Isa and
Toowoomba, have their own licences, stated in their `README.md`: ODbL 1.0 for the road networks, from OpenStreetMap
through Overture Maps, and CC BY 4.0 for the rest.

## Install

```
pip install simpletour
```

Python 3.11 to 3.14. There are wheels for Windows (x86_64) and Linux (x86_64 and aarch64, glibc 2.28 or newer).
Elsewhere, and from a checkout with `pip install .`, the kernels are compiled, which needs a C++17 compiler with OpenMP.

simpletour depends on AequilibraE, whose matrices carry the skims and the demand.

On macOS, pip compiles simpletour and AequilibraE, which has no macOS wheels either, with Apple's Clang and Homebrew's
OpenMP runtime, which the two must share. If you point `CC` and `CXX` at another compiler, install both with it.

```
xcode-select --install
brew install libomp
pip install simpletour
```

## Quick start

Download the [Mount Isa example](https://pedrocamargo.github.io/simpletour/downloads/mount_isa.7z), an AequilibraE
project, unpack it and install PopulationSim, which makes its synthetic population, from GitHub, as its release on PyPI
needs NumPy 1:

```
pip install "populationsim @ git+https://github.com/ActivitySim/populationsim@64449c8a0c34"
```

```python
from aequilibrae.project.project import Project

with Project.open("mount_isa") as project:
    project.run["demand_model"]()
```

The example's run module is the loop between the model and AequilibraE's assignment. The model itself needs no
AequilibraE project: give it skims as AequilibraE matrices whose index holds the centroid ids, the zones, then the other
centroids (stations, traffic generators, etc.), and run it.

```python
from aequilibrae.matrix import AequilibraeMatrix
from simpletour import DemandModel

model = DemandModel("demand_model/settings.yml")
for period in model.settings.periods:
    road = AequilibraeMatrix(index=centroid_ids)  # matched to model.centroid_ids by id
    road.update({"time": car_minutes[period.name], "distance": car_km[period.name]})
    model.skims.set_road(period.name, road)
active = AequilibraeMatrix(index=centroid_ids)
active.update({"walk_distance": walk_km, "bike_distance": bike_km})
model.skims.set_active(active)  # set_transit too, for the transit modes
model.run()
model.trip_matrices("am1")  # a period's trips, an AequilibraeMatrix with a core per assignment class
model.write_outputs("demand_results")  # tours, trips, and the household and person choices
```

A scenario can keep the long-term decisions of its base, who works and studies where and how many cars each household
owns, with `model.load_long_term_decisions(households, persons)` or the `long_term_decisions` key of its settings.

See [setting up a model](https://pedrocamargo.github.io/simpletour/setup.html).

## Development

Building needs a C++17 compiler with OpenMP. On Windows, `scripts\setup_dev.bat` once creates `.venv` with an editable
install, and `scripts\dev.bat` runs commands in it with the MSVC environment:

```
scripts\dev.bat python -m pytest
scripts\dev.bat ruff check
scripts\dev.bat ruff format --check
scripts\dev.bat ty check
```

On Linux and macOS:

```
uv venv
uv pip install meson-python ninja "cython>=3.1" --group lint
uv pip install --no-build-isolation -e ".[test]"
source .venv/bin/activate
```

The extension modules rebuild on import. The tests don't need AequilibraE.

The [development page](https://pedrocamargo.github.io/simpletour/development.html) has more on building, the
documentation and releases.

## Licence

simpletour is dual-licensed, at your option:

- the [GNU Affero General Public License](https://github.com/pedrocamargo/simpletour/blob/main/COPYING), version 3
  or later, which allows commercial use, with derivative works that you distribute or offer over a network published
  under the same terms;
- a [commercial licence](https://github.com/pedrocamargo/simpletour/blob/main/LICENSE-COMMERCIAL.md), for those who need
  other terms.

See [LICENSE](https://github.com/pedrocamargo/simpletour/blob/main/LICENSE). Versions up to 0.5.0 keep the licence they
were published with. Please refer to simpletour in the documentation of work developed with it.

## Contributing

Contributors transfer the rights in their contributions to the owner of the project, and keep a licence to use them. See
[CONTRIBUTING.md](https://github.com/pedrocamargo/simpletour/blob/main/CONTRIBUTING.md).
