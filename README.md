# simpletour

A simple tour-based travel demand model, designed to be highly performant, easy to estimate and calibrate, and to serve
the planning needs of most small-to-medium cities. Every person of a synthetic population makes discrete choices with
explicit error terms. simpletour works well with [AequilibraE](https://www.aequilibrae.com) 2.0, whose projects it can use
for assignment and skims.

The [documentation](https://pedrocamargo.github.io/simpletour/) covers the concepts, every model file, a gallery of
examples on a small Mount Isa (Queensland) model that ships with the package, and the API reference. The example's
data has its own licences, stated in its `README.md`: ODbL 1.0 for the road network, from OpenStreetMap through
Overture Maps, and CC BY 4.0 for the rest.

## Install

```
pip install simpletour
```

Python 3.11 to 3.14. There are wheels for Windows (x86_64), Linux (x86_64 and aarch64, glibc 2.28 or newer) and macOS
(arm64). Elsewhere, and from a checkout with `pip install .`, the kernels are compiled, which needs a C++17 compiler with
OpenMP.

On x86_64 the kernels are compiled for x86-64-v2 by default, so no AVX2 is needed. On Windows, with a processor that has
it, building from source for x86-64-v3 makes the destination logsums about 20% faster, with the same results:

```
pip install simpletour --no-binary simpletour -Csetup-args=-Dx86_64_baseline=v3
```

On macOS, first run `brew install libomp`: simpletour uses Homebrew's OpenMP runtime, and AequilibraE, which is compiled
during the installation, must use the same one, so don't point `CC` or `CXX` at another compiler.

## Quick start

```python
from aequilibrae.project.project import Project
from simpletour.examples import create_example

with Project.open(create_example("mount_isa")) as project:  # unpacks the example's AequilibraE project
    ctx = project.run["demand_model"]()
```

A model is its AequilibraE project, with its code in `run/__init__.py`, listed in `parameters.yml`, and its files in
`demand_model/`: see [setting up a model](https://pedrocamargo.github.io/simpletour/setup.html).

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

The extension modules rebuild on import. Tests that create or open an AequilibraE project need mod_spatialite and must
be marked `@pytest.mark.spatialite`: the Linux and macOS wheel builds leave them out, as their Python can't load SQLite
extensions.

The [development page](https://pedrocamargo.github.io/simpletour/development.html) has more on building, the
documentation and releases.

## Licence

AequilibraE's licence: MIT with an added clause, under which the documentation of work developed with simpletour must
refer to it. See [LICENSE](https://github.com/pedrocamargo/simpletour/blob/main/LICENSE).
