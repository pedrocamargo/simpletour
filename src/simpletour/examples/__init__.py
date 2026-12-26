"""Example models that ship with the package."""

from __future__ import annotations

import zipfile
from pathlib import Path

__all__ = ["create_example", "create_medium_city"]


def create_example(folder: str | Path) -> Path:
    """Unpack the Mount Isa example model, an AequilibraE project, into a folder

    The model is built from open data. Its coefficients are those of a model of Toowoomba, and it is neither
    calibrated nor validated for Mount Isa. The network of its project is licensed under the ODbL 1.0, not under the
    package's licence.

    Parameters
    ----------
    folder : str or Path
        The project folder, created if missing. It gets the network (`project_database.sqlite`), `parameters.yml`, the
        model's code in `run/`, where `simpletour_aequilibrae.py`, the run module, puts simpletour and AequilibraE's
        assignment in a feedback loop, `demand_model/` (the model's settings, coefficients and input tables, and the
        run module's `assignment.yml`), the calibration targets in `development/` and `README.md`, the sources and
        licences of the data. Files of the same names are overwritten.

    Returns
    -------
    Path
        The project folder, for `aequilibrae.project.project.Project.open`.
    """
    folder = Path(folder)
    with zipfile.ZipFile(Path(__file__).with_name("mount_isa.zip")) as archive:
        archive.extractall(folder)
    return folder


def create_medium_city(folder: str | Path) -> Path:
    """Unpack the medium city, a generated model with public transport and its skims, into a folder

    A region of 120 zones and 24,000 persons, synthetic and transferred, with what the Mount Isa example lacks: bus,
    light rail and rail, park-and-ride, kiss-and-ride and bike-and-ride, an e-bike, a cordon toll and paid parking. It
    needs no AequilibraE project: its skims come with it.

    Parameters
    ----------
    folder : str or Path
        Created if missing. It gets `settings.yml`, `coefficients/`, `inputs/`, the skims in `skims/` as
        `SkimStore.save` writes them, calibration targets in `development/` and `README.md`. Files of the same names are
        overwritten.

    Returns
    -------
    Path
        The settings file. `DemandModel(path)`, then `model.skims.load(path.parent / "skims")`, makes it ready to run.
    """
    folder = Path(folder)
    with zipfile.ZipFile(Path(__file__).with_name("medium_city.zip")) as archive:
        archive.extractall(folder)
    return folder / "settings.yml"
