"""Example models that ship with the package."""

from __future__ import annotations

import zipfile
from pathlib import Path

__all__ = ["create_example"]


def create_example(folder: str | Path) -> Path:
    """Unpack the Mount Isa example model, an AequilibraE project, into a folder

    The model is built from open data. Its coefficients are those of a model of Toowoomba, and it is neither
    calibrated nor validated for Mount Isa. The network of its project is
    licensed under the ODbL 1.0, not under the package's licence.

    Parameters
    ----------
    folder : str or Path
        The project folder, created if missing. It gets the network (`project_database.sqlite`), `parameters.yml`, the
        model's code in `run/`, where `simpletour_aequilibrae.py`, the run module, puts simpletour and AequilibraE's
        assignment in a feedback loop, `demand_model/` (model and assignment settings, coefficients, input tables and
        external trips), the calibration targets in `development/` and `README.md`, the sources and licences of the
        data. Files of the same names are overwritten.

    Returns
    -------
    Path
        The project folder, for `aequilibrae.project.project.Project.open`.
    """
    folder = Path(folder)
    with zipfile.ZipFile(Path(__file__).with_name("mount_isa.zip")) as archive:
        archive.extractall(folder)
    return folder
