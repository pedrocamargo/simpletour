"""Loading the inputs of a run, running it, and the AequilibraE run-module and command-line entry points.

The command line runs the model of a settings file on an AequilibraE project:

    python -m simpletour.model.entry SETTINGS AEQUILIBRAE_PROJECT [--warm-start RUN_OUTPUT]
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd
from aequilibrae.project.project import Project

from simpletour.context import ModelContext
from simpletour.data.aequilibrae_io import AequilibraeSupply
from simpletour.data.landuse import LandUse
from simpletour.data.population import Population
from simpletour.data.settings import load_coefficients, load_settings
from simpletour.data.skims import SkimStore
from simpletour.data.stations import Stations
from simpletour.model import feedback


def load(settings_path: str | Path) -> ModelContext:
    """Read and validate the settings, coefficients, land use, population and stations of a run

    Parameters
    ----------
    settings_path : str or Path
        The YAML settings file.

    Returns
    -------
    ModelContext
        With an empty skim store, which the feedback loop fills.
    """
    settings = load_settings(settings_path)
    landuse = LandUse.read(settings.landuse_path)
    coefficients = load_coefficients(settings, landuse)
    population = Population.read(settings.households_path, settings.persons_path, landuse, settings)
    n_zones = len(landuse.zone_ids)
    stations = Stations.read(settings.stations_path) if settings.stations_path else Stations.empty(n_zones)
    n_stations, n_periods = len(stations.station_id), len(settings.periods)
    skims = SkimStore(n_zones, n_stations, n_periods, settings.transit_period_of, settings.intrazonal_ratio)
    return ModelContext(settings, coefficients, landuse, population, skims, stations)


def run(
    settings_path: str | Path,
    project: Project | None = None,
    supply: feedback.Supply | None = None,
    warm_start: str | Path | None = None,
) -> ModelContext:
    """Run the model of a settings file

    Parameters
    ----------
    settings_path : str or Path
        The YAML settings file.
    project : Project, optional
        Open AequilibraE project, whose networks give the road, walk and bike skims and take the car demand.
    supply : feedback.Supply, optional
        Used instead of the project's.
    warm_start : str or Path, optional
        Output folder of an earlier run, typically the base of a scenario, whose road skims and shadow prices this run
        starts from.

    Returns
    -------
    ModelContext
    """
    if project is None and supply is None:
        raise ValueError("run needs an AequilibraE project or a supply")
    ctx = load(settings_path)
    if supply is None:
        supply = AequilibraeSupply(project, ctx.settings, ctx.landuse.zone_ids, ctx.stations)
    return feedback.run(ctx, supply, warm_start)


def demand_model(project: Project, settings_path: str | Path, warm_start: str | Path | None = None) -> ModelContext:
    """Run the demand model in feedback with the assignment, and write its outputs

    A function of a project's run module: `run/__init__.py` imports it, `parameters.yml` lists it under `run` with
    its `settings_path`, and `project.run["demand_model"]()` or `aeq -p PROJECT run demand_model` runs the model.

    Parameters
    ----------
    project : Project
        The open project; AequilibraE passes it.
    settings_path : str or Path
        Settings file. Relative to the project folder unless absolute, like the other paths.
    warm_start : str or Path, optional
        Output folder of an earlier run, whose road skims and shadow prices this run starts from.

    Returns
    -------
    ModelContext
    """
    folder = project.project_base_path
    return run(folder / settings_path, project=project, warm_start=folder / warm_start if warm_start else None)


def calibrate(
    project: Project, settings_path: str | Path, targets_path: str | Path, output_path: str | Path, max_iterations: int
) -> pd.DataFrame:
    """Calibrate on the skims of the last run, and write the calibrated coefficients and the report

    A function of a project's run module, like `demand_model`. `simpletour.calibration` has the command line.

    Parameters
    ----------
    project : Project
        The open project; AequilibraE passes it.
    settings_path : str or Path
        Settings file of the base year, whose output folder holds the skims. Relative to the project folder unless
        absolute, like the other paths.
    targets_path : str or Path
        YAML file of calibration targets.
    output_path : str or Path
        Folder for the calibrated coefficient files and calibration_report.csv.
    max_iterations : int
        As in `calibration.calibrate`.

    Returns
    -------
    pandas.DataFrame
        The report.
    """
    from simpletour import calibration  # calibration imports this module

    folder = project.project_base_path
    ctx = load(folder / settings_path)
    return calibration._calibrate_and_write(
        ctx,
        folder / targets_path,
        folder / output_path,
        max_iterations=max_iterations,
        skims=ctx.settings.output_folder,
    )


def main(argv: list[str] | None = None) -> None:
    """Run the model of a settings file on an AequilibraE project"""
    parser = argparse.ArgumentParser(prog="python -m simpletour.model.entry", description=main.__doc__)
    parser.add_argument("settings", type=Path, help="settings file")
    parser.add_argument("project", type=Path, help="AequilibraE project folder")
    parser.add_argument("--warm-start", type=Path, help="output folder of an earlier run to start from")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    with Project.open(args.project) as project:
        run(args.settings, project, warm_start=args.warm_start)


if __name__ == "__main__":
    main()
