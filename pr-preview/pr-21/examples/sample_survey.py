"""The survey of the estimation examples and their comparisons. Mount Isa has no survey, so they take a sample of a run
of its model as one: the coefficients that generated the choices are then known, to compare the estimates with."""

import logging
import shutil
import sys
import tempfile
import warnings
from collections.abc import Callable
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import yaml
from aequilibrae.project.project import Project

from simpletour import DemandModel, estimation

warnings.filterwarnings("ignore", message="IProgress not found")  # of the progress bar that Biogeme imports
_temporary = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)  # removed when the example ends


def run() -> tuple[Path, DemandModel]:
    """Run a copy of the example's project, then the model once more on the saved skims, those that estimation uses

    Returns the copy's folder and the model.
    """
    root = Path(shutil.copytree("mount_isa", Path(_temporary.name) / "mount_isa"))
    sys.path.insert(0, str(root))  # for the run module
    from run.simpletour_aequilibrae import last_run  # ty: ignore

    log = logging.getLogger("simpletour")
    log.setLevel(logging.ERROR)  # without the check warnings of the example's model, such as a logsum coefficient of 0
    with Project.open(root) as project:
        project.run["demand_model"]()
    model = last_run(root)
    model.run()
    log.setLevel(logging.NOTSET)
    return root, model


def tables(model: DemandModel, n_households: int = 4_000) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """The households, persons and tours of a survey: a sample of the run's households, with all their persons and
    tours, and the run's choices as the observed ones"""
    households = pd.read_parquet(model.settings.households_path).drop(columns="cars")
    households = households.sample(n_households, random_state=1)
    households = households.merge(model.households[["household_id", "cars"]], on="household_id")
    persons = pd.read_parquet(model.settings.persons_path)
    usual = model.persons[["person_id", "work_zone_id", "school_zone_id", "works_from_home"]]
    persons = persons[persons.household_id.isin(households.household_id)].merge(usual, on="person_id")
    columns = ["person_id", "purpose", "instance", "destination_id", "mode", "out_hour", "ret_hour"]
    tours = model.tours.loc[model.tours.person_id.isin(persons.person_id), columns]
    return households, persons, tours


def coefficients(root: Path, name: str) -> dict:
    """The coefficient file `<name>.yml` of the example, whose values generated the survey"""
    return yaml.safe_load((root / "demand_model" / "coefficients" / f"{name}.yml").read_text(encoding="utf-8"))


def load_changed(root: Path, model: DemandModel, name: str, change: Callable[[dict], None]) -> None:
    """Load into the model a copy of the example's coefficient files, with `<name>.yml` as `change` edits it"""
    folder = root / "demand_model" / "changed"
    shutil.copytree(root / "demand_model" / "coefficients", folder, dirs_exist_ok=True)
    entries = coefficients(root, name)
    change(entries)
    (folder / f"{name}.yml").write_text(yaml.safe_dump(entries, sort_keys=False), encoding="utf-8")
    model.load_coefficients(folder)


def compare(truth: dict[str, float], *results: estimation.Result) -> pd.DataFrame:
    """The estimates of each beta next to its generating value, and their difference in robust standard errors"""
    estimates = pd.concat([result.estimates for result in results])
    comparison = estimates[["value", "robust_std_err"]].assign(generating=pd.Series(truth))
    comparison["errors_away"] = (comparison.value - comparison.generating) / comparison.robust_std_err
    return comparison


def plot_errors(comparison: pd.DataFrame) -> None:
    """Each estimate's difference from the generating value, in robust standard errors"""
    fig, ax = plt.subplots(figsize=(8, 1.8 + 0.25 * len(comparison)))
    ax.axvspan(-2, 2, color="grey", alpha=0.15)
    ax.axvline(0, color="grey", linewidth=0.8)
    ax.plot(comparison.errors_away, comparison.index, "o")
    ax.invert_yaxis()
    title = "Estimate less generating value, shaded within 2 standard errors"
    ax.set(title=title, xlabel="robust standard errors", xlim=(-4, 4))
