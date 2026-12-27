"""What a run writes and reads back: results tables, matrices and skims, shadow prices, and the project's periods.

Every matrix, of demand and of skims of every mode, is over the same ids in the same order, `model.centroid_ids`: the
zones, then the other centroids (stations, external stations). Road skims to and from external stations are the run's
own average, as the demand model holds only the zones and its stations. No public transport, walking or cycling
reaches a centroid that the model doesn't give it: 0 in the transit skims, infinite in the walk and bike distances.
"""

import logging
import re
import shutil
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import numpy as np
import openmatrix as omx
import pandas as pd
from aequilibrae.matrix.aequilibrae_matrix import AequilibraeMatrix
from aequilibrae.project.project import Project

from .cycling import save_choice_sets
from .simpletour_api import ACTIVE_FIELDS, LOG_NAME, ROAD_FIELDS, TRANSIT_FIELDS, Model

RESULTS = "demand_results"
SHADOW_PRICES = "shadow_prices"
ITERATION = r"_iter_?\d+"  # ends the names of what a run keeps by iteration; before December 25, 2026, `_iter_<nn>`

logger = logging.getLogger(LOG_NAME)


def iteration_suffix(iteration: int) -> str:
    """`_iter<nn>`, which ends the names of what a run keeps of an iteration"""
    return f"_iter{iteration:02d}"


def remove_iterations(project: Project, folder: Path) -> None:
    """Delete the results, matrices, path files and tables of an earlier run's iterations, so that a shorter run leaves
    none of them, and its `convergence.csv`"""
    for name in project.results.list()["table_name"]:
        if re.fullmatch(rf"(traffic|walk|bike|transit)_.+{ITERATION}", name):
            project.results.delete_result(name)
            shutil.rmtree(project.project_base_path / "path_files" / name, ignore_errors=True)
    for file in [*project.matrices.folder.glob("*.omx"), *folder.glob("*.*")]:
        if re.search(rf"{ITERATION}$", file.stem):
            file.unlink()
    (folder / "convergence.csv").unlink(missing_ok=True)


def save_results(
    project: Project,
    name: str,
    data: pd.DataFrame,
    reference_table: str,
    label: dict,
    procedure: str,
    description: str,
    choice_sets: pd.DataFrame | None = None,
) -> None:
    """Save a table in the results database, in place of the one of that name, and its choice sets, if it has them, in
    `path_files/<name>` of the project or scenario"""
    results, path_files = project.results, project.project_base_path / "path_files" / name
    shutil.rmtree(path_files, ignore_errors=True)
    if name in results.list()["table_name"].to_numpy():
        results.delete_result(name)
    results.create(
        name, data, procedure=procedure, procedure_report=data.attrs.pop("report", None),
        timestamp=str(datetime.now()), description=description, reference_table=reference_table, **label,
    )  # fmt: skip
    if choice_sets is not None:
        save_choice_sets(path_files, choice_sets)


def save_matrices(
    project: Project,
    name: str,
    index: np.ndarray,
    cores: dict[str, np.ndarray],
    procedure: str,
    description: str,
    procedure_id: str | None = None,
) -> None:
    """Save an OMX file in the project's matrices folder, in place of the one of that name"""
    matrix = AequilibraeMatrix(index=np.asarray(index))
    for core, values in cores.items():
        matrix[core] = np.asarray(values, np.float64)
    project.matrices.folder.mkdir(exist_ok=True)
    (project.matrices.folder / name).unlink(missing_ok=True)
    project.matrices.save_matrix(
        name, matrix, procedure=procedure, procedure_id=procedure_id, timestamp=str(datetime.now()),
        description=description,
    )  # fmt: skip


def over_centroids(model: Model, values: np.ndarray, ids: np.ndarray, other: float) -> np.ndarray:
    """A matrix between some centroids as one between all of the model's, `other` elsewhere"""
    position = pd.Index(model.centroid_ids).get_indexer(ids)
    out = np.full((len(model.centroid_ids),) * 2, other, dtype=np.float64)
    out[np.ix_(position, position)] = values
    return out


# -- Road skims -------------------------------------------------------------------------------------------------------


class RoadAverage:
    """The road skims of the feedback loop between all centroids, averaged as the demand model averages its own (MSA)

    Only what the model doesn't keep is read from it: the pairs with an end at a centroid that is neither a zone nor a
    station, such as an external station.
    """

    def __init__(self, model: Model) -> None:
        self.model = model
        self.skims: dict[str, np.ndarray] = {}  # float32 (fields, N, N) by period

    def add(self, period: str, skims: dict[str, np.ndarray], weight: float) -> None:
        new = np.stack([skims[name] for name in ROAD_FIELDS]).astype(np.float32)
        for values in new:  # within a centroid, as the model does for zones
            np.fill_diagonal(values, np.inf)
            np.fill_diagonal(values, self.model.intrazonal_ratio * values.min(axis=1))
        old = self.skims.get(period)
        if old is not None and weight < 1:
            both = np.isfinite(old) & np.isfinite(new)
            new[both] = old[both] + np.float32(weight) * (new[both] - old[both])
        self.skims[period] = new

    def full(self, period: int) -> np.ndarray:
        """(time, distance, toll) over `centroid_ids`, with the model's own values where it has them"""
        out = self.skims[self.model.periods[period].name].copy()
        at = pd.Index(self.model.centroid_ids).get_indexer(self.model.skim_ids)
        own = self.model.road_skims(period)
        zones = len(self.model.zone_ids)
        stations = np.arange(len(self.model.skim_ids)) >= zones
        between_stations = np.outer(stations, stations)
        for field in range(len(ROAD_FIELDS)):
            block = out[field][np.ix_(at, at)]
            out[field][np.ix_(at, at)] = np.where(between_stations, block, own[field])
        return out


def save_road_skims(
    project: Project, model: Model, average: RoadAverage, suffix: str, barrier: np.ndarray | float,
    procedure_id: str | None = None,
) -> None:  # fmt: skip
    """Save the averaged road skims after an iteration among the project's matrices, without the barrier"""
    for i, period in enumerate(model.periods):
        values = average.full(i).astype(np.float64)
        if np.ndim(barrier):  # the average has the times of the assignment, but for the blocks of the model
            at = pd.Index(model.centroid_ids).get_indexer(model.skim_ids)
            values[0][np.ix_(at, at)] -= barrier[np.ix_(at, at)]
        what = f"Car minutes, km and toll, {period.name}, {model.clock(i)}"
        cores = dict(zip(ROAD_FIELDS, values, strict=True))
        name = f"skims_road_{period.name}{suffix}.omx"
        save_matrices(project, name, model.centroid_ids, cores, "skims", what, procedure_id)


def save_fixed_skims(
    project: Project, model: Model, barrier: np.ndarray | float, procedure_id: str | None = None
) -> None:
    """Save the skims that don't change in a run among the project's matrices: public transport, walk and bike"""
    groups = model.transit_groups if model.has_transit else []
    for group in groups:
        for i, name in enumerate(model.transit_periods):
            values = model.transit_skims(name, group).astype(np.float64)
            cores = {n: over_centroids(model, v, model.skim_ids, 0.0) for n, v in zip(TRANSIT_FIELDS, values)}
            if np.ndim(barrier):
                cores["ivt"] -= np.where(cores["boardings"] > 0, barrier, 0.0)
            with_it = ", ".join(p.name for p in model.periods if p.transit_period == name)
            what = f"Public transport minutes and boardings, {name} service (periods {with_it})"
            suffix = "" if len(groups) == 1 else f"_{group}"
            save_matrices(
                project, f"skims_transit_{name}{suffix}.omx", model.centroid_ids, cores, "skims", what, procedure_id
            )
    what = "Shortest distances on foot and by bicycle, km"
    cores = {
        name: over_centroids(model, values, model.zone_ids, np.inf)
        for name, values in zip(ACTIVE_FIELDS, model.active_skims(), strict=True)
    }
    save_matrices(project, "skims_walk_bike.omx", model.centroid_ids, cores, "skims", what, procedure_id)


def read_skims(path: Path, ids: np.ndarray, fields: tuple[str, ...]) -> np.ndarray:
    """Cores of an OMX file with a `main_index` of centroid ids, between `ids`, which it must have"""
    with omx.open_file(str(path)) as file:
        mapping = file.mapping("main_index")
        position = pd.Series(mapping).reindex(ids)
        if position.isna().any():
            raise ValueError(f"{path}: it lacks the centroids {ids[position.isna().to_numpy()].tolist()}")
        at = position.to_numpy(np.int64)
        return np.stack([file[field][:][np.ix_(at, at)] for field in fields])


# -- The state of a run -----------------------------------------------------------------------------------------------


def last_iteration(folder: str | Path) -> str:
    """`_iter<nn>` of the last iteration that a run of a project or scenario folder wrote"""
    files = (Path(folder) / RESULTS).glob(f"{SHADOW_PRICES}_iter*.npz")
    found = max((int(file.stem.rpartition("_iter")[2]) for file in files), default=None)
    if found is None:
        raise FileNotFoundError(f"{Path(folder) / RESULTS} has the results of no run")
    return iteration_suffix(found)


def load_run(model: Model, folder: str | Path, barrier: np.ndarray | float, warm_start: bool = False) -> None:
    """Give a model the skims and shadow prices of the last run of a project or scenario folder

    With `warm_start`, only the road skims and the shadow prices, as for a run that starts from another.
    """
    folder = Path(folder)
    suffix = last_iteration(folder)
    matrices = folder / "matrices"
    at = pd.Index(model.centroid_ids).get_indexer(model.skim_ids)
    added = barrier[np.ix_(at, at)] if np.ndim(barrier) else 0.0
    road = []
    for period in model.periods:
        values = read_skims(matrices / f"skims_road_{period.name}{suffix}.omx", model.skim_ids, ROAD_FIELDS)
        values[0] += added
        road.append(values)
    transit, active = None, None
    if not warm_start:
        if model.has_transit:
            transit = []
            groups = model.transit_groups
            for group in groups:
                for name in model.transit_periods:
                    file = f"skims_transit_{name}{'' if len(groups) == 1 else f'_{group}'}.omx"
                    values = read_skims(matrices / file, model.skim_ids, TRANSIT_FIELDS)
                    values[0] += np.where(values[3] > 0, added, 0.0)
                    transit.append(values)
        active = read_skims(matrices / "skims_walk_bike.omx", model.zone_ids, ACTIVE_FIELDS)
    state = folder / RESULTS / f"{SHADOW_PRICES}{suffix}.npz"
    model.load_state(state, road, transit, active, warm_start=warm_start)


# -- Periods ----------------------------------------------------------------------------------------------------------


def period_table(model: Model) -> pd.DataFrame:
    """The periods of the settings as in the project's `periods` table: start and end in seconds from midnight, past
    24 hours for one that ends on the next day, as in timetables. Period 1 of a project is the whole day."""
    first = [int(np.flatnonzero(model.hour_period == i)[0]) + model.day_start for i in range(len(model.periods))]
    names = [f"{period.name} ({model.clock(i)})" for i, period in enumerate(model.periods)]
    return pd.DataFrame(
        {
            "period_id": range(2, 2 + len(first)),
            "period_start": [3600 * hour for hour in first],
            "period_end": [3600 * hour for hour in [*first[1:], model.day_start + 24]],
            "period_description": names,
        }
    )


def write_periods(project: Project, model: Model) -> None:
    """Make the periods of the settings the periods of the project, besides the whole day"""
    table = project.tables.periods
    for period_id in table.data.period_id:
        if period_id != 1:
            table.delete(int(period_id))
    for row in period_table(model).itertuples(index=False):
        table.new_period(row.period_id, row.period_start, row.period_end, row.period_description)


def check_periods(project: Project, model: Model) -> None:
    """Raise unless the project has the periods of the settings"""
    found = project.tables.periods.data
    columns = ["period_id", "period_start", "period_end", "period_description"]
    found = found.loc[found.period_id != 1, columns].sort_values("period_id")
    if found.to_numpy().tolist() != period_table(model).to_numpy().tolist():
        raise ValueError("the project's periods table doesn't have the periods of the settings: run write_periods")


@contextmanager
def timed(step: str):
    """Log the time that a step takes"""
    start = time.perf_counter()
    yield
    logger.info("%s: %.2f s", step, time.perf_counter() - start)
