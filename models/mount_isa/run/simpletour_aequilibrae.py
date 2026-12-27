"""Running simpletour in an AequilibraE project: skims, assignment, feedback and calibration.

This module is the example's, not simpletour's: copy it into the project's `run` folder and adapt it. `run/__init__.py`
imports `demand_model`, `calibrate` and `elasticities`, `parameters.yml` lists them under `run`, and `assignment.yml`,
next to the settings file, holds the road assignment, the walk and bike graphs and the stopping rules of the feedback
loop, with comments on each key.

What the project must provide:

- the road network, whose link fields `assignment.yml` names. A field is one column, or one per direction
  (`capacity_ab`, `capacity_ba`); each link carries the letters of the modes that may use it in `modes`;
- a centroid for every `zone_id` of the land use, with connectors for the car, walk and bike, and one for every
  `centroid_id` of the settings' centroids table (stations, traffic generators, etc.), with car connectors; a
  bike-and-ride station also needs bike connectors, or the bike distances never reach it;
- the periods of the settings in its `periods` table: `write_periods` writes them.

What it assigns: in every iteration, the residents' vehicle trips by class, the classes that the `car_driver` modes
give in `assignment` and park-and-ride and kiss-and-ride in `access_assignment`, each a traffic class with the road's
toll and value of time (with VoT bands, the sum of the class's bands). The road skims are those of the residents' paths
of least time plus toll: free-flow at the start, congested after each period's equilibrium, in minutes without the toll,
km and currency. After the loop, the trips of the modes named `walk` and `bike` between zones take the shortest paths of
the walk and bike graphs. Nothing else is assigned, and no transit skims are set: a model with transit sets them with
`skims.set_transit` from skims made by other means.

A run writes, in the folder of the project or of its active scenario:

- `matrices/`: the demand of every period, in OMX: `demand_<period>_iter_<nn>`;
- the results database: `traffic_<period>_iter_<nn>` and, of the last iteration, `walk_<period>_iter_<nn>` and
  `bike_<period>_iter_<nn>`;
- `demand_results/`: the synthetic population that `run/population.py` makes first, if `population.yml` is next to
  the settings (`households.parquet`, `persons.parquet`); tours, trips, choices and the summary (`trips_iter_<nn>.parquet`, `summary_iter_<nn>.parquet`),
  `convergence.csv`, the shadow prices (`state.npz`) and the skims at the end of the run (`skims/`, as `skims.save`
  writes them). The summaries of two scenarios compare with `simpletour.compare`.

The demand and the traffic are kept for every iteration of the feedback loop, or only for the last one with
`feedback.last_iteration_only`.

Every matrix is over `model.centroid_ids`: the zones, then the other centroids (P&R stations, traffic generators, etc.).
Paths are relative to the folder of the project, or of its active scenario, and those in `assignment.yml` to its folder.
"""

from __future__ import annotations

import dataclasses
import logging
import re
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
import yaml
from aequilibrae.matrix.aequilibrae_matrix import AequilibraeMatrix
from aequilibrae.project.project import Project
from aequilibrae.traffic import TrafficAssignment, TrafficClass
from aequilibrae.traffic.vdf import builtin_vdfs

from simpletour import DemandModel

from .population import synthesise_population

METRES_PER_KM = 1000.0  # AequilibraE keeps link distances in metres
OWN_MATRICES = ("car_passenger", "walk", "bike")  # modes whose trips are only in the trip list
ROAD_REQUIRED = (
    "mode",
    "time_field",
    "distance_field",
    "capacity_field",
    "capacity_factors",
    "algorithm",
    "max_iter",
    "rgap",
    "vdf",
    "vdf_parameters",
)
ROAD_OPTIONAL = ("toll_field", "value_of_time", "block_centroid_flows", "link_types")
FEEDBACK = ("max_iterations", "skim_change", "demand_change")
RESULTS = "demand_results"
ITERATION = r"_iter_\d+"  # ends the names of what a run keeps by iteration

logger = logging.getLogger("simpletour")


# -- The functions that parameters.yml lists --------------------------------------------------------------------------


def demand_model(
    project: Project,
    settings_path: str | Path,
    year: str | int | None = None,
    warm_start: str | Path | None = None,
    coefficients: str | Path | None = None,
) -> DemandModel:
    """Run the model: skims, demand and assignments, with feedback

    Parameters
    ----------
    project
        The open project; AequilibraE passes it.
    settings_path
        The model's settings file, with `assignment.yml` next to it, and `population.yml` if the run makes the
        synthetic population first.
    year
        Year of the records in the results database.
    warm_start
        Folder of the project or scenario whose last run gives the road skims and shadow prices that this run starts
        from: `.` for its own, and typically `../..`, the base, for a scenario. Free-flow times by default.
    coefficients
        Folder of coefficient files to run with in place of the settings' own, such as that which `calibrate` writes.

    Returns
    -------
    DemandModel
        With the tours, trips and averaged skims of the last iteration.
    """
    folder = project.project_base_path
    population = Path(settings_path).with_name("population.yml")
    if (folder / population).exists():
        with timed("synthetic population"):
            synthesise_population(project, population)
    model = DemandModel(folder / settings_path)
    if coefficients:
        model.load_coefficients(folder / coefficients)
    check_periods(project, model.settings)
    assignment = read_assignment((folder / settings_path).parent / "assignment.yml")
    check_capacity_factors(assignment["road"]["capacity_factors"], model.settings)
    road = RoadNetwork(project, assignment["road"], model.centroid_ids, road_classes(model))
    with timed("initial skims"):
        set_initial_skims(model, road, assignment)
    if warm_start:
        load_run(model, folder / warm_start, warm_start=True)
    remove_iterations(project, folder / RESULTS)
    label = {"scenario": project.scenario.name, "year": None if year is None else str(year)}
    label["procedure_id"] = uuid4().hex  # shared by all that this run writes
    history = run_feedback(project, model, road, assignment["feedback"], label)
    with timed("other modes"):
        suffix = f"_iter_{len(history):02d}"
        assign_other_modes(project, model, road, assignment, label, suffix)
    with timed("skims and state"):
        model.skims.save(folder / RESULTS / "skims")
        model.save_state(folder / RESULTS / "state.npz")
        history.to_csv(folder / RESULTS / "convergence.csv", index=False)
    return model


def calibrate(
    project: Project,
    settings_path: str | Path,
    targets_path: str | Path,
    output_path: str | Path,
    max_iterations: int,
    rounds: int = 1,
) -> pd.DataFrame:
    """Calibrate on the skims of the last run, and write the calibrated coefficients and `calibration_report.csv`

    With more than one round, each one calibrates on the last run's skims, writes the coefficients and runs
    `demand_model` with them, so that the next round, which goes on from them, sees their traffic, and the project ends
    with a run of the calibrated model. One round makes no run.

    Returns the report: each target with the model values before the first round and after the last, from the
    calibration and so, with several rounds, on the skims from before the final run.
    """
    folder = project.project_base_path
    for number in range(rounds):
        model = last_run(folder, settings_path)
        if number:  # from the coefficients of the round before
            model.load_coefficients(folder / output_path)
        report = model.calibrate(folder / targets_path, max_iterations=max_iterations)
        model.write_coefficients(folder / output_path)
        if number == 0:
            initial = report["initial"]
        report["initial"] = initial
        report.to_csv(folder / output_path / "calibration_report.csv", index=False)
        if rounds > 1:
            demand_model(project, settings_path, warm_start=".", coefficients=output_path)
    return report


def elasticities(
    project: Project, settings_path: str | Path, output_path: str | Path, coefficients: str | Path | None = None
) -> pd.DataFrame:
    """The elasticities of the model to its level of service and prices, written as `elasticities.csv`

    The model has the coefficients of the settings file, or those of the folder `coefficients`, such as that which
    `calibrate` writes. The skims of the last run stay fixed, so these are the demand model's own responses: see
    `DemandModel.elasticities`.
    """
    folder = project.project_base_path
    model = last_run(folder, settings_path)
    if coefficients:
        model.load_coefficients(folder / coefficients)
    model.run()  # the choices on those skims, which the tests change one input at a time
    table = model.elasticities()
    (folder / output_path).mkdir(parents=True, exist_ok=True)
    table.to_csv(folder / output_path / "elasticities.csv", index=False)
    return table


# -- The feedback loop ------------------------------------------------------------------------------------------------


def road_classes(model: DemandModel) -> list[str]:
    """The model's classes of vehicle trips, which the road takes: those that its car_driver modes give in `assignment`,
    and its park-and-ride and kiss-and-ride modes in `access_assignment`, in the order of the classes"""
    modes = model.modes
    used = set(modes.assignment[modes.kind == "car_driver"])
    used |= set(modes.access_assignment[modes.kind.isin(["park_and_ride", "kiss_and_ride"])])
    return [name for name in model.trips.assignment_class.cat.categories if name in used]


def matrix(model: DemandModel, cores: dict[str, np.ndarray]) -> AequilibraeMatrix:
    """Matrices over `model.centroid_ids`, as the skim setters take them"""
    result = AequilibraeMatrix(index=model.centroid_ids)
    for core, values in cores.items():
        result[core] = np.asarray(values, np.float64)
    return result


def set_initial_skims(model: DemandModel, road: RoadNetwork, assignment: dict) -> None:
    """Free-flow road skims in every period, and the walk and bike distances"""
    free_flow = road.free_flow_skims()
    for period in model.settings.periods:
        model.skims.set_road(period.name, matrix(model, free_flow))

    # Shortest distances on the walk and bike graphs, or the free-flow road distances without a mode, between the zones
    # and stations: the store keeps those between zones, and bike-and-ride's from the zones to its stations and back
    ids = np.concatenate([model.zone_ids, model.station_ids])
    at = pd.Index(model.centroid_ids).get_indexer(ids)
    pairs = np.ix_(at, at)
    distances = {}
    for name in ("walk", "bike"):
        mode = assignment.get(f"{name}_mode")
        km = np.full_like(free_flow["distance"], np.inf)  # over centroid_ids
        km[pairs] = free_flow["distance"][pairs] if mode is None else road.distances(mode, ids)
        distances[f"{name}_distance"] = km
    model.skims.set_active(matrix(model, distances))


def run_feedback(project: Project, model: DemandModel, road: RoadNetwork, feedback: dict, label: dict) -> pd.DataFrame:
    """Run the demand model and the assignment in turn until they converge, averaging the road skims (MSA)

    `feedback` is the section of that name in `assignment.yml`. The loop stops from the second iteration on, once the
    demand-weighted change of the car times is below `skim_change` and the change of car demand (the sum of
    |D_k - D_{k-1}| over the OD pairs and periods, as a share of the sum of D_{k-1}) is below `demand_change`, or after
    `max_iterations`.

    Each iteration saves its assignments and writes its demand, with `_iter_<nn>` in their names. With
    `last_iteration_only`, the assignments of the previous iteration are deleted as the new ones are saved, and only the
    demand of the last iteration is written.

    Returns the convergence measures of each iteration.
    """
    car = {}  # car demand of each period in the previous iteration
    previous = None  # total car trips of the previous iteration
    history = []
    last_only = feedback.get("last_iteration_only", False)
    for iteration in range(1, feedback["max_iterations"] + 1):
        suffix = f"_iter_{iteration:02d}"
        model.run()
        skim_change = total = moved = 0.0
        vehicles = []
        for i, period in enumerate(model.settings.periods):
            residents = model.trip_matrices(period.name, classes=road_classes(model))
            classes = {name: residents[name] for name in residents}
            demand = sum(classes.values())  # of every class
            with timed(f"assignment {period.name}"):
                skims = road.assign(period, classes)
            name, when = f"traffic_{period.name}", f"{period.name}, {clock(model.settings, i)}"
            save_results(
                project, name + suffix, road.link_flows[period.name], "links", label, "traffic assignment",
                f"Vehicles by class and congested times, {when}, iteration {iteration}",
            )  # fmt: skip
            if last_only and iteration > 1:
                project.results.delete_result(f"{name}_iter_{iteration - 1:02d}")
            change = model.skims.set_road(period.name, matrix(model, skims), weight=1 / iteration, demand=residents)
            skim_change = max(skim_change, change)
            vehicles.append(classes)
            demand = demand.astype(np.float32)  # half the memory, and exact for trip counts
            total += float(demand.sum(dtype=np.float64))
            if period.name in car:
                moved += float(np.abs(demand - car[period.name]).sum(dtype=np.float64))
            car[period.name] = demand
        if not last_only:
            with timed("demand results"):
                write_demand(project, model, vehicles, label, iteration)
        demand_change = np.nan if previous is None else moved / max(previous, 1.0)
        history.append(
            {"iteration": iteration, "car_trips": total, "skim_change": skim_change, "demand_change": demand_change}
        )
        logger.info(
            "iteration %d: %.0f car trips, skim change %.5f, demand change %.5f",
            iteration,
            total,
            skim_change,
            demand_change,
        )
        # never true in the first iteration, where demand_change is NaN
        if skim_change < feedback["skim_change"] and demand_change < feedback["demand_change"]:
            break
        previous = total
    else:
        logger.warning(
            "not converged after %d iterations: skim change %.5f, demand change %.5f",
            feedback["max_iterations"],
            skim_change,
            demand_change,
        )
    if last_only:
        with timed("demand results"):
            write_demand(project, model, vehicles, label, iteration)
    return pd.DataFrame(history)


def remove_iterations(project: Project, folder: Path) -> None:
    """Delete the results, matrices and tables of an earlier run's iterations, so that a shorter run leaves none of
    them"""
    for name in project.results.list()["table_name"]:
        if re.fullmatch(rf"(traffic|walk|bike)_.+{ITERATION}", name):
            project.results.delete_result(name)
    for file in [*project.matrices.folder.glob("demand_*_iter_*.omx"), *folder.glob("*_iter_*")]:
        file.unlink()


# -- What a run writes ------------------------------------------------------------------------------------------------


def write_demand(
    project: Project, model: DemandModel, vehicles: list[dict[str, np.ndarray]], label: dict, iteration: int
) -> None:
    """Tours, trips and choices of the model's last run, and the demand matrices of each period"""
    model.write_outputs(project.project_base_path / RESULTS, iteration=iteration, summary=True)
    suffix = f"_iter_{iteration:02d}"
    for i, period in enumerate(model.settings.periods):
        save_matrices(
            project, f"demand_{period.name}{suffix}.omx", model.centroid_ids, {**vehicles[i], **persons(model, i)},
            "demand model", f"Trips of a weekday, {period.name}, {clock(model.settings, i)}: vehicles "
            f"({', '.join(vehicles[i])}) and persons (the others)", label["procedure_id"],
        )  # fmt: skip


def persons(model: DemandModel, period: int) -> dict[str, np.ndarray]:
    """Person trips of a period between centroids by the modes that are not cars' drivers"""
    name, trips, centroids = model.settings.periods[period].name, model.trips, pd.Index(model.centroid_ids)
    trips = trips[trips.period == name]
    out = {}
    for mode in OWN_MATRICES:
        if mode in model.modes.index:
            chosen = trips[trips["mode"] == mode]
            out[mode] = np.zeros((len(centroids),) * 2)
            ends = centroids.get_indexer(chosen.origin_id), centroids.get_indexer(chosen.destination_id)
            np.add.at(out[mode], ends, 1.0)
    return out


def assign_other_modes(
    project: Project,
    model: DemandModel,
    road: RoadNetwork,
    assignment: dict,
    label: dict,
    suffix: str,
) -> None:
    """Assign the pedestrians and cyclists of the last iteration on the shortest paths, and save the results

    A mode without its `walk_mode` or `bike_mode` in `assignment.yml` is not assigned. Trips within a zone are in the
    matrices but not in the assignments.
    """
    settings, zones = model.settings, len(model.zone_ids)
    for i, period in enumerate(settings.periods):
        people, when = persons(model, i), f"{period.name}, {clock(settings, i)}"
        for name, what in (("walk", "Walking"), ("bike", "Bicycle")):
            if name not in people or not assignment.get(f"{name}_mode"):
                continue
            trips = people[name][:zones, :zones]
            flows = road.shortest_paths(name, assignment[f"{name}_mode"], trips, model.zone_ids)
            save_results(
                project, f"{name}_{period.name}{suffix}", flows, "links", label, "all-or-nothing assignment",
                f"{what} trips on the shortest paths, {when}",
            )  # fmt: skip


def save_results(
    project: Project,
    name: str,
    data: pd.DataFrame,
    reference_table: str,
    label: dict,
    procedure: str,
    description: str,
) -> None:
    """Save a table in the results database, in place of the one of that name"""
    results = project.results
    if name in results.list()["table_name"].to_numpy():
        results.delete_result(name)
    results.create(
        name, data, procedure=procedure, procedure_report=data.attrs.pop("report", None),
        timestamp=str(datetime.now()), description=description, reference_table=reference_table, **label,
    )  # fmt: skip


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


# -- The skims and shadow prices of a run -----------------------------------------------------------------------------


def load_run(model: DemandModel, folder: str | Path, warm_start: bool = False) -> None:
    """Give a model the skims and shadow prices of the last run of a project or scenario folder

    With `warm_start`, only the road skims and the shadow prices, as for a run that starts from another: set the
    model's own free-flow road skims and walk and bike distances first, which fix its candidate stations. A centroid
    that the folder's run doesn't have, such as a new station, keeps the model's own road skims.
    """
    results = Path(folder) / RESULTS
    if not warm_start:
        model.skims.load(results / "skims")
        model.load_state(results / "state.npz")
        return
    model.load_state(results / "state.npz", warm_start=True)
    for period in model.settings.periods:
        own = model.skims.get_road(period.name)
        base = AequilibraeMatrix.from_omx(results / "skims" / f"road_{period.name}.omx")
        at = pd.Index(np.asarray(base.index, np.int64)).get_indexer(model.centroid_ids)
        known = np.flatnonzero(at >= 0)
        for core in own:
            own[core][np.ix_(known, known)] = base[core][np.ix_(at[known], at[known])]
        model.skims.set_road(period.name, own)


def last_run(folder: str | Path, settings_path: str | Path = "demand_model/settings.yml") -> DemandModel:
    """The model of a settings file, with the skims and shadow prices of the last run of its project or scenario"""
    model = DemandModel(Path(folder) / settings_path)
    load_run(model, folder)
    return model


# -- Periods ----------------------------------------------------------------------------------------------------------


def period_table(settings) -> pd.DataFrame:
    """The periods of the settings as in the project's `periods` table: start and end in seconds from midnight, past
    24 hours for one that ends on the next day, as in timetables. Period 1 of a project is the whole day."""
    first = [(period.start - settings.day_start) % 24 + settings.day_start for period in settings.periods]
    names = [f"{period.name} ({clock(settings, i)})" for i, period in enumerate(settings.periods)]
    return pd.DataFrame(
        {
            "period_id": range(2, 2 + len(first)),
            "period_start": [3600 * hour for hour in first],
            "period_end": [3600 * hour for hour in [*first[1:], settings.day_start + 24]],
            "period_description": names,
        }
    )


def clock(settings, period: int) -> str:
    """The hours of a period, such as 7:00 to 8:00"""
    return f"{settings.periods[period].start}:00 to {settings.periods[period].end}:00"


def write_periods(project: Project, settings) -> None:
    """Make the periods of the settings the periods of the project, besides the whole day"""
    table = project.tables.periods
    for period_id in table.data.period_id:
        if period_id != 1:
            table.delete(int(period_id))
    for row in period_table(settings).itertuples(index=False):
        table.new_period(row.period_id, row.period_start, row.period_end, row.period_description)


def check_periods(project: Project, settings) -> None:
    """Raise unless the project has the periods of the settings"""
    found = project.tables.periods.data
    columns = ["period_id", "period_start", "period_end", "period_description"]
    found = found.loc[found.period_id != 1, columns].sort_values("period_id")
    if found.to_numpy().tolist() != period_table(settings).to_numpy().tolist():
        raise ValueError(
            "the project's periods table doesn't have the periods of the settings: run write_periods of "
            "run/simpletour_aequilibrae.py"
        )


# -- Road assignment and skims ----------------------------------------------------------------------------------------


class RoadNetwork:
    """The road network of the project: free-flow skims, the assignment of each period and walk and bike paths

    Link times are minutes and link distances metres. With a `toll_field`, route choice adds the tolls to the time at
    `value_of_time`, in currency per hour. Each period's assignment multiplies the capacities by its capacity factor.
    `link_types` scale the capacity and free-flow speed of the links of a `link_type` and replace their VDF parameters.

    Parameters
    ----------
    project
        The open project.
    settings
        The `road` section of `assignment.yml`.
    centroid_ids
        Node ids of the centroids of the skims and demand: the zones, then the others.
    classes
        The classes of the vehicle trips, `road_classes` of the model, each with the road's toll and value of time.

    `link_flows` has the link results of each period's last assignment.
    """

    def __init__(
        self,
        project: Project,
        settings: dict,
        centroid_ids: np.ndarray,
        classes: list[str] | tuple[str, ...] = ("car",),
    ) -> None:
        self.project = project
        self.settings = settings
        self.centroid_ids = np.asarray(centroid_ids, np.int64)
        self.link_flows: dict[str, pd.DataFrame] = {}
        self._paths: dict = {}  # the networks of shortest_paths, by mode
        self.block_centroids = settings.get("block_centroid_flows", True)
        self.toll = settings.get("toll_field")
        self.value_of_time = settings["value_of_time"] / 60 if self.toll else 1.0  # currency per minute
        self.classes = tuple(classes)

        tolls = [self.toll] if self.toll else []
        self.skim_fields = [settings["distance_field"], *tolls]
        vdf_fields = [value for value in settings["vdf_parameters"].values() if isinstance(value, str)]
        fields = [settings["time_field"], settings["capacity_field"], *self.skim_fields, *vdf_fields]
        network = project.road.build_network(fields=list(dict.fromkeys(fields)), modes=[settings["mode"]])
        if (missing := np.setdiff1d(self.centroid_ids, network.lonlat.index)).size:
            raise ValueError(f"centroid ids that are not nodes of the project: {missing.tolist()}")
        links = network.links
        for field in tolls:  # untolled links are usually left empty
            columns = link_columns(links, field)
            links[columns] = links[columns].fillna(0.0)
        self.vdf_parameters = settings["vdf_parameters"]
        if settings.get("link_types"):
            links, self.vdf_parameters = apply_link_types(links, settings)
        self.network = dataclasses.replace(network, links=links, centroids=self.centroid_ids)

    def free_flow_skims(self) -> dict[str, np.ndarray]:
        """Time (minutes), distance (km) and toll of the free-flow paths of least time plus toll"""
        time_field = self.settings["time_field"]
        graph = self.network.build_graph(
            self.settings["mode"],
            time_field,
            skimming=[time_field, *self.skim_fields],
            compact=True,
            remove_dead_ends=True,
            block_centroid_flows=self.block_centroids,
        )
        if self.toll:
            values = self.network.field_values
            graph.set_costs(values(time_field) + values(self.toll) / self.value_of_time)
        skims = dict(graph.compute_skims().results.skims)
        if self.toll:  # the time skim is the path cost, turn penalties included: take the tolls out of it
            cost = skims[time_field]
            minutes = np.full_like(cost, np.inf)
            np.subtract(cost, skims[self.toll] / self.value_of_time, out=minutes, where=np.isfinite(cost))
            skims[time_field] = minutes
        return self._model_skims(skims, time_field)

    def assign(self, period, demand: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Assign the vehicles of a period to equilibrium and skim the congested network

        Parameters
        ----------
        period
            One of the model's periods.
        demand
            Vehicle trips between the centroids by class, those of `classes`.

        Returns
        -------
        dict
            Congested time, distance and toll of the paths of the first class, as `free_flow_skims`.
        """
        settings = self.settings
        links = self.network.links
        capacity = link_columns(links, settings["capacity_field"])
        factor = settings["capacity_factors"][period.name]
        links = links.assign(**{column: links[column].astype(np.float64) * factor for column in capacity})
        assignment = TrafficAssignment(
            network=dataclasses.replace(self.network, links=links),
            classes=[self._traffic_class(name, trips) for name, trips in demand.items()],
            time_field=settings["time_field"],
            capacity_field=settings["capacity_field"],
            vdf=builtin_vdfs()[settings["vdf"].lower()],
            name_mapping=self.vdf_parameters,
            algorithm=settings["algorithm"],
            project=self.project,
        )
        flows = assignment.execute(max_iterations=settings["max_iter"], rgap=settings["rgap"])
        flows.attrs["report"] = {"convergence": assignment.assignment.convergence_report, "setup": assignment.info()}
        self.link_flows[period.name] = flows
        skims = assignment.skim_congested(self.skim_fields, return_matrices=True)
        return self._model_skims(skims[self.classes[0]].matrices, "__congested_time__")

    def distances(self, mode: str, zone_ids: np.ndarray) -> np.ndarray:
        """Shortest distances between centroids, zones and stations, on the graph of a mode, km"""
        field = self.settings["distance_field"]
        graph = self.project.road.build_graph(
            mode,
            field,
            fields=[],
            centroids=zone_ids,
            skimming=field,
            compact=True,
            remove_dead_ends=True,
            block_centroid_flows=self.block_centroids,
        )
        return graph.compute_skims().results.skims[field] / METRES_PER_KM

    def shortest_paths(self, name: str, mode: str, trips: np.ndarray, zone_ids: np.ndarray) -> pd.DataFrame:
        """Trips on each link by the shortest paths of a mode between zones, those of `distances`"""
        field = self.settings["distance_field"]
        matrix = AequilibraeMatrix(index=np.asarray(zone_ids))
        matrix[name] = np.asarray(trips, np.float64)
        if mode not in self._paths:
            network = self.project.road.build_network(fields=[field], modes=[mode])
            self._paths[mode] = dataclasses.replace(network, centroids=np.asarray(zone_ids, np.int64))
        options = {"block_centroid_flows": self.block_centroids}
        people = TrafficClass(name=name, mode=mode, cost=field, demand=matrix, graph_options=options)
        assignment = TrafficAssignment(network=self._paths[mode], classes=[people], project=self.project)
        return assignment.execute()[[f"{name}_ab", f"{name}_ba", f"{name}_tot"]]

    def _model_skims(self, skims, time_name: str) -> dict[str, np.ndarray]:
        distance = skims[self.settings["distance_field"]] / METRES_PER_KM
        toll = skims[self.toll] if self.toll else np.zeros_like(distance)
        return {"time": np.array(skims[time_name]), "distance": distance, "toll": toll}

    def _traffic_class(self, name: str, demand: np.ndarray) -> TrafficClass:
        matrix = AequilibraeMatrix(index=self.centroid_ids)
        matrix[name] = demand  # the link flow columns are named after it
        return TrafficClass(
            name=name,
            mode=self.settings["mode"],
            cost=self.settings["time_field"],
            demand=matrix,
            fixed_cost_field=self.toll,
            vot=self.value_of_time,
            graph_options={"block_centroid_flows": self.block_centroids},
        )


def apply_link_types(links: pd.DataFrame, road: dict) -> tuple[pd.DataFrame, dict]:
    """The links with the capacities and free-flow times of their `link_type`, and the VDF parameters to use

    An overridden VDF parameter gets columns of its own, so that a field also read for something else keeps its values.
    """
    entries = {link_type: entry or {} for link_type, entry in road["link_types"].items()}
    if missing := sorted(entries.keys() - set(links["link_type"])):
        raise ValueError(f"assignment.yml: road.link_types: no link of mode {road['mode']!r} has the type {missing}")

    def by_type(key: str, other: float | pd.Series) -> pd.Series:
        values = {link_type: float(entry[key]) for link_type, entry in entries.items() if key in entry}
        return links["link_type"].map(values).astype(np.float64).fillna(other)

    factors = {road["capacity_field"]: by_type("capacity", 1.0), road["time_field"]: 1 / by_type("speed", 1.0)}
    for field, factor in factors.items():
        for column in link_columns(links, field):
            links[column] = links[column].astype(np.float64) * factor
    parameters = dict(road["vdf_parameters"])
    for name, source in road["vdf_parameters"].items():
        if not any(name in entry for entry in entries.values()):
            continue
        parameters[name] = field = f"link_type_{name}"
        if isinstance(source, str):
            for column in link_columns(links, source):
                links[field + column.removeprefix(source)] = by_type(name, links[column].astype(np.float64))
        else:
            links[field] = by_type(name, float(source))
    return links, parameters


def link_columns(links: pd.DataFrame, field: str) -> list[str]:
    """The columns of a link field: one, or one per direction"""
    return [column for column in (field, f"{field}_ab", f"{field}_ba") if column in links.columns]


# -- Files ------------------------------------------------------------------------------------------------------------


def read_assignment(path: Path) -> dict:
    """`assignment.yml`, with its keys and values checked"""
    assignment = yaml.safe_load(path.read_text(encoding="utf-8"))
    optional = ("walk_mode", "bike_mode")
    check_keys(assignment, path.name, ("road", "feedback"), optional)
    road, where = assignment["road"], f"{path.name}: road"
    check_keys(road, where, ROAD_REQUIRED, ROAD_OPTIONAL)
    functions = builtin_vdfs()
    if str(road["vdf"]).lower() not in functions:
        raise ValueError(f"{where}.vdf: unknown function {road['vdf']!r}; expected one of {', '.join(functions)}")
    if not isinstance(road["vdf_parameters"], dict):
        raise ValueError(f"{where}.vdf_parameters: expected a mapping, got {road['vdf_parameters']!r}")
    if road.get("toll_field"):
        check_positive(road.get("value_of_time"), f"{where}.value_of_time")
    for link_type, entry in (road.get("link_types") or {}).items():
        at = f"{where}.link_types.{link_type}"
        check_keys(entry or {}, at, (), ("capacity", "speed", *road["vdf_parameters"]))
        for key, factor in (entry or {}).items():
            if key in ("capacity", "speed"):
                check_positive(factor, f"{at}.{key}")

    feedback, where = assignment["feedback"], f"{path.name}: feedback"
    check_keys(feedback, where, FEEDBACK, ("last_iteration_only",))
    if not isinstance(last_only := feedback.get("last_iteration_only", False), bool):
        raise ValueError(f"{where}.last_iteration_only: expected true or false, got {last_only!r}")
    iterations = feedback["max_iterations"]
    if not (isinstance(iterations, int) and iterations >= 1):
        raise ValueError(f"{where}.max_iterations: expected an integer of at least 1, got {iterations!r}")
    for key in ("skim_change", "demand_change"):
        check_positive(feedback[key], f"{where}.{key}")
    return assignment


def check_capacity_factors(factors: dict, settings) -> None:
    """Raise unless `road.capacity_factors` gives a positive factor for every period of the settings"""
    where = "assignment.yml: road.capacity_factors"
    if not isinstance(factors, dict):
        raise ValueError(f"{where}: expected a factor for each period, got {factors!r}")
    names = [period.name for period in settings.periods]
    if missing := [name for name in names if name not in factors]:
        raise ValueError(f"{where}: no factor for the periods {missing}")
    if unknown := [name for name in factors if name not in names]:
        raise ValueError(f"{where}: periods that the settings don't have: {unknown}")
    for name, factor in factors.items():
        check_positive(factor, f"{where}.{name}")


def check_positive(value: object, where: str) -> None:
    if not (isinstance(value, int | float) and value > 0):
        raise ValueError(f"{where}: expected a positive number, got {value!r}")


def check_keys(section: dict, where: str, required: tuple[str, ...], optional: tuple[str, ...] = ()) -> None:
    if unknown := [key for key in section if key not in required + optional]:
        raise ValueError(f"{where}: unknown keys {unknown}")
    if missing := [key for key in required if key not in section]:
        raise ValueError(f"{where}: missing keys {missing}")


@contextmanager
def timed(step: str):
    """Log the time that a step takes"""
    start = time.perf_counter()
    yield
    logger.info("%s: %.2f s", step, time.perf_counter() - start)
