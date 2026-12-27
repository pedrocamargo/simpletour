"""Running SimpleTour in an AequilibraE project: skims, vehicles, assignment, feedback, calibration and elasticities.

`run/__init__.py` imports `demand_model`, `calibrate` and `elasticities`, `parameters.yml` lists them under `run`, and
`assignment.yml`, next to the settings file, holds the assignments, the vehicles and the stopping rules of the feedback
loop (read and checked by `config.py`). The other modules are

- `simpletour_api.py`: the only one that imports SimpleTour;
- `road.py` and `turns.py`: the road graph, its turns, the assignments and their skims;
- `outputs.py`: what a run writes and reads back;
- `population.py`: the synthetic population, made at the start of a run;
- `vehicles.py`: external trips and commercial vehicles, made in every run;
- `transit.py`: skims and passengers of public transport, from the timetable in the project's transit database;
- `cycling.py`: the routes that cyclists choose, by their slopes, traffic, paths and turns.

A run reads the parameters in `demand_model/` and the tables in `inputs/`, and changes neither. It writes, in the folder
of the project or of its active scenario:

- `demand_results/`: the synthetic population (`households.parquet` and `persons.parquet`); tours, trips, choices and
  their summary (`trips_iter<nn>.parquet`); the shadow prices (`shadow_prices_iter<nn>.npz`); and `convergence.csv`,
  with a row for each iteration;
- `matrices/`: every matrix, in OMX: `demand_<period>_iter<nn>`, the averaged road skims after the iteration,
  `skims_road_<period>_iter<nn>`, and those that don't change in a run, `skims_transit_<transit period>` and
  `skims_walk_bike`;
- the results database: `traffic_<period>_iter<nn>` and, of the last iteration, `walk_<period>_iter<nn>`,
  `bike_<period>_iter<nn>`, `transit_<period>_iter<nn>` and `transit_stops_<period>_iter<nn>`;
- `path_files/bike_<period>_iter<nn>/`: the routes that cyclists choose among, with `cycling.py`.

`<nn>` is the iteration of the feedback loop, from 01. Every iteration is kept, or only the last one with
`feedback.last_iteration_only`.

Every matrix, demand and skims alike, is over `model.centroid_ids`: the zones, then the other centroids (stations,
traffic generators, external stations). Paths are relative to the folder of the project, or of its active scenario, and
those in `assignment.yml` to its folder.
"""

from __future__ import annotations

import logging
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
from aequilibrae.project.project import Project

from . import transit
from .config import check_capacity_factors, read_assignment
from .cycling import CyclingNetwork
from .outputs import (
    RESULTS,
    SHADOW_PRICES,
    RoadAverage,
    check_periods,
    iteration_suffix,
    last_iteration,  # noqa: F401, scripts import it from here
    load_run,
    over_centroids,
    read_skims,
    remove_iterations,
    save_fixed_skims,
    save_matrices,
    save_results,
    save_road_skims,
    timed,
)
from .population import synthesise_population
from .road import RoadNetwork
from .simpletour_api import LOG_NAME, TRANSIT_FIELDS, Model
from .vehicles import OtherVehicles

OWN_MATRICES = ("car_passenger", "walk", "bike")  # kinds of mode whose trips are only in the trip list

logger = logging.getLogger(LOG_NAME)


# -- The functions that parameters.yml lists --------------------------------------------------------------------------


def demand_model(
    project: Project,
    settings_path: str | Path,
    year: str | int | None = None,
    warm_start: str | Path | None = None,
    coefficients: str | Path | None = None,
    threads: int | None = None,
) -> Model:
    """Run the model: synthetic population, skims, demand of residents, other vehicles and assignments, with feedback

    Parameters
    ----------
    project
        The open project; AequilibraE passes it.
    settings_path
        The model's settings file, with `assignment.yml` next to it, and `population.yml` if the run makes the
        population. A scenario without one simulates the population that its settings name.
    year
        Year of the records in the results database.
    warm_start
        Folder of the project or scenario whose last run gives the road skims and shadow prices that this run starts
        from: `.` for its own, and typically `../..`, the base, for a scenario. Free-flow times by default.
    coefficients
        Folder of the project or scenario with coefficient files to use in place of those of the settings.
    threads
        In place of those of the settings.

    Returns
    -------
    Model
        With the tours, trips and averaged skims of the last iteration.
    """
    folder = project.project_base_path
    files = (folder / settings_path).parent
    assignment = read_assignment(files / "assignment.yml")
    population = Path(settings_path).with_name("population.yml")
    if (folder / population).exists():
        with timed("synthetic population"):
            synthesise_population(project, population)
    model = Model(folder / settings_path, None if coefficients is None else folder / coefficients, threads)
    check_periods(project, model)
    check_capacity_factors(assignment["road"], [period.name for period in model.periods])
    vehicles = assignment.get("vehicles") or {}
    road = RoadNetwork(
        project, assignment["road"], model.centroid_ids, vehicles.get("classes"), model.resident_road_classes
    )
    public_transport, cycling = None, None
    if model.has_transit and "service" in (assignment.get("transit") or {}):
        public_transport = transit.TransitNetwork(project, assignment["transit"], model.skim_ids)
    if assignment.get("bike_routes"):
        cycling = CyclingNetwork(project, files / assignment["bike_routes"], assignment["bike_mode"], model.zone_ids)
    barrier = barrier_minutes(model, assignment.get("barrier"))
    with timed("initial skims"):
        free_flow = set_initial_skims(model, road, public_transport, assignment, files, barrier)
    if warm_start:
        load_run(model, folder / warm_start, barrier, warm_start=True)
    remove_iterations(project, folder / RESULTS)
    (folder / RESULTS).mkdir(exist_ok=True)
    others = OtherVehicles(model, vehicles, files, free_flow["time"])
    label = {"scenario": project.scenario.name, "year": None if year is None else str(year)}
    label["procedure_id"] = uuid4().hex  # shared by all that this run writes
    history = run_feedback(project, model, road, others, barrier, assignment["feedback"], label)
    with timed("other modes"):
        assign_other_modes(
            project, model, road, public_transport, cycling, assignment, label, iteration_suffix(len(history))
        )
    with timed("transit, walk and bike skims"):
        save_fixed_skims(project, model, barrier, label["procedure_id"])
    return model


def calibrate(
    project: Project, settings_path: str | Path, targets_path: str | Path, output_path: str | Path, max_iterations: int
) -> pd.DataFrame:
    """Calibrate on the skims of the last run, and write the calibrated coefficients and `calibration_report.csv`

    Returns the report: each target with the model values before and after.
    """
    folder = project.project_base_path
    model = last_run(folder, settings_path)
    if (folder / output_path).resolve() == model.coefficients_folder:
        raise ValueError(f"output_path: {output_path} is the coefficients folder of the model; write to another")
    report = model.calibrate(folder / targets_path, max_iterations=max_iterations)
    model.write_coefficients(folder / output_path)
    report.to_csv(folder / output_path / "calibration_report.csv", index=False)
    return report


def elasticities(
    project: Project, settings_path: str | Path, output_path: str | Path, long_term: bool = False
) -> pd.DataFrame:
    """Elasticities of the demand to car times and costs, transit times and fares, on the skims of the last run"""
    folder = project.project_base_path
    model = last_run(folder, settings_path)
    model.run()  # the choices on those skims, which the tests change one input at a time
    table = model.elasticities(long_term=long_term)
    (folder / output_path).parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(folder / output_path, index=False)
    return table


def last_run(
    folder: str | Path,
    settings_path: str | Path = "demand_model/settings.yml",
    coefficients: str | Path | None = None,
    threads: int | None = None,
) -> Model:
    """The model of a settings file, with the skims and shadow prices of the last run of its project or scenario"""
    folder = Path(folder)
    model = Model(folder / settings_path, None if coefficients is None else folder / coefficients, threads)
    assignment = read_assignment((folder / settings_path).parent / "assignment.yml")
    load_run(model, folder, barrier_minutes(model, assignment.get("barrier")))
    return model


# -- Skims before the first assignment --------------------------------------------------------------------------------


def set_initial_skims(
    model: Model,
    road: RoadNetwork,
    public_transport: transit.TransitNetwork | None,
    assignment: dict,
    folder: Path,
    barrier: np.ndarray | float,
) -> dict[str, np.ndarray]:
    """Free-flow road skims in every period, the transit skims, and the walk and bike distances

    Returns the free-flow road skims, without the barrier.
    """
    free_flow = road.free_flow_skims()
    for period in model.periods:
        model.set_road(period.name, free_flow | {"time": free_flow["time"] + barrier})

    if model.has_transit:  # once: transit has no crowding
        files = (assignment.get("transit") or {}).get("skims") or {}
        if public_transport is None and not files:
            raise ValueError("assignment.yml: transit: the model has transit modes, and neither service nor skims")
        for name in model.transit_periods if public_transport else files:
            if public_transport:
                skims = {
                    core: over_centroids(model, values, public_transport.ids, 0.0)
                    for core, values in public_transport.skims(name).items()
                }
            else:
                values = read_skims(folder / files[name], model.skim_ids, TRANSIT_FIELDS)
                skims = {
                    core: over_centroids(model, value, model.skim_ids, 0.0)
                    for core, value in zip(TRANSIT_FIELDS, values, strict=True)
                }
            skims["ivt"] = skims["ivt"] + np.where(skims["boardings"] > 0, barrier, 0.0)
            model.set_transit(name, skims)

    # Shortest distances between zones on the walk and bike graphs, or the free-flow road distances without a mode
    zones = len(model.zone_ids)
    distances = {}
    for name in ("walk", "bike"):
        mode = assignment.get(f"{name}_mode")
        km = np.full_like(free_flow["distance"], np.inf)  # over centroid_ids, of which only the zone pairs are used
        km[:zones, :zones] = (
            free_flow["distance"][:zones, :zones] if mode is None else road.distances(mode, model.zone_ids)
        )
        distances[f"{name}_distance"] = km
    model.set_active(**distances)
    return free_flow


def barrier_minutes(model: Model, barrier: dict | None) -> np.ndarray | float:
    """Minutes that the demand model adds to the car and transit times between the two `sides` of a `column` of the land
    use, over the centroids: how much farther the other side of a river feels than its travel time. Zones with neither
    value, and centroids that aren't zones, have no barrier. The assignments and the skim files don't have them."""
    if not barrier:
        return 0.0
    side = np.zeros(len(model.centroid_ids))
    side[: len(model.zone_ids)] = model.landuse.loc[model.zone_ids, barrier["column"]]
    one, other = (side == value for value in barrier["sides"])
    return barrier["minutes"] * (np.outer(one, other) | np.outer(other, one))


# -- The feedback loop ------------------------------------------------------------------------------------------------


def run_feedback(
    project: Project,
    model: Model,
    road: RoadNetwork,
    others: OtherVehicles,
    barrier: np.ndarray | float,
    feedback: dict,
    label: dict,
) -> pd.DataFrame:
    """Run the demand model and the assignment in turn until they converge, averaging the road skims (MSA)

    Each iteration makes the residents' trips, and distributes the commercial vehicles on the road times so far.
    `feedback` is the section of that name in `assignment.yml`. The loop stops from the second iteration on, once the
    demand-weighted change of the car times is below `skim_change` and the change of car demand (the sum of
    |D_k - D_{k-1}| over the OD pairs and periods, as a share of the sum of D_{k-1}) is below `demand_change`, or after
    `max_iterations`.

    Each iteration saves its assignments and writes its demand, shadow prices and road skims, with `_iter<nn>` in their
    names. With `last_iteration_only`, the assignments of the previous iteration are deleted as the new ones are saved,
    and only the rest of the last iteration is written.

    Returns the convergence measures of each iteration, which `convergence.csv` has too.
    """
    car = {}  # car demand of each period in the previous iteration
    previous = None  # total car trips of the previous iteration
    history = []
    average = RoadAverage(model)
    last_only = feedback.get("last_iteration_only", False)
    for iteration in range(1, feedback["max_iterations"] + 1):
        suffix = iteration_suffix(iteration)
        with timed("demand"):
            model.run()
        skim_change = total = moved = 0.0
        vehicles = []
        for i, period in enumerate(model.periods):
            cars = model.vehicle_trips(period.name)
            classes = {**cars, **others.trips(i)}
            with timed(f"assignment {period.name}"):
                skims = road.assign(period, classes)
            name, when = f"traffic_{period.name}", f"{period.name}, {model.clock(i)}"
            save_results(
                project, name + suffix, road.link_flows[period.name], "links", label, "traffic assignment",
                f"Vehicles by class and congested times, {when}, iteration {iteration}",
            )  # fmt: skip
            if last_only and iteration > 1:
                project.results.delete_result(name + iteration_suffix(iteration - 1))
            demand = sum(cars.values())
            average.add(period.name, skims, 1 / iteration)
            change = model.set_road(
                period.name, skims | {"time": skims["time"] + barrier}, weight=1 / iteration, demand=demand
            )
            skim_change = max(skim_change, change)
            vehicles.append(classes)
            demand = demand.astype(np.float32)  # half the memory, and exact for trip counts
            total += float(demand.sum(dtype=np.float64))
            if period.name in car:
                moved += float(np.abs(demand - car[period.name]).sum(dtype=np.float64))
            car[period.name] = demand
        if not last_only:
            with timed("demand results"):
                write_iteration(project, model, average, vehicles, barrier, label, suffix)
        demand_change = np.nan if previous is None else moved / max(previous, 1.0)
        history.append(
            {"iteration": iteration, "car_trips": total, "skim_change": skim_change, "demand_change": demand_change}
        )
        pd.DataFrame(history).to_csv(project.project_base_path / RESULTS / "convergence.csv", index=False)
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
            write_iteration(project, model, average, vehicles, barrier, label, suffix)
    return pd.DataFrame(history)


def write_iteration(
    project: Project,
    model: Model,
    average: RoadAverage,
    vehicles: list[dict[str, np.ndarray]],
    barrier: np.ndarray | float,
    label: dict,
    suffix: str,
) -> None:
    """Tours, trips, choices and shadow prices of the model's last run, the demand matrices of each period with its
    vehicles, and the road skims, with those of the run's traffic averaged in"""
    folder = project.project_base_path / RESULTS
    model.write_outputs(folder, suffix=suffix)
    model.save_state(folder / f"{SHADOW_PRICES}{suffix}.npz")
    save_road_skims(project, model, average, suffix, barrier, label["procedure_id"])
    for i, period in enumerate(model.periods):
        save_matrices(
            project, f"demand_{period.name}{suffix}.omx", model.centroid_ids, {**vehicles[i], **persons(model, i)},
            "demand model", f"Trips of a weekday, {period.name}, {model.clock(i)}: vehicles "
            f"({', '.join(vehicles[i])}) and persons (the others)", label["procedure_id"],
        )  # fmt: skip


def persons(model: Model, period: int) -> dict[str, np.ndarray]:
    """Person trips of a period between centroids by the modes that are not cars' drivers"""
    trips = model.trips
    trips = trips[trips.period == model.periods[period].name]
    at = pd.Index(model.centroid_ids)
    out = {}
    for kind in OWN_MATRICES:
        for name in model.mode_names(kind):
            chosen = trips[trips["mode"] == name]
            out[name] = np.zeros((len(model.centroid_ids),) * 2)
            np.add.at(out[name], (at.get_indexer(chosen.origin_id), at.get_indexer(chosen.destination_id)), 1.0)
    if model.has_transit:
        out["transit"] = model.transit_trips(model.periods[period].name)
    return out


# -- The other modes of the last iteration ----------------------------------------------------------------------------


def assign_other_modes(
    project: Project,
    model: Model,
    road: RoadNetwork,
    public_transport: transit.TransitNetwork | None,
    cycling: CyclingNetwork | None,
    assignment: dict,
    label: dict,
    suffix: str,
) -> None:
    """Assign the pedestrians, cyclists and passengers of the last iteration, and save the results

    Pedestrians take the shortest paths, and so do cyclists without `bike_routes` in `assignment.yml`; a mode without
    its `walk_mode` or `bike_mode` is not assigned. Passengers are assigned to the `transit.service` of
    `assignment.yml`, if it has one. Trips within a zone are in the matrices but not in the assignments.
    """
    zones = len(model.zone_ids)
    if cycling:
        names = [period.name for period in model.periods]
        traffic = sum(
            road.link_flows[name][[f"{vehicle}_tot" for vehicle in road.classes]].sum(axis=1) for name in names
        )
        cycling.set_traffic(traffic)
        km = np.asarray(model.active_skims()[1], np.float64)
        bicycles = cycling.assign(bicycle_trips(model), km, names)
    if public_transport:
        position = pd.Index(model.centroid_ids).get_indexer(public_transport.ids)
    for i, period in enumerate(model.periods):
        people, when = persons(model, i), f"{period.name}, {model.clock(i)}"
        for kind, what in (("walk", "Walking"), ("bike", "Bicycle")):
            trips = [people[mode.name] for mode in model.modes if mode.kind == kind]
            if not trips or not assignment.get(f"{kind}_mode"):
                continue
            table, sets = f"{kind}_{period.name}{suffix}", None
            if kind == "bike" and cycling:
                flows, sets = bicycles[period.name], cycling.choice_sets(period.name)
                procedure, how = "route choice", "over the routes that cyclists choose"
            else:
                flows = road.shortest_paths(
                    kind, assignment[f"{kind}_mode"], sum(trips)[:zones, :zones], model.zone_ids
                )
                procedure, how = "all-or-nothing assignment", "on the shortest paths"
            save_results(project, table, flows, "links", label, procedure, f"{what} trips {how}, {when}", sets)
        if public_transport:
            trips = people["transit"][np.ix_(position, position)]
            segments, stops = public_transport.assign(period.transit_period, trips)
            save_results(
                project, f"transit_{period.name}{suffix}", segments, "route_links", label, "transit assignment",
                f"Passengers between stops by route, {when}",
            )  # fmt: skip
            save_results(
                project, f"transit_stops_{period.name}{suffix}", stops, "stops", label, "transit assignment",
                f"Passengers boarding and alighting at stops, {when}",
            )  # fmt: skip


def bicycle_trips(model: Model) -> pd.DataFrame:
    """The bicycle trips among those of a run, as `CyclingNetwork.assign` takes them. The legs of a work tour that end
    at work or at home (-1) are commuting."""
    trips = model.trips
    trips = trips[trips["mode"].isin(model.mode_names("bike"))]
    commute = (trips.purpose == "work") & trips.dest_purpose.isin(["work", "home"])
    zones = pd.Index(model.zone_ids)  # bicycle trips are all between zones
    return pd.DataFrame(
        {
            "origin": zones.get_indexer(trips.origin_id),
            "destination": zones.get_indexer(trips.destination_id),
            "period": trips.period.cat.codes.to_numpy(),
            "commute": commute.to_numpy(),
        }
    )
