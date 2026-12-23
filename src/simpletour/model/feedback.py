"""The demand-supply feedback loop, with MSA on the road skims, and the outputs of a run."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, TypeVar

import numpy as np
import pandas as pd
from aequilibrae.matrix.aequilibrae_matrix import AequilibraeMatrix

from simpletour import terms
from simpletour._engine import _rng
from simpletour.data.containers import Trips
from simpletour.data.skims import SkimStore
from simpletour.model import trips
from simpletour.steps import cars, departure_mode, destination, detours, frequency, location, logsums

if TYPE_CHECKING:
    from simpletour.context import ModelContext
    from simpletour.data.settings import Settings

STEPS = (logsums, location, cars, frequency, destination, departure_mode, detours)

logger = logging.getLogger("simpletour")
T = TypeVar("T")


class Supply(Protocol):
    """Level of service over the centroids: the zones, then the stations"""

    def free_flow_road(self) -> np.ndarray: ...
    def assign_road(self, period: int, demand: np.ndarray) -> np.ndarray: ...
    def transit_skims(self, tperiod: int) -> np.ndarray | None: ...
    def active_distances(self) -> np.ndarray: ...


def run(ctx: ModelContext, supply: Supply, warm_start: str | Path | None = None) -> ModelContext:
    """Run the demand and supply loop until it converges, and write the outputs

    The loop stops from the second iteration on, once the demand-weighted change of the car times and the change of
    car demand (the sum of |D_k - D_{k-1}| over the OD pairs and periods, as a share of the sum of D_{k-1}) are both
    below their thresholds, or at `max_iterations`. Writes to the output folder the tours and trips, with their person,
    household, zone and station (trips: centroid) ids and their clock hours next to the indices; the households' cars
    and the persons' usual work and school zones; one demand matrix file per period; the link flows of each period's
    last assignment, if the supply has `link_flows(period)`; the convergence measures; and the averaged skims and shadow
    prices, which `load_state` reads.

    Parameters
    ----------
    ctx : ModelContext
        Loaded inputs; its skims are filled from `supply`.
    supply : Supply
        Road assignment and skims, transit skims and active distances.
    warm_start : str or Path, optional
        Output folder of an earlier run, whose road skims and shadow prices this one starts from.

    Returns
    -------
    ModelContext
        With the tours, trips and averaged skims of the last iteration.
    """
    settings = ctx.settings
    _rng.set_num_threads(settings.threads)
    _timed("initial skims", initial_skims, ctx, supply)
    if warm_start is not None:
        load_state(ctx, warm_start, warm_start=True)

    history = []
    car = [None] * len(settings.periods)  # float32 car demand of each period, of the previous iteration
    previous = None  # total car trips of the previous iteration
    for iteration in range(1, settings.max_iterations + 1):
        ctx.iteration = iteration
        ctx.od_terms, ctx.trips = None, Trips.empty(0)  # of the previous iteration
        for step in STEPS:
            _timed(step.__name__.rsplit(".", 1)[-1], step.run, ctx)
        _timed("trips", trips.build, ctx)
        skim_change = total = moved = 0.0
        for period in range(len(settings.periods)):
            change, demand = _assign(ctx, supply, period)
            skim_change = max(skim_change, change)
            total += float(demand.sum(dtype=np.float64))
            if car[period] is not None:
                moved += float(np.abs(demand - car[period]).sum(dtype=np.float64))
            car[period] = demand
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
        if skim_change < settings.skim_change and demand_change < settings.demand_change:
            break
        previous = total
    else:
        logger.warning(
            "not converged after %d iterations: skim change %.5f, demand change %.5f",
            settings.max_iterations,
            skim_change,
            demand_change,
        )

    _timed("outputs", _write_outputs, ctx, supply, history)
    return ctx


def load_state(ctx: ModelContext, folder: str | Path, warm_start: bool = False) -> None:
    """Give the context the skims and shadow prices that a run wrote to its output folder

    Parameters
    ----------
    ctx : ModelContext
        With the zones and periods of that run.
    folder : str or Path
        Output folder of the run.
    warm_start : bool
        False: take all that run's skims and its station candidates, to calibrate on; the stations must be the same.
        True: the context has the skims of its own supply and takes only the road skims, which depend on demand.
        Stations are matched by id, and new ones keep their free-flow skims.
    """
    folder = Path(folder)
    skims, stations = ctx.skims, ctx.stations
    saved = SkimStore.load(folder / "skims")
    with np.load(folder / "state.npz") as state:
        same_zones = np.array_equal(state["zone_id"], ctx.landuse.zone_ids)
        if not same_zones or saved.road.shape != skims.road.shape or saved.transit.shape != skims.transit.shape:
            raise ValueError(f"{folder}: its zones or periods are not those of this run")
        position = pd.Index(state["station_id"]).get_indexer(stations.station_id)  # -1: a station new to this run
        known = position >= 0
        if warm_start:
            skims.road[:] = saved.road
            skims.road_zs[..., known] = saved.road_zs[..., position[known]]
            skims.road_sz[:, :, known] = saved.road_sz[:, :, position[known]]
        elif np.array_equal(state["station_id"], stations.station_id):
            ctx.skims = saved
            stations.pnr_candidates, stations.knr_candidates = state["pnr_candidates"], state["knr_candidates"]
        else:
            raise ValueError(f"{folder}: its stations are not those of this run")
        stations.shadow_price[known] = state["lot_price"][position[known]]
        ctx.shadow_prices = {name: state[name] for name in ("work", "school") if name in state}


def _save_state(ctx: ModelContext, folder: Path) -> None:
    stations = ctx.stations
    ctx.skims.save(folder / "skims")
    arrays: dict[str, Any] = {
        "zone_id": ctx.landuse.zone_ids,
        "station_id": stations.station_id,
        "lot_price": stations.shadow_price,
        "pnr_candidates": stations.pnr_candidates,
        "knr_candidates": stations.knr_candidates,
        **ctx.shadow_prices,
    }
    np.savez(folder / "state.npz", **arrays)


def clock_hours(settings: Settings, hour: np.ndarray) -> np.ndarray:
    """Clock hours 0..23 of hour indices, which count from `day_start`"""
    return ((hour.astype(np.int16) + settings.day_start) % terms.HOURS).astype(np.int8)


def _ids(ids: np.ndarray, index: np.ndarray) -> np.ndarray:
    # The id of each index, -1 where the index is negative
    return np.where(index >= 0, np.append(ids, -1)[index], -1)


def _timed(name: str, function: Callable[..., T], *args: object, level: int = logging.INFO) -> T:
    start = time.perf_counter()
    result = function(*args)
    logger.log(level, "%s: %.2f s", name, time.perf_counter() - start)
    return result


def initial_skims(ctx: ModelContext, supply: Supply) -> None:
    """Skims of the first iteration: free-flow road times in every period, transit skims, walk and bike distances,
    and the stations that are candidates for park-and-ride and kiss-and-ride"""
    skims, stations = ctx.skims, ctx.stations
    free_flow = supply.free_flow_road()
    for period in range(len(ctx.settings.periods)):
        skims.update_road(period, free_flow, 1)
    del free_flow
    for tperiod in np.unique(skims.transit_period_of).tolist():  # once: transit has no crowding
        if (transit := supply.transit_skims(tperiod)) is not None:
            skims.update_transit(tperiod, transit, 1)
            del transit
    skims.set_active(supply.active_distances())
    # fixed for the scenario, from the free-flow times
    if len(stations.station_id):
        stations.set_candidates(skims.road_zs[0, 0], ctx.settings.pnr_candidates, ctx.settings.knr_candidates)


def _assign(ctx: ModelContext, supply: Supply, period: int) -> tuple[float, np.ndarray]:
    # one period's demand and new skims at a time, both released on return
    name, k = ctx.settings.periods[period].name, ctx.iteration
    demand = _timed(f"demand {name}", trips.demand, ctx, period, False, level=logging.DEBUG)["car"]
    new = _timed(f"assignment {name}", supply.assign_road, period, demand)
    change = _timed(f"skim averaging {name}", ctx.skims.update_road, period, new, k, demand, level=logging.DEBUG)
    return change, demand.astype(np.float32)


def _write_outputs(ctx: ModelContext, supply: Supply, history: list[dict]) -> None:
    tour, trip, stations = ctx.tours, ctx.trips, ctx.stations
    folder = ctx.settings.output_folder
    folder.mkdir(parents=True, exist_ok=True)
    population, zone_ids = ctx.population, ctx.landuse.zone_ids
    centroid_ids = np.concatenate([zone_ids, stations.node_id])
    tour.to_parquet(
        folder / "tours.parquet",
        person_id=population.person_id[tour.person_index],
        household_id=population.household_id[tour.household_index],
        origin_id=zone_ids[tour.origin],
        destination_id=zone_ids[tour.destination],
        stop_out_zone_id=_ids(zone_ids, tour.stop_out_zone),
        stop_ret_zone_id=_ids(zone_ids, tour.stop_ret_zone),
        pnr_lot_id=_ids(stations.station_id, tour.pnr_lot),
        knr_out_station_id=_ids(stations.station_id, tour.knr_out_station),
        knr_ret_station_id=_ids(stations.station_id, tour.knr_ret_station),
        out_clock_hour=clock_hours(ctx.settings, tour.out_hour),
        ret_clock_hour=clock_hours(ctx.settings, tour.ret_hour),
    )
    trip.to_parquet(
        folder / "trips.parquet",
        person_id=population.person_id[tour.person_index[trip.tour_index]],
        household_id=population.household_id[tour.household_index[trip.tour_index]],
        origin_id=centroid_ids[trip.origin],
        destination_id=centroid_ids[trip.destination],
        clock_hour=clock_hours(ctx.settings, trip.hour),
    )
    households = {"household_id": population.household_id, "cars": ctx.cars, "segment": ctx.segment}
    pd.DataFrame(households).to_parquet(folder / "household_choices.parquet", index=False)
    persons = {
        "person_id": population.person_id,
        "work_zone_id": _ids(zone_ids, ctx.work_zone),
        "school_zone_id": _ids(zone_ids, ctx.school_zone),
        "works_from_home": ctx.work_zone == location.HOME,
    }
    pd.DataFrame(persons).to_parquet(folder / "person_choices.parquet", index=False)
    link_flows = getattr(supply, "link_flows", None)  # not part of the protocol: the AequilibraE supply has them
    for period, info in enumerate(ctx.settings.periods):
        matrix = AequilibraeMatrix(index=centroid_ids)
        for name, values in trips.demand(ctx, period).items():
            matrix[name] = values
        matrix.save_as_omx(folder / f"demand_{info.name}.omx", mode="w")
        if link_flows is not None:
            link_flows(period).to_parquet(folder / f"link_flows_{info.name}.parquet")
    pd.DataFrame(history).to_csv(folder / "convergence.csv", index=False)
    _save_state(ctx, folder)
