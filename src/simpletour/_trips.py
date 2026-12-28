"""Trips of the tours, and each period's trip matrices by assignment class."""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import fields

import numpy as np

from simpletour import _terms as terms
from simpletour._context import ModelContext
from simpletour._data.containers import Tours, Trips
from simpletour._data.modes import ModeTable
from simpletour._data.skims import _index
from simpletour._engine import _rng

_CAR_DRIVER, _KISS_AND_RIDE = terms.KINDS.index("car_driver"), terms.KINDS.index("kiss_and_ride")


def _mode_classes(table: ModeTable) -> np.ndarray:
    """int8 (modes, 4): the assignment class of the up to four trips of a tour of each mode of the table

    The two parts of each leg, out and back: with t the mode's class and a its access class, (t, t, t, t) for the kinds
    without station access, (a, t, t, a) for those that park and (0, t, t, 0) for kiss-and-ride, whose trips between
    home and the station are those of a driver whom the model doesn't simulate.
    """
    classes = np.zeros((len(table.names), 4), np.int8)
    for m, kind in enumerate(table.kind.tolist()):
        trip, access = table.assignment[m], table.access_assignment[m]
        if not table.stations[m]:
            access = trip
        elif kind == _KISS_AND_RIDE:
            access = 0
        classes[m] = access, trip, trip, access
    return classes


def build(ctx: ModelContext) -> Trips:
    """Build the trips of `ctx.tours`, store them in `ctx.trips` and return them

    A leg is one trip, or one more for each of its stops or for its station, whose trips start or end at the station's
    centroid. Trips are in tour order, then travel order; `trip_id` numbers them from 1 within the tour. A trip to a
    station has the `dest_purpose` of the end of its leg (the tour purpose outbound, -1 on the return).
    """
    tours = ctx.tours
    station_centroid = np.append(ctx.stations.index, np.int32(-1))  # by station index; -1 for none
    classes = _mode_classes(ctx.settings._mode_table)
    threads = _rng.get_num_threads()
    most = ctx.coefficients.stops["max_per_leg"]
    # Over chunks of tours, as numpy releases the GIL: several times faster than all at once on one core
    edges = np.linspace(0, len(tours), 4 * threads + 1, dtype=np.int64)
    with ThreadPoolExecutor(threads) as pool:
        parts = pool.map(
            lambda i, j: _of_tours(tours.take(slice(i, j)), i, station_centroid, classes, most), edges[:-1], edges[1:]
        )
        chunks = list(parts)
        columns = pool.map(lambda f: np.concatenate([getattr(chunk, f.name) for chunk in chunks]), fields(Trips))
        ctx.trips = Trips(*columns)
    return ctx.trips


# Trips of consecutive tours, the first of which is tour `first_tour`, with up to `most` stops on a leg
def _of_tours(tours: Tours, first_tour: int, station_centroid: np.ndarray, classes: np.ndarray, most: int) -> Trips:
    n, parts = len(tours), most + 1  # the possible trips of a leg
    purposes, out, ret = [], [], []
    for leg, (between, station) in enumerate(((out, tours.out_station), (ret, tours.ret_station))):
        stops = tours.stops(leg)[:most]
        purposes.append([purpose for purpose, _ in stops])
        between += [zone for _, zone in stops]
        # The centroid after the start of the leg, its station or its first stop; -1 if it is direct
        between[0] = np.where(station >= 0, station_centroid[station], between[0])
    # Every possible trip of every tour, (tours, 2 * parts); those after the centroids of a leg are unused
    used = np.column_stack([np.ones(n, bool), *(c >= 0 for c in out), np.ones(n, bool), *(c >= 0 for c in ret)])
    tour = np.repeat(np.arange(n, dtype=np.int32), used.sum(axis=1))

    def pick(*columns: np.ndarray) -> np.ndarray:  # those of the outbound trips, then those of the return
        return np.column_stack(columns)[used]

    def ends(between: list[np.ndarray], end: np.ndarray) -> list[np.ndarray]:
        return [*(np.where(c >= 0, c, end) for c in between), end]

    return Trips(
        trip_id=tours.tour_id[tour] * 10 + used.cumsum(axis=1, dtype=np.int8)[used],
        tour_index=tour + np.int32(first_tour),
        leg=np.broadcast_to(np.repeat(np.array([0, 1], np.int8), parts), used.shape)[used],
        origin=pick(tours.origin, *out, tours.destination, *ret),
        destination=pick(*ends(out, tours.destination), *ends(ret, tours.origin)),
        period=pick(*[tours.out_period] * parts, *[tours.ret_period] * parts),
        hour=pick(*[tours.out_hour] * parts, *[tours.ret_hour] * parts),
        mode=tours.mode[tour],
        purpose=tours.purpose[tour],
        dest_purpose=pick(
            *(np.where(p >= 0, p, tours.purpose) for p in purposes[0]),
            tours.purpose,
            *purposes[1],  # -1, home, after the last stop
            np.full(n, -1, np.int8),
        ),
        assignment_class=classes[tours.mode][:, np.repeat([0, 1, 2, 3], [1, most, 1, most])][used],
    )


def demand(
    ctx: ModelContext, period: int, classes: Sequence[str] | None = None, by_band: bool = False
) -> dict[str, np.ndarray]:
    """float64 (N, N) trips of a period index over the centroids, by assignment class: those of `classes`, or all

    A class counts its trips and, for each kiss-and-ride mode whose access class it is, the two trips of the driver of
    each leg: the passenger's trip between home and the station, and its reverse. With `by_band`, in a model with VoT
    bands, a class that car_driver feeds comes once per band, `<class>_vot1` onwards, with the trips of the travellers
    of each band.
    """
    table, trips = ctx.settings._mode_table, ctx.trips
    names = table.classes if classes is None else tuple(classes)
    ids = [_index(table.classes, name, "assignment class") + 1 for name in names]
    n = len(ctx.centroid_ids)
    now = np.flatnonzero(trips.period == period)
    origin, destination, assignment_class = trips.origin[now], trips.destination[now], trips.assignment_class[now]
    # The class of the kiss-and-ride driver of each trip's mode, 0 for the other modes
    driver = np.where(table.kind == _KISS_AND_RIDE, table.access_assignment, 0).astype(np.int8)
    driver_class = driver[trips.mode[now]]
    driven = np.flatnonzero(driver_class)
    # Of those, the trips between home and the station: towards the station (a centroid after the zones) on the way out,
    # from it on the way back
    driven = driven[(trips.leg[now[driven]] == 0) == (destination[driven] >= len(ctx.landuse.zone_ids))]
    driver_class = driver_class[driven]
    # With VoT bands, the classes that car_driver feeds by the band of each trip's traveller
    banded, band = set(), np.empty(0, np.int8)
    if by_band and ctx.bands > 1:
        banded = set(table.assignment[table.kind == _CAR_DRIVER].tolist())
        band = ctx.population.income_band[ctx.tours.household_index[trips.tour_index[now]]]

    def add(matrix: np.ndarray, rows: np.ndarray, columns: np.ndarray) -> None:
        np.add.at(matrix.reshape(-1), rows.astype(np.intp) * n + columns, 1.0)

    matrices = {}
    for name, class_id in zip(names, ids, strict=True):
        own = assignment_class == class_id
        drives = driven[driver_class == class_id]  # there and back
        parts = {name: (own, drives)}
        if class_id in banded:
            parts = {f"{name}_vot{b + 1}": (own & (band == b), drives[band[drives] == b]) for b in range(ctx.bands)}
        for key, (rows, driver_rows) in parts.items():
            matrix = matrices[key] = np.zeros((n, n))
            add(matrix, origin[rows], destination[rows])
            add(matrix, origin[driver_rows], destination[driver_rows])
            add(matrix, destination[driver_rows], origin[driver_rows])
    return matrices
