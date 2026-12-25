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
    """int8 (columns, 4): the assignment class of the up to four trips of a tour of each mode, by the mode's column

    The two parts of each leg, out and back: with t the mode's class and a its access class, (t, t, t, t) for the kinds
    without station access, (a, t, t, a) for those that park and (0, t, t, 0) for kiss-and-ride, whose trips between
    home and the station are those of a driver whom the model doesn't simulate.
    """
    classes = np.zeros((table.column.max(initial=-1) + 1, 4), np.int8)
    for m, kind in enumerate(table.kind.tolist()):
        trip, access = table.assignment[m], table.access_assignment[m]
        if not table.stations[m]:
            access = trip
        elif kind == _KISS_AND_RIDE:
            access = 0
        classes[table.column[m]] = access, trip, trip, access
    return classes


def build(ctx: ModelContext) -> Trips:
    """Build the trips of `ctx.tours`, store them in `ctx.trips` and return them

    A leg is one trip, or two through its stop or station, whose trips start or end at the station's centroid. Trips
    are in tour order, then travel order; `trip_id` numbers them from 1 within the tour. A trip to a station has the
    `dest_purpose` of the end of its leg (the tour purpose outbound, -1 on the return).
    """
    tours = ctx.tours
    station_centroid = np.append(ctx.stations.index, np.int32(-1))  # by station index; -1 for none
    classes = _mode_classes(ctx.settings.mode_table)
    threads = _rng.get_num_threads()
    # Over chunks of tours, as numpy releases the GIL: several times faster than all at once on one core
    edges = np.linspace(0, len(tours), 4 * threads + 1, dtype=np.int64)
    with ThreadPoolExecutor(threads) as pool:
        parts = pool.map(
            lambda i, j: _of_tours(tours.take(slice(i, j)), i, station_centroid, classes), edges[:-1], edges[1:]
        )
        chunks = list(parts)
        columns = pool.map(lambda f: np.concatenate([getattr(chunk, f.name) for chunk in chunks]), fields(Trips))
        ctx.trips = Trips(*columns)
    return ctx.trips


# Trips of consecutive tours, the first of which is tour `first_tour`
def _of_tours(tours: Tours, first_tour: int, station_centroid: np.ndarray, classes: np.ndarray) -> Trips:
    n = len(tours)
    # The centroid between the ends of each leg, its station or its stop; -1 if it is direct
    out = np.where(tours.out_station >= 0, station_centroid[tours.out_station], tours.stop_out_zone)
    ret = np.where(tours.ret_station >= 0, station_centroid[tours.ret_station], tours.stop_ret_zone)
    # The four possible trips of every tour, (tours, 4); the second part of a direct leg is unused
    used = np.column_stack([np.ones(n, bool), out >= 0, np.ones(n, bool), ret >= 0])
    tour = np.repeat(np.arange(n, dtype=np.int32), used.sum(axis=1))

    def pick(first_out: np.ndarray, then_out: np.ndarray, first_ret: np.ndarray, then_ret: np.ndarray) -> np.ndarray:
        return np.column_stack([first_out, then_out, first_ret, then_ret])[used]

    return Trips(
        trip_id=tours.tour_id[tour] * 10 + used.cumsum(axis=1, dtype=np.int8)[used],
        tour_index=tour + np.int32(first_tour),
        leg=np.broadcast_to(np.array([0, 0, 1, 1], np.int8), used.shape)[used],
        origin=pick(tours.origin, out, tours.destination, ret),
        destination=pick(
            np.where(out >= 0, out, tours.destination),
            tours.destination,
            np.where(ret >= 0, ret, tours.origin),
            tours.origin,
        ),
        period=pick(tours.out_period, tours.out_period, tours.ret_period, tours.ret_period),
        hour=pick(tours.out_hour, tours.out_hour, tours.ret_hour, tours.ret_hour),
        mode=tours.mode[tour],
        purpose=tours.purpose[tour],
        dest_purpose=pick(
            np.where(tours.stop_out_purpose >= 0, tours.stop_out_purpose, tours.purpose),
            tours.purpose,
            tours.stop_ret_purpose,  # -1, home, without a stop
            np.full(n, -1, np.int8),
        ),
        assign_class=classes[tours.mode][used],
    )


def demand(ctx: ModelContext, period: int, classes: Sequence[str] | None = None) -> dict[str, np.ndarray]:
    """float64 (N, N) trips of a period index over the centroids, by assignment class: those of `classes`, or all

    A class counts its trips and, for each kiss-and-ride mode whose access class it is, the two trips of the driver of
    each leg: the passenger's trip between home and the station, and its reverse. In a model with VoT bands, a class
    that car_driver feeds comes once per band, `<class>_vot1` onwards, with the trips of the travellers of each band.
    """
    table, trips = ctx.settings.mode_table, ctx.trips
    names = table.classes if classes is None else tuple(classes)
    ids = [_index(table.classes, name, "assignment class") + 1 for name in names]
    n = len(ctx.centroid_ids)
    now = np.flatnonzero(trips.period == period)
    origin, destination, assign_class = trips.origin[now], trips.destination[now], trips.assign_class[now]
    # The class of the kiss-and-ride driver of each trip's mode, 0 for the other modes
    driver = np.zeros(table.column.max(initial=-1) + 1, np.int8)
    dropped = table.kind == _KISS_AND_RIDE
    driver[table.column[dropped]] = table.access_assignment[dropped]
    driver_class = driver[trips.mode[now]]
    driven = np.flatnonzero(driver_class)
    # Of those, the trips between home and the station: towards the station (a centroid after the zones) on the way out,
    # from it on the way back
    driven = driven[(trips.leg[now[driven]] == 0) == (destination[driven] >= len(ctx.landuse.zone_ids))]
    driver_class = driver_class[driven]
    # With VoT bands, the classes that car_driver feeds by the band of each trip's traveller
    by_band, band = set(), np.empty(0, np.int8)
    if ctx.bands > 1:
        by_band = set(table.assignment[table.kind == _CAR_DRIVER].tolist())
        band = ctx.population.income_band[ctx.tours.household_index[trips.tour_index[now]]]

    def add(matrix: np.ndarray, rows: np.ndarray, columns: np.ndarray) -> None:
        np.add.at(matrix.reshape(-1), rows.astype(np.intp) * n + columns, 1.0)

    matrices = {}
    for name, class_id in zip(names, ids, strict=True):
        own = assign_class == class_id
        drives = driven[driver_class == class_id]  # there and back
        parts = {name: (own, drives)}
        if class_id in by_band:
            parts = {f"{name}_vot{b + 1}": (own & (band == b), drives[band[drives] == b]) for b in range(ctx.bands)}
        for key, (rows, driver_rows) in parts.items():
            matrix = matrices[key] = np.zeros((n, n))
            add(matrix, origin[rows], destination[rows])
            add(matrix, origin[driver_rows], destination[driver_rows])
            add(matrix, destination[driver_rows], origin[driver_rows])
    return matrices
