"""Trips of the tours, and the demand they put on each period's assignment."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import fields

import numpy as np

from simpletour import terms
from simpletour._engine import _rng
from simpletour.context import ModelContext
from simpletour.data.containers import Tours, Trips

_NONE, _CAR, _TRANSIT = terms.NOT_ASSIGNED, terms.CAR_CLASS, terms.TRANSIT_CLASS
# Assignment class, by tour mode, of the up to four trips of a tour: the two parts of each leg, out and back
_CLASSES = np.array(
    [
        {
            "car_driver": (_CAR, _CAR, _CAR, _CAR),
            "car_passenger": (_NONE, _NONE, _NONE, _NONE),
            "walk_transit": (_TRANSIT, _TRANSIT, _TRANSIT, _TRANSIT),
            "pnr": (_CAR, _TRANSIT, _TRANSIT, _CAR),
            "knr": (_NONE, _TRANSIT, _TRANSIT, _NONE),
            "walk": (_NONE, _NONE, _NONE, _NONE),
            "bike": (_NONE, _NONE, _NONE, _NONE),
        }[mode]
        for mode in terms.MODES
    ],
    np.int8,
)


def build(ctx: ModelContext) -> Trips:
    """Build the trips of `ctx.tours`, store them in `ctx.trips` and return them

    A leg is one trip, or two through its stop, park-and-ride lot or kiss-and-ride station. Trips are in tour order,
    then travel order; `trip_id` numbers them from 1 within the tour. A trip to a lot or station has the
    `dest_purpose` of the end of its leg (the tour purpose outbound, -1 on the return).
    """
    tours = ctx.tours
    n_zones, threads = len(ctx.landuse.zone_ids), _rng.get_num_threads()
    # Over chunks of tours, as numpy releases the GIL: several times faster than all at once on one core
    edges = np.linspace(0, len(tours), 4 * threads + 1, dtype=np.int64)
    with ThreadPoolExecutor(threads) as pool:
        chunks = list(pool.map(lambda i, j: _of_tours(tours.take(slice(i, j)), i, n_zones), edges[:-1], edges[1:]))
        columns = pool.map(lambda f: np.concatenate([getattr(chunk, f.name) for chunk in chunks]), fields(Trips))
        ctx.trips = Trips(*columns)
    return ctx.trips


# Trips of consecutive tours, the first of which is tour `first_tour`
def _of_tours(tours: Tours, first_tour: int, n_zones: int) -> Trips:
    n = len(tours)
    pnr, knr = tours.mode == terms.PNR, tours.mode == terms.KNR

    def via(stop: np.ndarray, knr_station: np.ndarray) -> np.ndarray:
        # The centroid between the ends of a leg, -1 if it is direct
        station = np.where(pnr, tours.pnr_lot, knr_station)
        return np.where(pnr | knr, n_zones + station, stop)

    out = via(tours.stop_out_zone, tours.knr_out_station)
    ret = via(tours.stop_ret_zone, tours.knr_ret_station)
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
        assign_class=_CLASSES[tours.mode][used],
    )


def demand(ctx: ModelContext, period: int, transit: bool = True) -> dict[str, np.ndarray]:
    """Demand of one period from `ctx.trips`

    Parameters
    ----------
    ctx : ModelContext
    period : int
        Demand period index.
    transit : bool
        False to build the car matrix only.

    Returns
    -------
    dict of str to np.ndarray
        float64 (N, N) over zones then stations. "car": vehicle trips, including the two trips (home to station and
        back) of the unsimulated driver of each kiss-and-ride leg. "transit": person trips.
    """
    trips = ctx.trips
    n = sum(ctx.skims.road_zs.shape[-2:])  # zones and stations
    now = np.flatnonzero(trips.period == period)
    origin, destination, assign_class = trips.origin[now], trips.destination[now], trips.assign_class[now]
    car = np.zeros((n, n))

    def add(matrix: np.ndarray, rows: np.ndarray, columns: np.ndarray) -> None:
        np.add.at(matrix.reshape(-1), rows.astype(np.intp) * n + columns, 1.0)

    add(car, origin[assign_class == terms.CAR_CLASS], destination[assign_class == terms.CAR_CLASS])
    # The kiss-and-ride driver goes there and back: the passenger's car trip and its reverse
    driven = (trips.mode[now] == terms.KNR) & (assign_class == terms.NOT_ASSIGNED)
    add(car, origin[driven], destination[driven])
    add(car, destination[driven], origin[driven])
    if not transit:
        return {"car": car}
    riders = np.zeros((n, n))
    add(riders, origin[assign_class == terms.TRANSIT_CLASS], destination[assign_class == terms.TRANSIT_CLASS])
    return {"car": car, "transit": riders}
