import dataclasses

import numpy as np
import pytest
import yaml
from region import BIKE, CAR_DRIVER, CAR_PASSENGER, KNR, PNR, WALK, WALK_TRANSIT
from test_modes import MEDIUM_CITY, table_of

from simpletour import _terms as terms
from simpletour import _trips as trips
from simpletour._data.containers import Tours

CAR, TRANSIT, NONE = 1, 2, 0  # the ids of the region's assignment classes, 0 not assigned
# One tour of each kind: mode, origin, destination, outbound stop (purpose, zone), return stop
TOURS = (
    (CAR_DRIVER, 1, 2, None, None),
    (WALK_TRANSIT, 3, 4, (3, 5), None),
    (CAR_PASSENGER, 6, 7, None, (2, 8)),
    (BIKE, 9, 10, (4, 11), (5, 12)),
    (PNR, 13, 14, None, None),
    (KNR, 15, 16, None, None),
    (WALK, 17, 18, None, None),
)
OUT_PERIOD, RET_PERIOD = np.array([1, 1, 2, 2, 3, 3, 4]), np.array([5, 5, 6, 6, 5, 7, 4])
LOT, OUT_STATION, RET_STATION = 1, 2, 3


def tours_of_each_kind(ctx) -> Tours:
    tours = Tours.empty(len(TOURS))
    for i, (mode, origin, destination, out_stop, ret_stop) in enumerate(TOURS):
        tours.mode[i], tours.origin[i], tours.destination[i] = mode, origin, destination
        if out_stop:
            tours.stop_out_purpose[i], tours.stop_out_zone[i] = out_stop
        if ret_stop:
            tours.stop_ret_purpose[i], tours.stop_ret_zone[i] = ret_stop
    tours.tour_id[:] = 100_000 + 11 * np.arange(len(TOURS))
    tours.purpose[:] = np.arange(len(TOURS)) % 6
    tours.out_period[:], tours.ret_period[:] = OUT_PERIOD, RET_PERIOD
    first_hour = np.searchsorted(ctx.settings._hour_period, np.arange(len(ctx.settings.periods)))
    tours.out_hour[:], tours.ret_hour[:] = first_hour[OUT_PERIOD], first_hour[RET_PERIOD]
    tours.out_station[4] = tours.ret_station[4] = LOT
    tours.out_station[5], tours.ret_station[5] = OUT_STATION, RET_STATION
    ctx.tours = tours
    return tours


def test_trips_of_every_kind_of_tour(ctx):
    tours = tours_of_each_kind(ctx)
    got = trips.build(ctx)
    assert got is ctx.trips
    z = len(ctx.landuse.zone_ids)
    lot, out_station, ret_station = z + LOT, z + OUT_STATION, z + RET_STATION
    # tour, leg, origin, destination, assignment class, purpose at the destination
    expected = np.array(
        [
            (0, 0, 1, 2, CAR, 0),
            (0, 1, 2, 1, CAR, -1),
            (1, 0, 3, 5, TRANSIT, 3),
            (1, 0, 5, 4, TRANSIT, 1),
            (1, 1, 4, 3, TRANSIT, -1),
            (2, 0, 6, 7, NONE, 2),
            (2, 1, 7, 8, NONE, 2),
            (2, 1, 8, 6, NONE, -1),
            (3, 0, 9, 11, NONE, 4),
            (3, 0, 11, 10, NONE, 3),
            (3, 1, 10, 12, NONE, 5),
            (3, 1, 12, 9, NONE, -1),
            (4, 0, 13, lot, CAR, 4),
            (4, 0, lot, 14, TRANSIT, 4),
            (4, 1, 14, lot, TRANSIT, -1),
            (4, 1, lot, 13, CAR, -1),
            (5, 0, 15, out_station, NONE, 5),
            (5, 0, out_station, 16, TRANSIT, 5),
            (5, 1, 16, ret_station, TRANSIT, -1),
            (5, 1, ret_station, 15, NONE, -1),
            (6, 0, 17, 18, NONE, 0),
            (6, 1, 18, 17, NONE, -1),
        ]
    )
    columns = (got.tour_index, got.leg, got.origin, got.destination, got.assignment_class, got.dest_purpose)
    np.testing.assert_array_equal(np.column_stack(columns), expected)

    tour, outbound = got.tour_index, got.leg == 0
    np.testing.assert_array_equal(got.period, np.where(outbound, tours.out_period[tour], tours.ret_period[tour]))
    np.testing.assert_array_equal(got.hour, np.where(outbound, tours.out_hour[tour], tours.ret_hour[tour]))
    np.testing.assert_array_equal(got.mode, tours.mode[tour])
    np.testing.assert_array_equal(got.purpose, tours.purpose[tour])
    sequence = np.concatenate([np.arange(1, n + 1) for n in np.bincount(tour)])
    np.testing.assert_array_equal(got.trip_id, tours.tour_id[tour] * 10 + sequence)
    empty = trips.Trips.empty(0)
    assert all(getattr(got, name).dtype == getattr(empty, name).dtype for name in vars(empty))


def test_demand_counts_trips_and_kiss_and_ride_drivers(ctx):
    ctx.tours = tours_of_each_kind(ctx).take(np.tile(np.arange(len(TOURS)), 3))  # three of each
    got = trips.build(ctx)
    z = len(ctx.landuse.zone_ids)
    n = len(ctx.centroid_ids)
    out_knr, ret_knr = (15, z + OUT_STATION), (15, z + RET_STATION)

    for period in range(len(ctx.settings.periods)):
        demand = trips.demand(ctx, period)
        now = got.period == period
        expected = {name: np.zeros((n, n)) for name in ("car", "transit")}
        for name, assignment_class in (("car", CAR), ("transit", TRANSIT)):
            rows = now & (got.assignment_class == assignment_class)
            np.add.at(expected[name], (got.origin[rows], got.destination[rows]), 1)
        # The kiss-and-ride driver goes from home to the station and back, on each leg
        for leg_period, (home, station) in ((OUT_PERIOD[5], out_knr), (RET_PERIOD[5], ret_knr)):
            if period == leg_period:
                expected["car"][home, station] += 3
                expected["car"][station, home] += 3
        assert demand.keys() == expected.keys()
        for name, matrix in demand.items():
            assert matrix.dtype == np.float64
            np.testing.assert_array_equal(matrix, expected[name])


def medium_city_tours(ctx, cfg) -> Tours:
    """A tour of each mode of the medium city from zone 0 to zone 1, out in period 2 and back in period 5: one that
    parks through station 1 both ways, and kiss-and-ride through station 1 out and station 2 back"""
    table = table_of(cfg)
    ctx.settings = dataclasses.replace(ctx.settings, _mode_table=table)
    n = len(table.names)
    tours = Tours.empty(n)
    tours.mode[:] = np.arange(n)
    tours.origin[:], tours.destination[:], tours.purpose[:] = 0, 1, 0
    tours.tour_id[:] = 100_000 + 11 * np.arange(n)
    tours.out_period[:], tours.ret_period[:] = 2, 5
    tours.out_hour[:], tours.ret_hour[:] = 4, 12
    tours.out_station[table.parked | (table.kind == terms.KINDS.index("kiss_and_ride"))] = 1
    tours.ret_station[table.parked] = 1
    tours.ret_station[table.kind == terms.KINDS.index("kiss_and_ride")] = 2
    ctx.tours = tours
    return tours


def test_trips_and_matrices_by_the_classes_of_any_modes(ctx):
    cfg = yaml.safe_load(MEDIUM_CITY)
    del cfg["modes"]["kiss_and_ride"]["assignment"]  # its transit trips aren't assigned, its drivers are
    medium_city_tours(ctx, cfg)
    table = ctx.settings._mode_table
    got = trips.build(ctx)

    car, transit, bike = 1, 2, 3
    assert table.classes == ("car", "transit", "bike")
    expected = {
        "car_driver": [car, car],
        "car_passenger": [0, 0],
        "bus": [transit, transit],
        "light_rail": [transit, transit],
        "rail": [transit, transit],
        "park_and_ride": [car, transit, transit, car],
        "kiss_and_ride": [0, 0, 0, 0],
        "bike_and_ride": [bike, transit, transit, bike],
        "walk": [0, 0],
        "bike": [bike, bike],
        "ebike": [bike, bike],
    }
    for m, name in enumerate(table.names):
        np.testing.assert_array_equal(got.assignment_class[got.tour_index == m], expected[name], name)

    z = len(ctx.landuse.zone_ids)
    for period, station in ((2, z + 1), (5, z + 2)):
        matrices = trips.demand(ctx, period)
        assert list(matrices) == ["car", "transit", "bike"]
        now = got.period == period
        for name, class_id in zip(table.classes, (car, transit, bike), strict=True):
            rows = now & (got.assignment_class == class_id)
            counted = np.zeros_like(matrices[name])
            np.add.at(counted, (got.origin[rows], got.destination[rows]), 1)
            if name == "car":  # the driver of kiss-and-ride, from home to its station on the leg and back
                counted[0, station] += 1
                counted[station, 0] += 1
            np.testing.assert_array_equal(matrices[name], counted, name)
    assert list(trips.demand(ctx, 2, classes=["bike", "car"])) == ["bike", "car"]
    with pytest.raises(ValueError, match="unknown assignment class 'walk'; expected one of car, transit, bike"):
        trips.demand(ctx, 2, classes=["walk"])


# With VoT bands, the class that car_driver feeds comes by band, each with the trips of its travellers, park-and-ride's
# access trips and kiss-and-ride's drivers included; the transit and bike classes come whole
def test_car_matrices_by_vot_band(demand_model, ctx):
    tours = medium_city_tours(ctx, yaml.safe_load(MEDIUM_CITY))
    n = len(tours)
    trips.build(ctx)
    one = [trips.demand(ctx, period) for period in (2, 5)]  # of one band
    assert (demand_model.trips.income_band == 1).all()

    ctx.population.income_band[:3] = 0, 1, 2
    coefficients = ctx.coefficients.departure_mode
    coefficients.cost_by_band = coefficients.cost_by_band * [1.5, 1.0, 0.5]
    household = np.repeat(np.arange(3), [1, 2, 3])  # of each copy of the tours: band b has b copies, from 1
    ctx.tours = tours.take(np.tile(np.arange(n), len(household)))
    ctx.tours.household_index[:] = np.repeat(household, n)
    got = trips.build(ctx)
    for period, single in zip((2, 5), one, strict=True):
        assert list(trips.demand(ctx, period)) == ["car", "transit", "bike"]  # unless asked by band
        matrices = trips.demand(ctx, period, by_band=True)
        assert list(matrices) == ["car_vot1", "car_vot2", "car_vot3", "transit", "bike"]
        for band in range(3):
            np.testing.assert_array_equal(matrices[f"car_vot{band + 1}"], (band + 1) * single["car"])
        for name in ("transit", "bike"):
            np.testing.assert_array_equal(matrices[name], len(household) * single[name])
    by_band = trips.demand(ctx, 2, classes=["bike", "car"], by_band=True)
    assert list(by_band) == ["bike", "car_vot1", "car_vot2", "car_vot3"]
    np.testing.assert_array_equal(demand_model.tours.income_band, np.repeat(household + 1, n))
    np.testing.assert_array_equal(demand_model.trips.income_band, household[got.tour_index // n] + 1)
