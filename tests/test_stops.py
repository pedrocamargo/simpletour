from dataclasses import replace

import numpy as np
import pytest
import yaml
from region import BIKE, CAR_DRIVER, CAR_PASSENGER, KNR, MODES, PNR, WALK, WALK_TRANSIT

from simpletour import _terms as terms
from simpletour._context import ModelContext
from simpletour._data.containers import Tours
from simpletour._data.modes import load_modes
from simpletour._data.skims import SkimStore
from simpletour._steps import stops

STOP_FIELDS = ("stop_out_purpose", "stop_out_zone", "stop_ret_purpose", "stop_ret_zone")
ALL_MODES = tuple(range(len(MODES)))
# Two transit groups, bike-and-ride, and two bike modes with ranges of their own
GROUPS = """
car_driver: {kind: car_driver, nest: root}
bus: {kind: transit, code: 11, transit_group: bus, nest: root}
rail: {kind: transit, code: 13, transit_group: rail, nest: root}
bike_and_ride: {kind: bike_and_ride, transit_group: rail, nest: root, candidates: 2}
bike: {kind: bike, nest: root, max_km: 2.0}
ebike: {kind: bike, code: 14, nest: root, max_km: 4.0}
"""


def random_tours(ctx: ModelContext, n: int, modes: tuple[int, ...] = ALL_MODES) -> Tours:
    """Tours between zones served by transit, one per (person, purpose, instance), stored in `ctx.tours`"""
    rng = np.random.default_rng(1)
    n_persons, n_purposes = len(ctx.population.person_id), len(ctx.settings.purposes)
    served = np.flatnonzero((ctx.skims._transit[0, 3] > 0).any(axis=1))
    tours = Tours.empty(n)
    i = np.arange(n)
    tours.person_index[:] = i % n_persons
    tours.purpose[:] = i // n_persons % n_purposes
    tours.instance[:] = i // (n_persons * n_purposes) + 1
    tours.tour_id[:] = ctx.population.person_id[tours.person_index] * 100 + tours.purpose * 10 + tours.instance
    tours.origin[:] = rng.choice(served, n)
    tours.destination[:] = rng.choice(served, n)
    tours.mode[:] = rng.choice(np.array(modes), n)
    hours = np.sort(rng.integers(0, terms.HOURS, (n, 2)), axis=1)
    tours.out_hour[:], tours.ret_hour[:] = hours.T
    tours.out_period[:], tours.ret_period[:] = ctx.settings._hour_period[hours].T
    tours.out_station[tours.mode == PNR] = tours.ret_station[tours.mode == PNR] = 0
    tours.out_station[tours.mode == KNR], tours.ret_station[tours.mode == KNR] = 1, 2
    ctx.tours = tours
    return tours


def stops_of(tours: Tours):
    """Tour rows, start, stop, end and stop purpose of each leg's stops"""
    for zone, purpose, start, end in (
        (tours.stop_out_zone, tours.stop_out_purpose, tours.origin, tours.destination),
        (tours.stop_ret_zone, tours.stop_ret_purpose, tours.destination, tours.origin),
    ):
        rows = np.flatnonzero(zone >= 0)
        yield rows, start[rows], zone[rows], end[rows], purpose[rows]


def test_frequency_and_purpose_follow_their_probabilities(ctx):
    tours = random_tours(ctx, 60_000)
    stops.run(ctx)
    chosen = (tours.stop_out_zone >= 0) + 2 * (tours.stop_ret_zone >= 0)
    no_stops = np.isin(tours.mode, (PNR, KNR))
    assert (chosen[no_stops] == 0).all()

    purposes = ctx.settings.purposes
    coefficients = ctx.coefficients.stops
    V = np.zeros((len(tours), 4))
    for p, name in enumerate(purposes):
        rows = tours.purpose == p
        entry = {key: np.array(value) for key, value in coefficients["frequency"][name].items()}
        V[rows] = entry["constant"] + np.outer(tours.ret_hour[rows] - tours.out_hour[rows], entry["duration"])
        V[rows] += np.outer(tours.mode[rows] == WALK_TRANSIT, entry["transit"])
        V[rows] += np.outer(np.isin(tours.mode[rows], (WALK, BIKE)), entry["active"])
    P = np.exp(V[~no_stops])
    P /= P.sum(axis=1, keepdims=True)
    count = np.bincount(chosen[~no_stops], minlength=4)
    assert (np.abs(count - P.sum(axis=0)) < 4 * np.sqrt((P * (1 - P)).sum(axis=0))).all()

    for leg, drawn in (("outbound", tours.stop_out_purpose), ("return", tours.stop_ret_purpose)):
        for p, name in enumerate(purposes):
            count = np.bincount(drawn[(tours.purpose == p) & (drawn >= 0)], minlength=len(purposes))
            share = np.array([coefficients["purpose"][name][leg].get(s, 0.0) for s in purposes])
            n = count.sum()
            assert n > 500
            assert (np.abs(count - n * share) <= 4 * np.sqrt(n * share * (1 - share))).all()


def test_stop_zones_have_positive_weight(ctx):
    tours = random_tours(ctx, 20_000)
    stops.run(ctx)
    size = ctx.coefficients.stops["location"]["size"]
    weight = np.array([ctx.landuse.size(size.get(name, {})) for name in ctx.settings.purposes])
    served = (ctx.skims._transit[0, 3] > 0) | np.eye(len(ctx.landuse.zone_ids), dtype=bool)  # or walked to
    for rows, start, stop, end, purpose in stops_of(tours):
        assert (weight[purpose, stop] > 0).all()
        transit = tours.mode[rows] == WALK_TRANSIT
        assert transit.any()
        assert served[start, stop][transit].all()
        assert served[stop, end][transit].all()


def test_walk_and_bike_stops_stay_within_the_distance_limits(ctx):
    limits = {WALK: 2.0, BIKE: 4.0}
    table = ctx.settings._mode_table  # whose walk and bike modes have their own ranges
    max_km = table.max_km.copy()
    max_km[list(limits)] = list(limits.values())
    ctx.settings = replace(ctx.settings, _mode_table=replace(table, max_km=max_km))
    tours = random_tours(ctx, 20_000, modes=(WALK, BIKE))
    stops.run(ctx)
    for rows, start, stop, end, _ in stops_of(tours):
        for distance, (mode, limit) in zip(ctx.skims._active, limits.items(), strict=True):
            used = tours.mode[rows] == mode
            assert used.any()
            assert (distance[start, stop][used] <= limit).all()
            assert (distance[stop, end][used] <= limit).all()


def test_transit_tours_can_stop_in_their_origin_and_destination_zones(ctx):
    for entry in ctx.coefficients.stops["frequency"].values():
        entry.update(constant=[0, 0, 0, 100], duration=[0] * 4, transit=[0] * 4, active=[0] * 4)
    tours = random_tours(ctx, 600, modes=(WALK_TRANSIT,))
    home, work = 0, 1
    tours.origin[:], tours.destination[:] = home, work
    ctx.skims._transit[:, 3] = 0  # transit between these two zones only
    ctx.skims._transit[:, 3, home, work] = ctx.skims._transit[:, 3, work, home] = 1
    stops.run(ctx)
    for zone in (tours.stop_out_zone, tours.stop_ret_zone):
        assert set(zone.tolist()) == {home, work}


def test_stronger_impedance_shortens_detours(ctx):
    tours = random_tours(ctx, 20_000, modes=(CAR_DRIVER, CAR_PASSENGER))
    time = ctx.skims._road[0, 0].astype(float)  # free flow: the same in every period

    def added_time() -> np.ndarray:
        stops.run(ctx)
        return np.concatenate([time[o, j] + time[j, d] - time[o, d] for _, o, j, d, _ in stops_of(tours)])

    weak = added_time()
    ctx.coefficients.stops["location"]["impedance"]["car"] *= 5
    strong = added_time()
    assert (strong <= weak + 1e-3).all()  # fixed errors: no stop moves further away
    assert strong.mean() < 0.9 * weak.mean()


def test_stops_use_the_skims_of_their_leg_and_period(ctx):
    for entry in ctx.coefficients.stops["frequency"].values():
        entry.update(constant=[0, 0, 0, 100], duration=[0] * 4, transit=[0] * 4, active=[0] * 4)
    tours = random_tours(ctx, 600, modes=(CAR_DRIVER,))
    home, work, on_the_way_out, on_the_way_back = 0, 1, 2, 3
    tours.origin[:], tours.destination[:] = home, work
    tours.out_period[:], tours.ret_period[:] = 1, 5
    tours.out_period[:100] = 2  # no road in that period: the outbound stop is dropped

    road = ctx.skims._road
    road[:, 0] = np.inf
    road[1, 0, home, on_the_way_out] = road[1, 0, on_the_way_out, work] = 1.0
    road[5, 0, work, on_the_way_back] = road[5, 0, on_the_way_back, home] = 1.0
    stops.run(ctx)

    np.testing.assert_array_equal(tours.stop_out_zone, np.where(tours.out_period == 1, on_the_way_out, -1))
    np.testing.assert_array_equal(tours.stop_out_purpose >= 0, tours.out_period == 1)
    np.testing.assert_array_equal(tours.stop_ret_zone, np.full(len(tours), on_the_way_back))


def test_a_leg_without_stop_purposes_has_no_stops(ctx):
    for name in ctx.settings.purposes:
        ctx.coefficients.stops["purpose"][name]["outbound"] = {}
    tours = random_tours(ctx, 5_000)
    stops.run(ctx)
    assert (tours.stop_out_zone == -1).all() and (tours.stop_out_purpose == -1).all()
    assert (tours.stop_ret_zone >= 0).any()


def test_stops_depend_only_on_the_seed_and_the_tour(ctx):
    tours = random_tours(ctx, 5_000)
    stops.run(ctx)
    subset = np.random.default_rng(2).permutation(len(tours))[:1_000]
    ctx.tours = tours.take(subset)
    stops.run(ctx)
    for name in STOP_FIELDS:
        np.testing.assert_array_equal(getattr(ctx.tours, name), getattr(tours, name)[subset])

    ctx.settings = replace(ctx.settings, seed=ctx.settings.seed + 1)
    stops.run(ctx)
    assert (ctx.tours.stop_out_zone != tours.stop_out_zone[subset]).any()


@pytest.fixture
def groups(ctx) -> ModelContext:
    """The context with the modes of GROUPS, and the region's transit skims in each of their two groups"""
    table = load_modes(yaml.safe_load(GROUPS), None, "settings.yml", ("bus", "rail"), ctx.settings._los_params)
    ctx.settings = replace(ctx.settings, _mode_table=table)
    one = ctx.skims
    ctx.skims = SkimStore(
        ctx.centroid_ids,
        len(ctx.landuse.zone_ids),
        ctx.stations.index,
        one.periods,
        one.transit_periods,
        one._transit_period_of,
        transit_groups=("bus", "rail"),
    )
    ctx.skims._road[:], ctx.skims._active[:] = one._road, one._active
    ctx.skims._transit[:] = np.tile(one._transit, (2, 1, 1, 1))
    return ctx


def test_transit_stops_follow_the_skims_of_their_group(groups):
    for entry in groups.coefficients.stops["frequency"].values():
        entry.update(constant=[0, 0, 0, 100], duration=[0] * 4, transit=[0] * 4, active=[0] * 4)
    bus, rail, bike_and_ride = 1, 2, 3  # their rows in GROUPS
    tours = random_tours(groups, 900, modes=(bus, rail, bike_and_ride))
    home, work = 0, 1
    tours.origin[:], tours.destination[:] = home, work
    skims = groups.skims
    transit = skims._transit.reshape(2, len(skims.transit_periods), *skims._transit.shape[1:])  # by group
    transit[:] = 0
    for group, own in enumerate((2, 3)):  # each group runs between home, work and a zone of its own
        for a, b in ((home, work), (home, own), (own, work)):
            transit[group, :, :, a, b] = transit[group, :, :, b, a] = 1.0
    stops.run(groups)
    for mode, own in ((bus, 2), (rail, 3)):
        for zone in (tours.stop_out_zone, tours.stop_ret_zone):
            zones = set(zone[tours.mode == mode].tolist())
            assert own in zones and zones <= {home, work, own}
    parked = tours.mode == bike_and_ride
    assert parked.any() and (tours.stop_out_zone[parked] == -1).all() and (tours.stop_ret_zone[parked] == -1).all()


def test_bike_stops_stay_within_the_range_of_their_mode(groups):
    bike, ebike = 4, 5  # their rows in GROUPS
    tours = random_tours(groups, 20_000, modes=(bike, ebike))
    stops.run(groups)
    distance = groups.skims._active[1]
    for rows, start, stop, end, _ in stops_of(tours):
        longer = np.maximum(distance[start, stop], distance[stop, end])
        for mode, limit in ((bike, 2.0), (ebike, 4.0)):
            used = tours.mode[rows] == mode
            assert used.any() and (longer[used] <= limit).all()
        assert (longer[tours.mode[rows] == ebike] > 2.0).any()  # beyond the range of the bike
