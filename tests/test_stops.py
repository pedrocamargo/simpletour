from dataclasses import replace

import numpy as np
import pytest
import yaml
from region import BIKE, CAR_DRIVER, CAR_PASSENGER, KNR, MODES, PNR, WALK, WALK_TRANSIT

from simpletour import _forms, _trips
from simpletour import _keys as keys
from simpletour import _terms as terms
from simpletour._context import ModelContext
from simpletour._data.containers import Tours
from simpletour._data.modes import load_modes
from simpletour._data.skims import SkimStore
from simpletour._engine import _choice, _rng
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
    """Tour rows, start, stop, end and stop purpose of each leg's stops, the start being the stop before"""
    for leg, (start, end) in enumerate(((tours.origin, tours.destination), (tours.destination, tours.origin))):
        for purpose, zone in tours.stops(leg):
            rows = np.flatnonzero(zone >= 0)
            if rows.size:
                yield rows, start[rows], zone[rows], end[rows], purpose[rows]
            start = zone


def several(ctx: ModelContext, constants: list[float]) -> None:
    """Allow as many stops on a leg as there are `constants` of their number"""
    n = len(constants)
    stops = ctx.coefficients.stops
    stops["max_per_leg"] = n
    zero = _forms.Term(width=n).parse(None, "test")
    for entry in stops["number"].values():
        entry.update(constant=constants, transit=[0.0] * n, active=[0.0] * n, return_leg=[0.0] * n)
        entry.update(duration=zero, return_hour=zero, distance=zero)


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
        section = coefficients["frequency"][name]
        entry = {key: np.array(section[key]) for key in ("constant", "transit", "active")}
        V[rows] = entry["constant"] + np.outer(
            tours.ret_hour[rows] - tours.out_hour[rows], section["duration"]["value"]
        )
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


@pytest.mark.parametrize("formed", [(), ("transit",), ("walk",), ("transit", "walk")])
def test_transit_tours_can_stop_in_their_origin_and_destination_zones(ctx, formed):
    impedance = ctx.coefficients.stops["location"]["impedance"]
    for mode in formed:
        impedance[mode] = as_spline(impedance[mode])
    for entry in ctx.coefficients.stops["frequency"].values():
        entry.update(constant=[0, 0, 0, 100])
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
    _forms.scale(ctx.coefficients.stops["location"]["impedance"]["car"], 5)
    strong = added_time()
    assert (strong <= weak + 1e-3).all()  # fixed errors: no stop moves further away
    assert strong.mean() < 0.9 * weak.mean()


def test_more_stops_follow_the_constants_and_keep_the_legs_and_first_stops_of_one(ctx):
    tours = random_tours(ctx, 40_000)
    stops.run(ctx)
    before = [getattr(tours, name).copy() for name in STOP_FIELDS]
    assert not tours.stop_count(0).max() > 1
    several(ctx, [0.0, -0.5, -1.0])
    stops.run(ctx)
    # but for the zones of walk and bike legs, whose range holds for the whole of a leg with several stops
    active = np.isin(tours.mode, [WALK, BIKE])
    for name, value in zip(STOP_FIELDS, before, strict=True):
        np.testing.assert_array_equal(getattr(tours, name)[~active], value[~active])
    for leg, zone in enumerate((before[1], before[3])):
        np.testing.assert_array_equal(tours.stop_count(leg) > 0, zone >= 0)

    number = np.concatenate([tours.stop_count(0)[~active], tours.stop_count(1)[~active]])
    count = np.bincount(number)[1:]
    share = np.exp([0.0, -0.5, -1.0])
    share /= share.sum()
    # a few further stops have no available zone, and are dropped
    np.testing.assert_allclose(count / count.sum(), share, atol=0.02)

    trips = _trips.build(ctx)
    made = 2 + tours.stop_count(0) + tours.stop_count(1) + (tours.out_station >= 0) + (tours.ret_station >= 0)
    np.testing.assert_array_equal(np.bincount(trips.tour_index, minlength=len(tours)), made)
    same = trips.tour_index[1:] == trips.tour_index[:-1]
    np.testing.assert_array_equal(trips.origin[1:][same], trips.destination[:-1][same])
    of = trips.tour_index
    np.testing.assert_array_equal(trips.hour, np.where(trips.leg == 0, tours.out_hour[of], tours.ret_hour[of]))
    assert np.diff(trips.trip_id)[same].tolist() == [1] * int(same.sum())


@pytest.mark.parametrize("form", ["linear", "spline"])
def test_walk_and_bike_legs_with_several_stops_are_within_their_range(ctx, form):
    if form == "spline":
        impedance = ctx.coefficients.stops["location"]["impedance"]
        for mode in ("walk", "bike"):
            impedance[mode] = as_spline(impedance[mode])
    several(ctx, [0.0, 0.0, 0.0])
    table = ctx.settings._mode_table
    active = [m for m, kind in enumerate(table.kind.tolist()) if terms.KINDS[kind] in ("walk", "bike")]
    tours = random_tours(ctx, 20_000, modes=tuple(active))
    stops.run(ctx)
    for leg, (start, end) in enumerate(((tours.origin, tours.destination), (tours.destination, tours.origin))):
        km, at = np.zeros(len(tours)), start
        for _, zone in tours.stops(leg):
            made = zone >= 0
            field = (table.kind[tours.mode] == terms.KINDS.index("bike")).astype(int)
            km[made] += ctx.skims._active[field[made], at[made], zone[made]]
            at = np.where(made, zone, at)
        km += ctx.skims._active[field, at, end]
        number = tours.stop_count(leg)
        assert (number > 1).any()
        assert (km[number > 1] <= table.max_km[tours.mode][number > 1].astype(np.float32)).all()


def test_further_stops_are_held_only_where_allowed(ctx):
    tours = random_tours(ctx, 100)
    stops.run(ctx)
    assert tours.stop_out2_zone is None and len(tours.stops(0)) == 1
    several(ctx, [0.0, 0.0])
    stops.run(ctx)
    assert tours.stop_out2_zone is not None and tours.stop_out3_zone is None and len(tours.stops(1)) == 2


def test_further_stops_follow_from_the_stop_before(ctx):
    several(ctx, [-20.0, -20.0, 0.0])  # three on every leg that has stops
    tours = random_tours(ctx, 20_000)
    stops.run(ctx)
    assert (tours.stops(0)[2][1] >= 0).sum() > 1_000
    distance = ctx.skims._active
    for rows, start, stop, end, _ in stops_of(tours):
        transit = tours.mode[rows] == WALK_TRANSIT
        served = (ctx.skims._transit[0, 3] > 0) | np.eye(len(ctx.landuse.zone_ids), dtype=bool)
        assert served[start, stop][transit].all() and served[stop, end][transit].all()
        max_km = ctx.settings._mode_table.max_km
        for active, mode in enumerate((WALK, BIKE)):
            used = tours.mode[rows] == mode
            assert (distance[active][start, stop][used] <= np.float32(max_km[mode])).all()
            assert (distance[active][stop, end][used] <= np.float32(max_km[mode])).all()

    first = [getattr(tours, name).copy() for name in ("stop_out2_zone", "stop_out3_zone", "stop_ret3_zone")]
    impedance = ctx.coefficients.stops["location"]["impedance"]
    impedance.update({mode: as_spline(term) for mode, term in impedance.items()})
    stops.run(ctx)  # the same utility as a form of the detour from the stop before
    for name, before in zip(("stop_out2_zone", "stop_out3_zone", "stop_ret3_zone"), first, strict=True):
        assert (getattr(tours, name) == before).mean() > 0.98


def as_spline(term: dict) -> dict:
    """A linear term as a spline of the same slope either side of a knot: the same utility, as a form of the detour"""
    return _forms.Term().parse({"form": "spline", "knots": [5], "values": [term["value"]] * 2}, "test")


def test_a_form_of_the_linear_utility_gives_the_same_stops(ctx):
    tours = random_tours(ctx, 20_000)
    stops.run(ctx)
    linear = [getattr(tours, name).copy() for name in STOP_FIELDS]
    impedance = ctx.coefficients.stops["location"]["impedance"]
    impedance.update({mode: as_spline(term) for mode, term in impedance.items()})
    stops.run(ctx)
    for name, before in zip(STOP_FIELDS, linear, strict=True):
        # but for rounding and the few detours that the skims make negative, which a form reads as 0
        assert (getattr(tours, name) == before).mean() > 0.99


def test_bands_of_the_detour_move_stops(ctx):
    tours = random_tours(ctx, 20_000, modes=(CAR_DRIVER,))
    time = ctx.skims._road[0, 0].astype(float)

    def long_detours() -> float:
        stops.run(ctx)
        return np.mean(np.concatenate([time[o, j] + time[j, d] - time[o, d] > 5 for _, o, j, d, _ in stops_of(tours)]))

    before = long_detours()
    bands = {"form": "bands", "edges": [5], "values": [0, -5]}
    ctx.coefficients.stops["location"]["impedance"]["car"] = _forms.Term().parse(bands, "test")
    assert long_detours() < 0.5 * before


def test_frequency_takes_forms_and_terms_of_the_tour(ctx):
    given = {
        "duration": {"form": "spline", "knots": [4], "values": [[0, 0.3, 0.1, 0.4], [0] * 4]},
        "return_hour": {"form": "bands", "edges": [16, 19], "values": [[0] * 4, [0, 0.5, 1.0, 1.5], [0] * 4]},
        "distance": {"form": "log", "value": [0, -0.6, 0.3, -0.3]},
        "person_columns": {"age": [0, 0.02, -0.01, 0.0]},
        "household_columns": {"hh_size": [0, 0.2, 0.4, 0.6]},
        "zone_columns": {"density": [0, -0.002, 0.002, 0.004]},
    }
    term = _forms.Term(width=4)
    section = ctx.coefficients.stops["frequency"]["work"]
    for name, value in given.items():
        if name.endswith("columns"):
            section[name] = {column: term.parse(v, "test") for column, v in value.items()}
        else:
            section[name] = term.parse(value, "test")
    tours = random_tours(ctx, 20_000, modes=(CAR_DRIVER,))
    stops.run(ctx)
    chosen = (tours.stop_out_zone >= 0) + 2 * (tours.stop_ret_zone >= 0)

    population, work = ctx.population, ctx.settings.purposes.index("work")
    person, away = tours.person_index, tours.ret_hour - tours.out_hour
    clock = (ctx.settings.day_start + tours.ret_hour) % 24
    distance = ctx.skims._road[ctx.settings._reference_index, 1].astype(np.float32)[tours.origin, tours.destination]
    V = np.zeros((len(tours), 4))
    for p, name in enumerate(ctx.settings.purposes):
        entry = ctx.coefficients.stops["frequency"][name]
        rows = tours.purpose == p
        V[rows] = entry["constant"]
        if p == work:
            V[rows] += np.outer(np.minimum(away, 4)[rows], given["duration"]["values"][0])
        else:
            V[rows] += np.outer(away[rows], entry["duration"]["value"])
    rows = tours.purpose == work
    V[rows] += np.outer((clock >= 16) & (clock < 19), given["return_hour"]["values"][1])[rows]
    V[rows] += np.outer(np.log(distance.astype(float) + 1), given["distance"]["value"])[rows]
    V[rows] += np.outer(population.person_columns["age"][person], given["person_columns"]["age"])[rows]
    household = population.household_index[person]
    V[rows] += np.outer(population.hh_columns["hh_size"][household], given["household_columns"]["hh_size"])[rows]
    V[rows] += np.outer(ctx.landuse.column("density")[tours.origin], given["zone_columns"]["density"])[rows]
    chooser = stops._keys(ctx, tours, np.arange(len(tours)), keys.STOP_FREQUENCY)
    np.testing.assert_array_equal(chosen, _choice.mnl_choose(V, chooser, _rng.alt_keys(np.arange(4))))


def test_stops_use_the_skims_of_their_leg_and_period(ctx):
    for entry in ctx.coefficients.stops["frequency"].values():
        entry.update(constant=[0, 0, 0, 100])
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
        entry.update(constant=[0, 0, 0, 100])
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
