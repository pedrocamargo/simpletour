"""The departure-time and mode kernels against the utility definitions of INTERFACES.md, written out in numpy."""

import shutil
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml
from region import FILES, LANDUSE_COLUMNS, assert_shares

from simpletour import _terms as terms
from simpletour._data.centroids import Stations
from simpletour._data.landuse import LandUse
from simpletour._data.settings import ZoneFares, load_coefficients, load_settings
from simpletour._data.skims import SkimStore
from simpletour._engine import _departure_mode, _rng

PERIODS = (("early", 3, "offpeak"), ("am", 7, "peak"), ("midday", 10, "offpeak"), ("pm", 15, "peak"))
NEST = np.array(terms.MODE_NEST)


def make_case(folder, n_zones=5, n_stations=3, seed=7, periods=PERIODS):
    """The test region's coefficients, 4 periods on 2 transit periods, bike disabled, three fares by person type, skims
    random, some unavailable"""
    rng = np.random.default_rng(seed)
    folder = shutil.copytree(FILES, folder / "case")
    config = yaml.safe_load((folder / "settings.yml").read_text())
    config["periods"] = [
        {"name": name, "start": start, "capacity_factor": 1.0, "transit_period": tp} for name, start, tp in periods
    ]
    config["transit_periods"] = ["peak", "offpeak"]
    config["skims"]["reference_period"] = periods[len(periods) // 2][0]
    config["modes"] = [mode for mode in terms.MODES if mode != "bike"]
    config["skims"]["fare"]["person_type"] = {
        "retired": {"base": 0.0, "per_extra_boarding": 0.0, "per_km": 0.0},
        "university_student": {"base": 0.8, "per_km": 0.2},
    }
    (folder / "settings.yml").write_text(yaml.safe_dump(config, sort_keys=False))
    columns = {name: rng.uniform(0, 10, n_zones) for name in LANDUSE_COLUMNS}
    pd.DataFrame({"zone_id": np.arange(1, n_zones + 1)} | columns).to_parquet(folder / "landuse.parquet")

    settings = load_settings(folder / "settings.yml")
    landuse = LandUse.read(settings.landuse_path)
    coefficients = load_coefficients(settings, landuse).departure_mode
    coefficients.mode_terms[:, terms.MODE_TERMS.index("passenger_cost_share")] = 0.3
    coefficients.asc[:, :, [terms.PNR, terms.KNR]] = [-0.5, 0.0]
    for term in ("out_hour", "ret_hour", "duration"):  # person types differ from the purpose level
        getattr(coefficients, f"{term}_pt")[:] += rng.uniform(-0.5, 0.5, getattr(coefficients, f"{term}_pt").shape)

    skims = empty_skims(settings, n_zones, n_stations)

    def fill_road(block):
        shape = block.shape[:1] + block.shape[2:]
        block[:, 0] = rng.uniform(4, 45, shape)
        block[:, 1] = rng.uniform(1, 30, shape)
        block[:, 2] = rng.choice([0.0, 2.0], shape, p=[0.8, 0.2])
        block[:, 0][rng.random(shape) < 0.05] = np.inf  # no road path

    def fill_transit(block):
        shape = block.shape[:1] + block.shape[2:]
        for field, (low, high) in enumerate(((5, 40), (2, 15), (3, 20), (1, 1))):
            block[:, field] = rng.uniform(low, high, shape)
        block[:, 3] = rng.integers(1, 4, shape)
        block.transpose(1, 0, 2, 3)[:, rng.random(shape) < 0.25] = 0.0

    for block in (skims.road, skims.road_zs, skims.road_sz):
        fill_road(block)
    for block in (skims.transit, skims.transit_zs, skims.transit_sz):
        fill_transit(block)
    skims.active[:] = rng.uniform(0.3, 9.0, skims.active.shape)  # some beyond the walk limit

    stations = Stations.empty(n_zones)
    if n_stations:
        stations = Stations(
            centroid_id=np.arange(n_stations, dtype=np.int64) + 1001,
            index=np.arange(n_zones, n_zones + n_stations, dtype=np.int32),
            capacity=np.full(n_stations, 100.0),
            daily_cost=rng.uniform(1, 6, n_stations),
            pnr=np.arange(n_stations) != 2,  # one station is kiss-and-ride only, so lot candidates are padded
            knr=np.ones(n_stations, bool),
            shadow_price=-rng.uniform(0, 1, n_stations),
        )
        stations.set_candidates(skims.road_zs[0, 0], k_pnr=3, k_knr=2)
    parking = landuse.column("parking_cost")
    return SimpleNamespace(
        settings=settings,
        coefficients=coefficients,
        skims=skims,
        stations=stations,
        parking=parking,
        landuse=landuse,
        zone_fares=None,
    )


def empty_skims(settings, n_zones: int, n_stations: int) -> SkimStore:
    names = [period.name for period in settings.periods]
    index = np.arange(n_zones, n_zones + n_stations)
    return SkimStore(n_zones, n_zones + n_stations, index, names, settings.transit_periods, settings.transit_period_of)


# ---- Reference: the utility definitions, one (purpose, origin, destination) at a time ----


def lse(x, axis=0):
    return np.logaddexp.reduce(x, axis=axis)  # ty: ignore[no-matching-overload]


def departure_terms(case, r, out, ret, duration, busy=()):
    """D[p, q] over the hour pairs that don't overlap the busy tours, and their utilities / time_scale (24, 24)"""
    hours, n = case.settings.hour_period, len(case.settings.periods)
    time_scale = case.coefficients.time_scale[r]
    D = np.full((n, n), -np.inf)
    X = np.full((24, 24), -np.inf)
    for h1 in range(24):
        for h2 in range(h1, 24):
            if not any(h1 < b and a < h2 for a, b in busy):
                X[h1, h2] = (out[h1] + ret[h2] + duration[h2 - h1]) / time_scale
                D[hours[h1], hours[h2]] = np.logaddexp(D[hours[h1], hours[h2]], X[h1, h2])
    return time_scale * D, X


def legs(case, r, o, d, fare_class):
    """Leg utilities at the fares of a fare class: out[mode, p] and ret[mode, q]; lots and kiss-and-ride
    stations as (station, period) arrays"""
    c = dict(zip(terms.MODE_TERMS, case.coefficients.mode_terms[r], strict=True))
    los = dict(zip(terms.LOS_PARAMS, case.settings.los_params, strict=True))
    base, per_extra_boarding, per_km = case.settings.fares[fare_class]
    skims, stations = case.skims, case.stations
    places = case.zone_fares  # without fare zones, one with no fare
    if places is None:
        one = np.zeros(len(case.parking), int), np.zeros(len(stations.centroid_id), int)
        places = ZoneFares(np.zeros((len(case.settings.fares), 1, 1)), *one)
    between = places.fare[fare_class]
    zone_o, zone_d, zone_s = places.zone[o], places.zone[d], places.station
    n_periods = len(case.settings.periods)

    def car(values, time_coefficient, money_coefficient):
        time, km, toll = values
        if not np.isfinite(time):
            return -np.inf
        return time_coefficient * time + money_coefficient * (los["operating_cost_per_km"] * km + toll)

    def transit(values, road_km, a, b):  # from fare zone a to fare zone b
        ivt, wait, walk, boardings = values
        if boardings == 0:
            return -np.inf
        fare = base + between[a, b] + per_extra_boarding * (boardings - 1) + per_km * road_km
        time = c["transit_ivt"] * ivt + c["transit_wait"] * wait + c["transit_walk"] * walk
        return time + c["transit_boarding"] * (boardings - 1) + c["cost"] * fare

    def active(km, per_minute, speed, limit):
        return per_minute * 60 * km / speed if km <= limit else -np.inf

    lots = stations.pnr_candidates[o][stations.pnr_candidates[o] >= 0]
    drops = stations.knr_candidates[o][stations.knr_candidates[o] >= 0]
    out, ret = np.full((7, n_periods), -np.inf), np.full((7, n_periods), -np.inf)
    lot_out, lot_ret = np.full((len(lots), n_periods), -np.inf), np.full((len(lots), n_periods), -np.inf)
    knr_out, knr_ret = np.full((len(drops), n_periods), -np.inf), np.full((len(drops), n_periods), -np.inf)
    for p in range(n_periods):
        tp = skims.transit_period_of[p]
        for legs_, a, b, za, zb in ((out, o, d, zone_o, zone_d), (ret, d, o, zone_d, zone_o)):
            road = skims.road[p][:, a, b].astype(float)
            legs_[terms.CAR_DRIVER, p] = car(road, c["car_time"], c["cost"])
            share = c["cost"] * c["passenger_cost_share"]
            legs_[terms.CAR_PASSENGER, p] = car(road, c["car_passenger_time"], share)
            legs_[terms.WALK_TRANSIT, p] = transit(skims.transit[tp][:, a, b].astype(float), road[1], za, zb)
            limits = (los["walk_speed_kmh"], los["max_walk_km"]), (los["bike_speed_kmh"], los["max_bike_km"])
            for mode, field, name in ((terms.WALK, 0, "walk_time"), (terms.BIKE, 1, "bike_time")):
                legs_[mode, p] = active(float(skims.active[field, a, b]), c[name], *limits[field])
        for i, s in enumerate(lots):
            lot = c["cost"] * stations.daily_cost[s] + stations.shadow_price[s] if stations.capacity[s] > 0 else -np.inf
            to_d = transit(skims.transit_sz[tp][:, s, d].astype(float), skims.road_sz[p][1, s, d], zone_s[s], zone_d)
            from_d = transit(skims.transit_zs[tp][:, d, s].astype(float), skims.road_zs[p][1, d, s], zone_d, zone_s[s])
            lot_out[i, p] = car(skims.road_zs[p][:, o, s].astype(float), c["access_car_time"], c["cost"]) + to_d
            lot_ret[i, p] = car(skims.road_sz[p][:, s, o].astype(float), c["access_car_time"], c["cost"]) + from_d + lot
        for i, s in enumerate(drops):
            to_d = transit(skims.transit_sz[tp][:, s, d].astype(float), skims.road_sz[p][1, s, d], zone_s[s], zone_d)
            from_d = transit(skims.transit_zs[tp][:, d, s].astype(float), skims.road_zs[p][1, d, s], zone_d, zone_s[s])
            to_s, from_s = skims.road_zs[p][0, o, s], skims.road_sz[p][0, s, o]
            knr_out[i, p] = to_d + (c["access_car_time"] * to_s if np.isfinite(to_s) else -np.inf)
            knr_ret[i, p] = from_d + (c["access_car_time"] * from_s if np.isfinite(from_s) else -np.inf)
    return SimpleNamespace(
        out=out, ret=ret, lots=lots, lot_out=lot_out, lot_ret=lot_ret, drops=drops, knr_out=knr_out, knr_ret=knr_ret
    )


def leaves(case, r, leg, D, d, segment, can_drive=True, extra=0.0):
    """Utility of every (mode, period pair) leaf, float64 (7, n_pairs)"""
    coefficients, settings = case.coefficients, case.settings
    lot_scale = coefficients.lot_scale[r]
    V = np.full((7, len(settings.pairs)), -np.inf)
    for k, (p, q) in enumerate(settings.pairs):
        V[:, k] = leg.out[:, p] + leg.ret[:, q]
        if len(leg.lots):
            V[terms.PNR, k] = lot_scale * lse((leg.lot_out[:, p] + leg.lot_ret[:, q]) / lot_scale)
        if len(leg.drops):
            ko, kr = lse(leg.knr_out[:, p] / lot_scale), lse(leg.knr_ret[:, q] / lot_scale)
            V[terms.KNR, k] = lot_scale * (ko + kr)
        V[:, k] += D[p, q]
    c = dict(zip(terms.MODE_TERMS, coefficients.mode_terms[r], strict=True))
    constant = coefficients.asc[r, segment] + extra
    constant[terms.CAR_DRIVER] += c["cost"] * c["parking_share"] * case.parking[d]
    constant[settings.modes_enabled == 0] = -np.inf
    if segment == 0 or not can_drive:
        constant[[terms.CAR_DRIVER, terms.PNR]] = -np.inf
    return V + constant[:, None]


def nested(case, r, V):
    """Root logsum and the probability of every leaf"""
    time_scale, nest_scale = case.coefficients.time_scale[r], case.coefficients.nest_scale[r]
    mode = time_scale * lse(V / time_scale, axis=1)
    nest = np.array([nest_scale[n] * lse(mode[n == NEST] / nest_scale[n]) for n in range(3)])
    root = lse(nest)
    if root == -np.inf:
        return root, np.zeros_like(V)
    with np.errstate(invalid="ignore"):
        p_nest = np.exp(nest - root)[NEST]
        p_mode = np.nan_to_num(np.exp((mode - nest[NEST]) / nest_scale[NEST]))
        p_pair = np.nan_to_num(np.exp((V - mode[:, None]) / time_scale))
    return root, (p_nest * p_mode)[:, None] * p_pair


def reference_logsum(case, r, o, d):
    """Destination logsum for the three car sufficiencies, then 1 and 2 for persons who can't drive, by fare"""
    c = case.coefficients
    D, _ = departure_terms(case, r, c.out_hour[r], c.ret_hour[r], c.duration[r])
    segments = ((0, True), (1, True), (2, True), (1, False), (2, False))
    return [
        nested(case, r, leaves(case, r, leg, D, d, segment, can_drive))[0]
        for leg in (legs(case, r, o, d, f) for f in range(len(case.settings.fares)))
        for segment, can_drive in segments
    ]


def kernel_logsums(case):
    n_zones = case.skims.road.shape[-1]
    out = np.empty((n_zones, len(case.settings.purposes), 5 * len(case.settings.fares), n_zones), np.float32)
    _departure_mode.destination_logsums(
        case.skims, case.coefficients, case.stations, case.settings, case.parking, out, case.zone_fares
    )
    return out


def assert_matches_enumeration(case):
    out = kernel_logsums(case)
    expected = np.empty_like(out, float)
    for o, r, d in np.ndindex(5, out.shape[1], 5):
        expected[o, r, :, d] = reference_logsum(case, r, o, d)
    assert np.isfinite(expected).mean() > 0.9
    np.testing.assert_allclose(out, expected, rtol=1e-6, atol=2e-5)


@pytest.mark.parametrize("n_stations", [3, 0])
def test_destination_logsums_match_enumeration(tmp_path, n_stations):
    assert_matches_enumeration(make_case(tmp_path, n_stations=n_stations))


# exp(constant / nest scale) overflows single precision; segments without the car driver don't have its constant
@pytest.mark.parametrize(("mode", "constant"), [(terms.KNR, 65.0), (terms.CAR_DRIVER, 90.0)])
def test_destination_logsums_with_large_constants(tmp_path, mode, constant):
    case = make_case(tmp_path)
    case.coefficients.asc[:, :, mode] = constant
    assert_matches_enumeration(case)


def test_destination_logsums_with_a_closed_lot(tmp_path):
    case = make_case(tmp_path)
    case.stations.capacity[0] = 0
    assert_matches_enumeration(case)


def test_destination_logsums_over_blocks_of_zones_and_threads(tmp_path):
    case = make_case(tmp_path, n_zones=75, n_stations=4)
    out = kernel_logsums(case)
    rng = np.random.default_rng(1)
    for o, r, d in rng.integers(0, (75, out.shape[1], 75), (60, 3)):
        np.testing.assert_allclose(out[o, r, :, d], reference_logsum(case, r, o, d), rtol=0, atol=2e-5)
    try:
        _rng.set_num_threads(1)
        np.testing.assert_array_equal(kernel_logsums(case), out)
    finally:
        _rng.set_num_threads(0)


def test_a_dear_fare_across_fare_zones_lowers_transit_across_only(tmp_path):
    case = make_case(tmp_path)
    zone = np.array([0, 0, 0, 1, 1], np.int32)
    station = np.zeros(3, np.int32)  # all in the first, so the park-and-ride legs of the second's zones cross

    def logsums(cross):
        table = np.tile([[0.0, cross], [cross, 0.0]], (len(case.settings.fares), 1, 1))
        case.zone_fares = ZoneFares(table, zone, station)
        return kernel_logsums(case)

    free, dear = logsums(0.0), logsums(100.0)
    assert_matches_enumeration(case)
    np.testing.assert_array_equal(dear[:3, ..., :3], free[:3, ..., :3])
    assert np.all(dear <= free)
    assert (dear[:3, ..., 3:] < free[:3, ..., 3:]).all()  # walk-transit and the stations' legs cross
    assert (dear[3:, ..., :3] < free[3:, ..., :3]).any()  # walk-transit crosses
    assert (dear[3:, ..., 3:] < free[3:, ..., 3:]).any()  # park-and-ride from a station in the other fare zone
    case.stations = Stations.empty(5)
    np.testing.assert_array_equal(logsums(100.0)[3:, ..., 3:], logsums(0.0)[3:, ..., 3:])


# ---- Tour simulation ----

N = 300_000
ORIGIN, DESTINATION, PERSON_TYPE = 0, 3, 2


@pytest.fixture(scope="module")
def case(tmp_path_factory):
    case = make_case(tmp_path_factory.mktemp("tours"))
    # Everything available between the tested zones, with park-and-ride and kiss-and-ride worth choosing
    skims = case.skims
    for road in (skims.road, skims.road_zs, skims.road_sz):
        road[:, 0] = np.where(np.isfinite(road[:, 0]), road[:, 0], 20)
    for i, j in ((ORIGIN, DESTINATION), (DESTINATION, ORIGIN)):
        skims.transit[:, :, i, j] = [15, 5, 8, 2]
        skims.active[:, i, j] = 2.0
    for p, f in np.ndindex(skims.transit_sz.shape[:2]):
        skims.transit_sz[p, f, :, DESTINATION] = (10 + 3 * p, 3, 5, 1)[f]
        skims.transit_zs[p, f, DESTINATION, :] = (12, 4 + p, 5, 1)[f]
    case.coefficients.asc[:, :, [terms.PNR, terms.KNR]] = [2.5, 0.0]
    return case


def simulate(case, purposes, n_persons, origin=ORIGIN, destination=DESTINATION, segment=2, **kwargs):
    """Each of n_persons makes the tours of the given purposes, in that order"""
    n = n_persons * len(purposes)
    purpose = np.tile(np.array(purposes, np.int8), n_persons)
    instance = np.tile([purposes[: i + 1].count(r) for i, r in enumerate(purposes)], n_persons)
    return _departure_mode.simulate_tours(
        case.skims,
        case.coefficients,
        case.stations,
        case.settings,
        case.parking,
        person_id=np.repeat(np.arange(n_persons) + 1, len(purposes)),
        purpose=purpose,
        instance=instance,
        origin=np.full(n, origin),
        destination=np.full(n, destination),
        person_type=np.full(n, PERSON_TYPE),
        segment=np.full(n, segment),
        can_drive=kwargs.pop("can_drive", np.ones(n, bool)),
        zone_fares=case.zone_fares,
        **kwargs,
    )


def analytic(case, r, segment=2, busy=(), extra=0.0):
    """Leaf probabilities of a tour of the tested zones and person type"""
    c, t = case.coefficients, PERSON_TYPE
    D, X = departure_terms(case, r, c.out_hour_pt[r, t], c.ret_hour_pt[r, t], c.duration_pt[r, t], busy)
    leg = legs(case, r, ORIGIN, DESTINATION, case.settings.fare_class[t])
    return nested(case, r, leaves(case, r, leg, D, DESTINATION, segment, extra=extra))[1], leg, X


def leaf_counts(case, result, rows=slice(None)):
    counts = np.zeros((7, len(case.settings.pairs)))
    n = len(case.settings.periods)
    pair_index = np.zeros((n, n), int)
    pair_index[np.triu_indices(n)] = np.arange(len(case.settings.pairs))
    pair = pair_index[result["out_period"][rows], result["ret_period"][rows]]
    np.add.at(counts, (result["mode"][rows], pair), 1)
    return counts


def test_shares_match_the_nested_logit(case):
    extra = np.zeros(7)
    extra[terms.WALK_TRANSIT], extra[terms.WALK] = 0.4, -0.3
    result = simulate(case, (0,), N, person_terms=np.tile(extra, (N, 1)), expected=True)
    probabilities, leg, X = analytic(case, 0, extra=extra)
    assert np.all(probabilities.sum(axis=1)[[0, 1, 2, 3, 4, 5]] > 0.01) and probabilities[terms.BIKE].sum() == 0
    assert_shares(leaf_counts(case, result), probabilities)

    np.testing.assert_allclose(result["expected_mode"][0] / N, probabilities.sum(axis=1), rtol=1e-6)
    np.testing.assert_allclose(result["expected_pair"][0] / N, probabilities.sum(axis=0), rtol=1e-6)
    assert not result["expected_mode"][1:].any()

    mode, p, q = result["mode"], result["out_period"], result["ret_period"]
    lot_scale = case.coefficients.lot_scale[0]
    # Outbound and return hours: the probability of each period pair, shared among its hour pairs
    hours = case.settings.hour_period
    hour_pairs = np.zeros((24, 24))
    for k, (i, j) in enumerate(case.settings.pairs):
        cell = np.where(np.outer(hours == i, hours == j), X, -np.inf)
        hour_pairs += probabilities[:, k].sum() * np.exp(cell - lse(cell.ravel()))
    np.testing.assert_allclose(result["expected_out_hour"][0] / N, hour_pairs.sum(axis=1), rtol=1e-6)
    np.testing.assert_allclose(result["expected_ret_hour"][0] / N, hour_pairs.sum(axis=0), rtol=1e-6)
    # Lot use: the probability of park-and-ride in each period pair, shared among the lots
    i, j = case.settings.pairs.T
    u = (leg.lot_out[:, i] + leg.lot_ret[:, j]) / lot_scale
    np.testing.assert_allclose(
        result["expected_lot_use"][leg.lots] / N, np.exp(u - lse(u)) @ probabilities[terms.PNR], rtol=1e-6
    )
    assert not np.delete(result["expected_lot_use"], leg.lots).any()
    # Stations: conditional MNL given the period, averaged over the periods drawn
    park, kiss = mode == terms.PNR, mode == terms.KNR
    for chosen, rows, utilities, periods in (
        (result["pnr_lot"], park, lambda i, j: leg.lot_out[:, i] + leg.lot_ret[:, j], (p, q)),
        (result["knr_out_station"], kiss, lambda i, j: leg.knr_out[:, i], (p, q)),
        (result["knr_ret_station"], kiss, lambda i, j: leg.knr_ret[:, j], (p, q)),
    ):
        stations = leg.lots if rows is park else leg.drops
        total = np.zeros(len(stations))
        for (i, j), count in Counter(zip(periods[0][rows], periods[1][rows], strict=True)).items():
            u = utilities(i, j) / lot_scale
            total += count * np.exp(u - lse(u))
        assert np.all(total > 100)
        assert_shares(np.array([(chosen[rows] == s).sum() for s in stations]), total / rows.sum())
        assert (chosen[~rows] == -1).all()

    # Hour pairs: conditional MNL within the period pair
    h1, h2 = result["out_hour"], result["ret_hour"]
    assert np.array_equal(hours[h1], p) and np.array_equal(hours[h2], q) and np.all(h2 >= h1)
    counts, expected = np.zeros((24, 24)), np.zeros((24, 24))
    np.add.at(counts, (h1, h2), 1)
    for (i, j), count in Counter(zip(p, q, strict=True)).items():
        cell = np.where(np.outer(hours == i, hours == j), X, -np.inf)
        expected += count * np.exp(cell - lse(cell.ravel()))
    assert_shares(counts, expected / N)


def test_zone_fares_match_enumeration(tmp_path):
    case = make_case(tmp_path, n_zones=75, n_stations=4)  # more zones than a block of destinations
    rng = np.random.default_rng(2)
    zone = rng.integers(0, 3, 75, np.int32)
    zone[[ORIGIN, DESTINATION]] = 0, 1
    tables = rng.uniform(0, 8, (len(case.settings.fares), 3, 3))  # by fare class, and not symmetric
    case.zone_fares = ZoneFares(tables, zone, np.array([2, 1, 0, 1], np.int32))
    out = kernel_logsums(case)
    for o, r, d in rng.integers(0, (75, out.shape[1], 75), (60, 3)):
        np.testing.assert_allclose(out[o, r, :, d], reference_logsum(case, r, o, d), rtol=0, atol=2e-5)
    result = simulate(case, (0,), 1, expected=True)  # one tour: its expected outputs are its probabilities
    probabilities = analytic(case, 0)[0].sum(axis=1)
    assert np.all(probabilities[[terms.WALK_TRANSIT, terms.PNR, terms.KNR]] > 1e-4)
    np.testing.assert_allclose(result["expected_mode"][0], probabilities, rtol=1e-6)


def test_tours_of_a_person_do_not_overlap(case):
    purposes = (0, 3, 3, 5)
    result = simulate(case, purposes, 100_000, expected=True)
    h1, h2 = (result[name].reshape(-1, 4) for name in ("out_hour", "ret_hour"))
    made = result["mode"].reshape(-1, 4) >= 0
    for later in range(1, 4):
        for earlier in range(later):
            both = made[:, later] & made[:, earlier]
            overlap = (h1[:, later] < h2[:, earlier]) & (h1[:, earlier] < h2[:, later])
            assert not (both & overlap).any()
    assert made[:, 0].all()

    # The second tour of persons whose first tour took the most common hours
    a, b = Counter(zip(h1[:, 0], h2[:, 0], strict=True)).most_common(1)[0][0]
    persons = np.flatnonzero((h1[:, 0] == a) & (h2[:, 0] == b))
    assert len(persons) > 2000
    probabilities, _, _ = analytic(case, 3, busy=[(a, b)])
    assert_shares(leaf_counts(case, result, persons * 4 + 1), probabilities)
    # Expected outputs include the time windows of the simulated earlier tours
    share = np.bincount(result["mode"][result["mode"] >= 0], minlength=7) / len(result["mode"])
    np.testing.assert_allclose(result["expected_mode"].sum(axis=0) / len(result["mode"]), share, atol=0.004)
    for name in ("out_hour", "ret_hour"):
        share = np.bincount(result[name][result["mode"] >= 0], minlength=24) / len(result["mode"])
        np.testing.assert_allclose(result[f"expected_{name}"].sum(axis=0) / len(result["mode"]), share, atol=0.004)


def test_period_definition_does_not_change_shares(case, tmp_path):
    source, results = case, []
    for n in (1, 8, 24):
        case = make_case(tmp_path / str(n), periods=[(f"p{i}", (3 + i * 24 // n) % 24, "peak") for i in range(n)])
        for name in ("road", "road_zs", "road_sz", "transit", "transit_zs", "transit_sz"):
            getattr(case.skims, name)[:] = getattr(source.skims, name)[0]  # the same level of service all day
        case.skims.active[:] = source.skims.active
        case.stations, case.coefficients = source.stations, source.coefficients
        # one tour each: its expected outputs are the probabilities, whatever the draws
        tours = [simulate(case, (r,), 1, expected=True) for r in range(len(case.settings.purposes))]
        sums = {name: np.sum([t[name] for t in tours], axis=0) for name in tours[0] if name.startswith("expected")}
        del sums["expected_pair"]
        results.append(sums | {"logsums": kernel_logsums(case)})

    assert results[0]["expected_lot_use"].sum() > 0.1
    np.testing.assert_allclose(results[0]["expected_mode"].sum(axis=1), 1)
    for result in results[1:]:
        for name, values in result.items():
            rtol, atol = (0, 2e-5) if name == "logsums" else (1e-10, 0)
            np.testing.assert_allclose(values, results[0][name], rtol, atol, err_msg=name)


def test_threads_availability_and_consistency(case):
    purposes = (0, 3, 5)
    base = simulate(case, purposes, 20_000, expected=True)
    try:
        _rng.set_num_threads(1)
        single = simulate(case, purposes, 20_000, expected=True)
    finally:
        _rng.set_num_threads(0)
    for name, values in base.items():
        np.testing.assert_array_equal(single[name], values, err_msg=name)
    assert base["expected_lot_use"].sum() > 0
    np.testing.assert_array_equal(simulate(case, purposes, 20_000)["expected_lot_use"], base["expected_lot_use"])

    for kwargs in ({"segment": 0}, {"can_drive": np.zeros(60_000, bool)}):
        mode = simulate(case, purposes, 20_000, **kwargs)["mode"]
        assert not np.isin(mode, [terms.CAR_DRIVER, terms.PNR, terms.BIKE]).any() and (mode >= 0).any()

    # A better mode only takes tours from the others, and leaves its own tours where they were
    before = simulate(case, (0,), 50_000)
    asc = case.coefficients.asc.copy()
    try:
        case.coefficients.asc[:, :, terms.WALK_TRANSIT] += 0.5
        after = simulate(case, (0,), 50_000)
    finally:
        case.coefficients.asc[:] = asc
    changed = np.any([before[name] != after[name] for name in before if not name.startswith("expected")], axis=0)
    assert changed.any()
    assert (after["mode"][changed] == terms.WALK_TRANSIT).all()
    assert (before["mode"][changed] != terms.WALK_TRANSIT).all()


# Lots and station pairs are alternatives of the one maximisation: a worse station loses its own tours only, a better
# one only attracts tours, and a closed lot moves only the tours that parked there
def test_a_change_at_one_station_moves_only_its_own_tours(case):
    station = 0  # a lot and a drop-off point, as is station 1
    skims, capacity = case.skims, case.stations.capacity
    ivt = skims.transit_sz[:, 0, station].copy(), skims.transit_zs[:, 0, :, station].copy()

    def run(minutes=0, closed=False):
        skims.transit_sz[:, 0, station], skims.transit_zs[:, 0, :, station] = ivt[0] + minutes, ivt[1] + minutes
        capacity[station] = 0 if closed else 100
        result = simulate(case, (0,), 50_000)
        del result["expected_lot_use"]
        return result

    def uses(result, names=("pnr_lot", "knr_out_station", "knr_ret_station")):
        return np.any([result[name] == station for name in names], axis=0)

    try:
        before, worse, better, closed = run(), run(10), run(-4), run(closed=True)
    finally:
        run()
    for after, movers in ((worse, uses(before)), (better, uses(better)), (closed, uses(before, ["pnr_lot"]))):
        changed = np.any([before[name] != after[name] for name in before], axis=0)
        assert changed.any() and movers[changed].all()
    for mode in (terms.PNR, terms.KNR):
        assert ((before["mode"] == mode) & ~uses(before)).any()


def test_no_available_mode(case):
    unreachable = SimpleNamespace(**vars(case))
    unreachable.skims = empty_skims(case.settings, 5, 3)  # nothing connected
    result = simulate(unreachable, (0, 3), 10, expected=True)
    for name, values in result.items():
        assert np.all(values == (0 if name.startswith("expected") else -1)), name
