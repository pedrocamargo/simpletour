"""The departure-time and mode kernels against a brute-force nested logit, written out in numpy for any mode table."""

import copy
import dataclasses
import shutil
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml
from region import CAR_DRIVER, FILES, KNR, LANDUSE_COLUMNS, PNR, WALK, WALK_TRANSIT, assert_shares

from simpletour import _terms as terms
from simpletour._data.centroids import Stations
from simpletour._data.containers import Tours
from simpletour._data.landuse import LandUse
from simpletour._data.modes import load_modes
from simpletour._data.settings import ZoneFares, load_coefficients, load_settings
from simpletour._data.skims import SkimStore
from simpletour._engine import _departure_mode, _rng
from simpletour._steps import common, departure_mode
from simpletour._steps.departure_mode import station_candidates

PERIODS = (("early", 3, "offpeak"), ("am", 7, "peak"), ("midday", 10, "offpeak"), ("pm", 15, "peak"))
SEGMENTS = ((0, True), (1, True), (2, True), (1, False), (2, False))  # the logsum segments: car sufficiency, can drive
PARKED = ("park_and_ride", "bike_and_ride")  # the kinds that leave a vehicle at the station
STATION_ACCESS = (*PARKED, "kiss_and_ride")
# The arrays by tour that the tour kernels take, in order
TOUR_ARRAYS = (
    "person_id",
    "purpose",
    "instance",
    "origin",
    "destination",
    "person_type",
    "segment",
    "can_drive",
    "band",
    "person_terms",
)

# A tree of three levels below the root, with modes hanging from the root, three transit groups, two park-and-ride
# modes with lots of their own, two kiss-and-ride modes, two bike-and-ride modes, one with bike spaces and one on an
# e-bike's speed and range without a limit, and an e-bike with its own speed and range. The station-access modes are
# among the others, and each has candidates of its own.
TREE = """
modes:
  car_driver:    {kind: car_driver, nest: car}
  bus:           {kind: transit, code: 11, transit_group: bus, nest: transit}
  park_and_ride: {kind: park_and_ride, transit_group: rail, nest: rail_access, candidates: 3}
  car_passenger: {kind: car_passenger, nest: root}
  light_rail:    {kind: transit, code: 12, transit_group: light_rail, nest: rail_based}
  kiss_and_ride: {kind: kiss_and_ride, transit_group: rail, nest: rail_access, candidates: 2}
  rail:          {kind: transit, code: 13, transit_group: rail, nest: rail_based}
  walk:          {kind: walk, nest: active}
  bus_park:      {kind: park_and_ride, code: 15, transit_group: bus, nest: transit, candidates: 2}
  ebike:         {kind: bike, code: 14, nest: root, speed_kmh: 22.0, max_km: 30.0}
  bike:          {kind: bike, nest: active}
  tram_kiss:     {kind: kiss_and_ride, code: 16, transit_group: light_rail, nest: rail_based, candidates: 3}
  bike_and_ride: {kind: bike_and_ride, transit_group: rail, nest: rail_access, candidates: 3, capacity: bike_spaces}
  ebike_bus:     {kind: bike_and_ride, code: 17, transit_group: bus, nest: transit, candidates: 2, speed_kmh: 22.0,
                  max_km: 8.0}
nests:
  car: {}
  transit: {}
  rail_based: {parent: transit, code: 3}
  rail_access: {parent: rail_based, code: 4}
  active: {}
"""
GROUPS = ("bus", "light_rail", "rail")
# Each station-access mode's stations, of which it considers its candidates
SERVED = {
    "park_and_ride": [0, 1, 2, 3],
    "kiss_and_ride": [0, 2, 4],
    "bus_park": [1, 3, 4],
    "tram_kiss": [1, 2, 3, 4],
    "bike_and_ride": [0, 1, 3, 4],
    "ebike_bus": [1, 2, 4],
}


def fill_skims(skims: SkimStore, rng: np.random.Generator) -> None:
    """Random level of service, some unavailable"""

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

    for block in (skims._road, skims._road_zs, skims._road_sz):
        fill_road(block)
    for block in (skims._transit, skims._transit_zs, skims._transit_sz):
        fill_transit(block)
    skims._active[:] = rng.uniform(0.3, 9.0, skims._active.shape)  # some beyond the walk limit
    for block in (skims._bike_zs, skims._bike_sz):  # to and from the stations, some beyond the ranges of bike-and-ride
        if block is not None:
            block[:] = rng.uniform(0.5, 25.0, block.shape)
            block[rng.random(block.shape) < 0.1] = np.inf  # no bike path


def make_case(folder, n_zones=5, n_stations=3, seed=7, periods=PERIODS):
    """Today's modes but bike in the test region's coefficients, 4 periods on 2 transit periods, three fares by person
    type, skims random, some unavailable"""
    rng = np.random.default_rng(seed)
    folder = shutil.copytree(FILES, folder / "case")
    config = yaml.safe_load((folder / "settings.yml").read_text())
    config["periods"] = [{"name": name, "start": start, "transit_period": tp} for name, start, tp in periods]
    config["transit_periods"] = ["peak", "offpeak"]
    config["skims"]["reference_period"] = periods[len(periods) // 2][0]
    del config["modes"]["bike"]
    config["modes"]["pnr"]["candidates"], config["modes"]["knr"]["candidates"] = 3, 2
    config["skims"]["fare"]["person_type"] = {
        "retired": {"base": 0.0, "per_extra_boarding": 0.0, "per_km": 0.0},
        "university_student": {"base": 0.8, "per_km": 0.2},
    }
    (folder / "settings.yml").write_text(yaml.safe_dump(config, sort_keys=False))
    path = folder / "coefficients" / "departure_mode.yml"
    data = yaml.safe_load(path.read_text())
    del data["constants"]["all"]["bike"]
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    columns = {name: rng.uniform(0, 10, n_zones) for name in LANDUSE_COLUMNS}
    pd.DataFrame({"zone_id": np.arange(1, n_zones + 1)} | columns).to_parquet(folder / "landuse.parquet")

    settings = load_settings(folder / "settings.yml")
    landuse = LandUse.read(settings.landuse_sources)
    coefficients = load_coefficients(settings, landuse).departure_mode
    coefficients.mode_terms[:, terms.MODE_TERMS.index("passenger_cost_share")] = 0.3
    coefficients.asc[:, :, [PNR, KNR]] = [-0.5, 0.0]
    for term in ("out_hour", "ret_hour", "duration"):  # person types differ from the purpose level
        getattr(coefficients, f"{term}_pt")[:] += rng.uniform(-0.5, 0.5, getattr(coefficients, f"{term}_pt").shape)

    skims = empty_skims(settings, n_zones, n_stations)
    fill_skims(skims, rng)
    stations = Stations(
        centroid_id=np.arange(n_stations, dtype=np.int64) + 1001,
        index=np.arange(n_zones, n_zones + n_stations, dtype=np.int32),
        capacity=np.full(n_stations, 100.0),
        daily_cost=rng.uniform(1, 6, n_stations),
        shadow_price=-rng.uniform(0, 1, n_stations),
        # one station is kiss-and-ride only, so lot candidates are padded
        serves={"pnr": np.arange(n_stations) != 2, "knr": np.ones(n_stations, bool)},
    )
    stations.set_mode_candidates(settings._mode_table, skims._road_zs[0, 0])  # all -1 without stations
    return SimpleNamespace(
        settings=SimpleNamespace(**vars(settings)),
        coefficients=coefficients,
        skims=skims,
        stations=stations,
        candidates=station_candidates(stations, settings._mode_table),
        parking=landuse.column("parking_cost"),
        zone_fares=None,
        hourly=None,  # the hourly parking charge, (rate, cap) by zone
        free_share=None,  # (purposes, zones), who parks free
        band_scale=None,  # (purposes, VoT bands), the income factors of the logsums
        zone_terms=None,  # (purposes, modes, zones), the utility of each mode by destination in the logsums
        distance_terms=None,  # {mode's row: (zones, zones)}, its utility by origin and destination in the logsums
    )


def empty_skims(settings, n_zones: int, n_stations: int, groups=("transit",), bike=False) -> SkimStore:
    names = [period.name for period in settings.periods]
    index = np.arange(n_zones, n_zones + n_stations)
    return SkimStore(
        np.arange(n_zones + n_stations),
        n_zones,
        index,
        names,
        settings.transit_periods,
        settings._transit_period_of,
        transit_groups=groups,
        bike_to_stations=bike,
    )


def make_tree_case(folder, n_zones=6, seed=11):
    """The modes of TREE on the coefficients of `make_case`: the three fare classes have a fare on each group, the lots
    of the parked modes differ in daily cost, price and capacity, and every station-access mode has random candidates
    among the stations that it serves"""
    case = make_case(folder, n_zones=n_zones, n_stations=5, seed=seed)
    rng = np.random.default_rng(seed)
    layout = yaml.safe_load(TREE)
    table = load_modes(layout["modes"], layout["nests"], "tree", GROUPS, case.settings._los_params)
    # fare class, group: base, per extra boarding, per km
    fares = [
        [[2.0, 0.5, 0.05], [2.5, 0.0, 0.08], [3.4, 0.0, 0.11]],
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.7, 0.0, 0.055]],
        [[0.8, 0.2, 0.0], [2.5, 0.3, 0.02], [0.9, 0.0, 0.2]],
    ]
    case.settings = SimpleNamespace(**vars(case.settings) | {"_mode_table": table, "_fares": np.array(fares)})
    n_purposes, n_modes = len(case.settings.purposes), len(table.names)
    asc = rng.uniform(-1.0, 1.0, (n_purposes, terms.N_SEGMENTS, n_modes))
    nest_scale = np.tile([0.8, 0.85, 0.7, 0.6, 0.8], (n_purposes, 1))  # car, transit, rail_based, rail_access, active
    shifts = np.zeros((n_purposes, n_modes, 24))  # none
    case.coefficients = dataclasses.replace(
        case.coefficients,
        asc=asc,
        nest_scale=nest_scale,
        out_hour_mode=shifts,
        ret_hour_mode=shifts,
        duration_mode=shifts,
    )
    case.skims = empty_skims(case.settings, n_zones, 5, GROUPS, bike=True)
    fill_skims(case.skims, rng)
    # The lots of the parked modes in table order: park_and_ride, bus_park, bike_and_ride, with a closed bike park, and
    # ebike_bus, which has no limit and no cost
    capacity = np.array([[100, 100, 0, 100, 100], [100, np.inf, 100, 100, 100], [50, 50, 50, 0, 50], [np.inf] * 5])
    daily_cost, shadow_price = rng.uniform(1, 6, (4, 5)), -rng.uniform(0, 1, (4, 5))
    daily_cost[3] = shadow_price[3] = 0.0
    lots = {"capacity": capacity, "daily_cost": daily_cost, "shadow_price": shadow_price}
    case.stations = dataclasses.replace(case.stations, **lots)

    def candidates(name, k):
        if name not in SERVED:
            return None
        chosen = np.array([rng.permutation(SERVED[name])[:k] for _ in range(n_zones)], np.int32)
        chosen[1, -1] = -1  # padded
        return chosen

    case.candidates = [candidates(name, k) for name, k in zip(table.names, table.candidates, strict=True)]
    return case


def with_zone_fares(case):
    """The case with fares between three fare zones on the two rail groups, by fare class, and none on the bus"""
    rng = np.random.default_rng(3)
    fare = rng.uniform(0, 6, (len(case.settings._fares), len(GROUPS), 3, 3))
    fare[:, 0] = 0.0
    zone = rng.integers(0, 3, case.skims._road.shape[-1]).astype(np.int32)
    station = rng.integers(0, 3, case.skims._road_zs.shape[-1]).astype(np.int32)
    return SimpleNamespace(**vars(case) | {"zone_fares": ZoneFares(fare, zone, station)})


def with_parking(case):
    """The case with an hourly charge, with and without a cap, at every zone but one, and free parking for a share of
    the car drivers of two purposes at some zones, all of them at one"""
    rng = np.random.default_rng(8)
    n_zones = case.skims._road.shape[-1]
    rate = rng.uniform(0.3, 1.5, n_zones)
    cap = np.where(rng.random(n_zones) < 0.5, rng.uniform(1.0, 8.0, n_zones), np.inf)
    rate[1], rate[3], cap[3] = 0.0, 0.8, 5.0  # zone 3, the tours' destination: the cap limits the longest stays
    free_share = np.zeros((len(case.coefficients.time_scale), n_zones))
    free_share[:2] = rng.uniform(0, 1, (2, n_zones))
    free_share[0, 0], free_share[0, 2] = 0.0, 1.0
    return SimpleNamespace(**vars(case) | {"hourly": (rate, cap), "free_share": free_share})


# ---- Reference: one (purpose, origin, destination) at a time, every alternative enumerated ----


def lse(x, axis=None):
    x = np.asarray(x, float)
    return np.logaddexp.reduce(x, axis=axis) if x.size else -np.inf  # ty: ignore[no-matching-overload]


def pay(case, r, band, factor, paid, km):
    """The utility of paying `paid` on a leg of `km` of road, of a tour or band with the income factor `factor`"""
    c = utility_terms(case.coefficients, r, band)
    if not (c["log_cost"] or c["cost_income_elasticity"] or c["cost_distance_elasticity"]):
        return c["cost"] * paid
    damp = 1.0
    if c["cost_distance_elasticity"]:
        damp = (np.maximum(km, c["cost_distance_minimum"]) / c["cost_distance_reference"]) ** -c[
            "cost_distance_elasticity"
        ]
        damp = np.where(np.isfinite(km), damp, 1.0)
    paid = np.minimum(paid, 1e30)
    return factor * damp * (c["cost"] * paid + c["log_cost"] * np.log1p(paid))


def once(case, r, band, factor, o, d, paid):
    """That of a payment once a tour, whose distance is from home to the destination in the reference period"""
    return pay(case, r, band, factor, paid, case.skims._road[case.settings._reference_index, 1, o, d])


def parking_charge(case, r, o, d, band, factor=1.0):
    """The utility of the hourly charge of zone d by the hours from the outbound to the return departure, (24,); 0
    where there is none"""
    if case.hourly is None:
        return np.zeros(24)
    share = utility_terms(case.coefficients, r, band)["parking_share"]
    rate, cap = case.hourly
    return once(case, r, band, factor, o, d, share * np.minimum(rate[d] * np.maximum(np.arange(24), 1), cap[d]))


def departure_terms(case, r, out, ret, duration, busy=()):
    """D[p, q] over the hour pairs that don't overlap the busy tours, and their utilities / time_scale (24, 24)"""
    hours, n = case.settings._hour_period, len(case.settings.periods)
    time_scale = case.coefficients.time_scale[r]
    D = np.full((n, n), -np.inf)
    X = np.full((24, 24), -np.inf)
    for h1 in range(24):
        for h2 in range(h1, 24):
            if not any(h1 < b and a < h2 for a, b in busy):
                X[h1, h2] = (out[h1] + ret[h2] + duration[h2 - h1]) / time_scale
                D[hours[h1], hours[h2]] = np.logaddexp(D[hours[h1], hours[h2]], X[h1, h2])
    return time_scale * D, X


def by_mode_terms(case, r, out, ret, duration, busy=()):
    """departure_terms of each mode of the table, with its shifts of the hour terms: D (M, P, P), X (M, 24, 24)"""
    c = case.coefficients
    each = [
        departure_terms(
            case,
            r,
            out + c.out_hour_mode[r, m],
            ret + c.ret_hour_mode[r, m],
            duration + c.duration_mode[r, m],
            busy,
        )
        for m in range(c.out_hour_mode.shape[1])
    ]
    D, X = (np.stack(values) for values in zip(*each, strict=True))
    return D, X


def kinds(case):
    return [terms.KINDS[kind] for kind in case.settings._mode_table.kind]


def utility_terms(coefficients, r, band):
    """The utility terms of purpose r with the cost of a VoT band"""
    return dict(zip(terms.MODE_TERMS, coefficients.mode_terms[r], strict=True)) | {
        "cost": coefficients.cost_by_band[r, band]
    }


def legs(case, r, o, d, fare_class, band=0, factor=1.0):
    """The legs of every mode of the table at the fares of a fare class and the cost of a VoT band, by period: out and
    ret (P,) of a direct mode; a station-access mode's candidate stations from o and its legs through each, (stations,
    P), with the cost of a parked mode's lot on the way back"""
    table, skims, stations = case.settings._mode_table, case.skims, case.stations
    c = utility_terms(case.coefficients, r, band)
    operating = dict(zip(terms.LOS_PARAMS, case.settings._los_params, strict=True))["operating_cost_per_km"]
    n_fares, n_groups = len(case.settings._fares), len(skims.transit_groups)
    fares = np.reshape(case.settings._fares, (n_fares, n_groups, 3))
    if case.zone_fares is None:  # one fare zone, with nothing to pay within it
        between = np.zeros((n_fares, n_groups, 1, 1))
        zone, station_zone = np.zeros(skims._road.shape[-1], int), np.zeros(skims._road_zs.shape[-1], int)
    else:
        n = case.zone_fares.fare.shape[-1]
        between = np.reshape(case.zone_fares.fare, (n_fares, n_groups, n, n))
        zone, station_zone = case.zone_fares.zone, case.zone_fares.station
    is_parked = np.isin(table.kind, [terms.KINDS.index(kind) for kind in PARKED])
    parked = np.cumsum(is_parked) - 1  # the row of a mode's lots
    lots = (int(is_parked.sum()), skims._road_zs.shape[-1])
    daily_cost, capacity = np.broadcast_to(stations.daily_cost, lots), np.broadcast_to(stations.capacity, lots)
    shadow_price = np.broadcast_to(stations.shadow_price, lots)

    # The road km from home to d and back, by period, which damp what the legs pay
    km_out, km_ret = skims._road[:, 1, o, d].astype(float), skims._road[:, 1, d, o].astype(float)

    # The utility of legs whose skims are in the first axis: a car's time, km and toll, of which the traveller pays
    # `share`; transit on group g, between fare zones a and b
    def car(values, time_coefficient, share, leg_km):
        time, km, toll = values.astype(float)
        with np.errstate(invalid="ignore"):
            u = time_coefficient * time + pay(case, r, band, factor, share * (operating * km + toll), leg_km)
        return np.where(np.isfinite(time), u, -np.inf)

    def transit(values, road_km, g, a, b, leg_km):
        ivt, wait, walk, boardings = values.astype(float)
        base, per_extra_boarding, per_km = fares[fare_class, g]
        fare = base + between[fare_class, g, a, b] + per_extra_boarding * np.maximum(boardings - 1, 0)
        fare = fare + per_km * np.where(np.isfinite(road_km), road_km, 0.0)
        time = c["transit_ivt"] * ivt + c["transit_wait"] * wait + c["transit_walk"] * walk
        money = pay(case, r, band, factor, fare, leg_km)
        return np.where(boardings > 0, time + c["transit_boarding"] * (boardings - 1) + money, -np.inf)

    # A walk or bike leg of km at the speed of mode m, within its range
    def active(km, kind, m):
        km = np.asarray(km, float)
        return np.where(km <= table.max_km[m], c[f"{kind}_time"] * 60 * km / table.speed_kmh[m], -np.inf)

    result = []
    for m, kind in enumerate(kinds(case)):
        g = table.transit[m]
        t = g * len(skims.transit_periods) + skims._transit_period_of  # the mode's transit skims of each period
        if kind in STATION_ACCESS:
            at = case.candidates[m][o][case.candidates[m][o] >= 0]
            sz = skims._transit_sz[t][:, :, at, d].transpose(1, 2, 0)  # (skim, station, period)
            zs = skims._transit_zs[t][:, :, d, at].transpose(1, 2, 0)
            to_d = transit(sz, skims._road_sz[:, 1, at, d].T, g, station_zone[at, None], zone[d], km_out)
            from_d = transit(zs, skims._road_zs[:, 1, d, at].T, g, zone[d], station_zone[at, None], km_ret)
            if kind == "bike_and_ride":  # by bike to the station, the same in every period
                out = active(skims._bike_zs[o, at], "bike", m)[:, None] + to_d
                ret = active(skims._bike_sz[at, o], "bike", m)[:, None] + from_d
            else:
                share = 1.0 if kind == "park_and_ride" else 0.0  # the passenger of kiss-and-ride pays nothing
                out = car(skims._road_zs[:, :, o, at].transpose(1, 2, 0), c["access_car_time"], share, km_out) + to_d
                ret = car(skims._road_sz[:, :, at, o].transpose(1, 2, 0), c["access_car_time"], share, km_ret) + from_d
            if kind in PARKED:
                a = parked[m]
                lot = once(case, r, band, factor, o, d, daily_cost[a, at]) + shadow_price[a, at]
                ret += np.where(capacity[a, at] > 0, lot, -np.inf)[:, None]
            result.append(SimpleNamespace(stations=at, out=out, ret=ret))
            continue
        both = []
        for a, b, leg_km in ((o, d, km_out), (d, o, km_ret)):
            road = skims._road[:, :, a, b].T
            if kind == "car_driver":
                both.append(car(road, c["car_time"], 1.0, leg_km))
            elif kind == "car_passenger":
                both.append(car(road, c["car_passenger_time"], c["passenger_cost_share"], leg_km))
            elif kind == "transit":
                both.append(transit(skims._transit[t][:, :, a, b].T, road[1], g, zone[a], zone[b], leg_km))
            else:  # walk or bike, at the mode's speed and within its range
                both.append(active(np.full(len(road[0]), skims._active[int(kind == "bike"), a, b]), kind, m))
        result.append(SimpleNamespace(out=both[0], ret=both[1]))
    return result


def leaves(case, r, leg, D, d, segment, can_drive=True, extra=None, band=0, D_car=None, free=False, o=None, factor=1.0):
    """The utility of every (mode, period pair) leaf, (M, pairs), and below the leaves of a station-access mode, by
    mode, the utilities of its alternatives, (alternatives, pairs): each lot of a parked mode, each (outbound, return)
    station pair of a kiss-and-ride mode. extra: utility by mode, from person terms. D and D_car, the departure terms of
    a car driver with an hourly charge: by mode. free: the car driver pays no parking. o and factor: the origin, ORIGIN
    without, and the income factor of the tour or band"""
    coefficients = case.coefficients
    lot_scale = coefficients.lot_scale[r]
    c = utility_terms(coefficients, r, band)
    constant = coefficients.asc[r, segment] + (0.0 if extra is None else extra)
    kind = np.array(kinds(case))
    if not free:
        o = ORIGIN if o is None else o
        constant[kind == "car_driver"] += once(case, r, band, factor, o, d, c["parking_share"] * case.parking[d])
    if segment == 0 or not can_drive:
        constant[np.isin(kind, ["car_driver", "park_and_ride"])] = -np.inf
    p, q = case.settings._pairs.T
    V, below = np.empty((len(kind), len(p))), {}
    for m in range(len(kind)):
        base = constant[m] + (D_car if kind[m] == "car_driver" and D_car is not None else D)[m][p, q]
        if kind[m] in PARKED:
            below[m] = base + leg[m].out[:, p] + leg[m].ret[:, q]
        elif kind[m] == "kiss_and_ride":
            below[m] = base + (leg[m].out[:, None, p] + leg[m].ret[None, :, q]).reshape(-1, len(p))
        else:
            V[m] = base + leg[m].out[p] + leg[m].ret[q]
            continue
        V[m] = lot_scale * lse(below[m] / lot_scale, axis=0)
    return V, below


def nested(case, r, V):
    """The root logsum and the probability of every leaf, through the nests of the table"""
    table = case.settings._mode_table
    time_scale, n_nests = case.coefficients.time_scale[r], len(table.nests)
    scale = np.append(case.coefficients.nest_scale[r], 1.0)  # of the nests, and of the root last: nest -1
    mode = time_scale * lse(V / time_scale, axis=1)  # each mode's inclusive value
    value = np.empty(n_nests + 1)
    for n in range(n_nests - 1, -2, -1):  # the nests, children before parents, then the root
        children = np.append(mode[table.nest == n], value[:n_nests][table.nest_parent == n])
        value[n] = scale[n] * lse(children / scale[n])
    reach = np.ones(n_nests + 1)  # the probability of each nest, parents first
    with np.errstate(invalid="ignore"):
        for n, up in enumerate(table.nest_parent):
            reach[n] = reach[up] * np.exp((value[n] - value[up]) / scale[up])
        p_mode = reach[table.nest] * np.exp((mode - value[table.nest]) / scale[table.nest])
        p_pair = np.exp((V - mode[:, None]) / time_scale)
    return value[-1], np.nan_to_num(p_mode[:, None] * p_pair)


def reference_logsum(case, r, o, d):
    """Destination logsum for the three car sufficiencies, then 1 and 2 for persons who can't drive, by VoT band and
    fare class"""
    c = case.coefficients
    D, _ = by_mode_terms(case, r, c.out_hour[r], c.ret_hour[r], c.duration[r])
    share = 0.0 if case.free_share is None else case.free_share[r, d]
    values = []
    for band in range(c.cost_by_band.shape[1]):
        factor = 1.0 if case.band_scale is None else case.band_scale[r, band]
        charge = parking_charge(case, r, o, d, band, factor)
        D_car, _ = by_mode_terms(case, r, c.out_hour[r], c.ret_hour[r], c.duration[r] + charge)
        for fare_class in range(len(case.settings._fares)):
            leg = legs(case, r, o, d, fare_class, band, factor)
            for segment, can_drive in SEGMENTS:
                extra = None if case.zone_terms is None else case.zone_terms[r, :, d]
                if case.distance_terms:
                    extra = np.zeros(len(kinds(case))) if extra is None else extra.copy()
                    for m, added in case.distance_terms.items():
                        extra[m] += added[o, d]
                arguments = (case, r, leg, D, d, segment, can_drive, extra)
                value = nested(case, r, leaves(*arguments, band=band, D_car=D_car, o=o, factor=factor)[0])[0]
                if share > 0:
                    free = nested(case, r, leaves(*arguments, band=band, free=True, o=o, factor=factor)[0])[0]
                    value = share * free + (1 - share) * value
                values.append(value)
    return values


def kernel_logsums(case):
    n_zones, n_bands = case.skims._road.shape[-1], case.coefficients.cost_by_band.shape[1]
    shape = (n_zones, len(case.coefficients.time_scale), 5 * len(case.settings._fares) * n_bands, n_zones)
    out = np.empty(shape, np.float32)
    _departure_mode.destination_logsums(
        case.skims,
        case.coefficients,
        case.stations,
        case.candidates,
        case.settings,
        case.parking,
        out,
        case.zone_fares,
        case.hourly,
        case.free_share,
        case.band_scale,
        case.zone_terms,
        distance_terms=case.distance_terms,
    )
    return out


def assert_matches_enumeration(case):
    out = kernel_logsums(case)
    expected = np.empty_like(out, float)
    for o, r, d in np.ndindex(out.shape[0], out.shape[1], out.shape[3]):
        expected[o, r, :, d] = reference_logsum(case, r, o, d)
    assert np.isfinite(expected).mean() > 0.9
    np.testing.assert_allclose(out, expected, rtol=1e-6, atol=2e-5)
    return out


@pytest.mark.parametrize("n_stations", [3, 0])
def test_destination_logsums_match_enumeration(tmp_path, n_stations):
    assert_matches_enumeration(make_case(tmp_path, n_stations=n_stations))


# exp(constant / nest scale) overflows single precision; segments without the car driver don't have its constant
@pytest.mark.parametrize(("mode", "constant"), [(KNR, 65.0), (CAR_DRIVER, 90.0)])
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
        table = np.tile([[0.0, cross], [cross, 0.0]], (len(case.settings._fares), 1, 1))
        case.zone_fares = ZoneFares(table, zone, station)
        return kernel_logsums(case)

    free, dear = logsums(0.0), logsums(100.0)
    assert_matches_enumeration(case)
    np.testing.assert_array_equal(dear[:3, ..., :3], free[:3, ..., :3])
    assert np.all(dear <= free)
    assert (dear[:3, ..., 3:] < free[:3, ..., 3:]).all()  # walk-transit and the stations' legs cross
    assert (dear[3:, ..., :3] < free[3:, ..., :3]).any()  # walk-transit crosses
    assert (dear[3:, ..., 3:] < free[3:, ..., 3:]).any()  # park-and-ride from a station in the other fare zone
    case.candidates = [None] * len(case.candidates)  # no station-access legs
    np.testing.assert_array_equal(logsums(100.0)[3:, ..., 3:], logsums(0.0)[3:, ..., 3:])


@pytest.fixture(scope="module")
def tree_case(tmp_path_factory):
    return make_tree_case(tmp_path_factory.mktemp("tree"))


@pytest.mark.parametrize("zone_fares", [False, True])
def test_logsums_of_any_tree_match_the_nested_logit(tree_case, zone_fares):
    assert_matches_enumeration(with_zone_fares(tree_case) if zone_fares else tree_case)


# ---- Tour simulation ----

N = 300_000
ORIGIN, DESTINATION, PERSON_TYPE = 0, 3, 2


def make_choosable(case):
    """Every mode available between the tested zones, through every station"""
    skims = case.skims
    for road in (skims._road, skims._road_zs, skims._road_sz):
        road[:, 0] = np.where(np.isfinite(road[:, 0]), road[:, 0], 20)
    for i, j in ((ORIGIN, DESTINATION), (DESTINATION, ORIGIN)):
        skims._transit[:, :, i, j] = [15, 5, 8, 2]
        skims._active[:, i, j] = 2.0
    for p, f in np.ndindex(skims._transit_sz.shape[:2]):
        skims._transit_sz[p, f, :, DESTINATION] = (10 + 3 * p, 3, 5, 1)[f]
        skims._transit_zs[p, f, DESTINATION, :] = (12, 4 + p, 5, 1)[f]
    if skims._bike_zs is not None:  # within the ranges of bike-and-ride
        skims._bike_zs[ORIGIN] = np.linspace(1.0, 6.0, skims._bike_zs.shape[1])
        skims._bike_sz[:, ORIGIN] = np.linspace(6.5, 2.0, skims._bike_sz.shape[0])


@pytest.fixture(scope="module")
def case(tmp_path_factory):
    case = make_case(tmp_path_factory.mktemp("tours"))
    make_choosable(case)  # with park-and-ride and kiss-and-ride worth choosing
    case.coefficients.asc[:, :, [PNR, KNR]] = [2.5, 0.0]
    return case


@pytest.fixture(scope="module")
def tree_tours(tmp_path_factory):
    case = make_tree_case(tmp_path_factory.mktemp("tree_tours"))
    make_choosable(case)
    # Constants, in the order of TREE, that give every mode a share of the tours between the tested zones
    case.coefficients.asc[:] = [0.0, 0.2, 4.6, -1.4, 2.6, 3.3, 3.0, 0.5, 1.8, -2.0, -1.9, 1.9, 4.0, 0.0]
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
        case.candidates,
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
        parking=case.hourly,
        **kwargs,
    )


def analytic(case, r, segment=2, busy=(), extra=None, band=0, factor=1.0):
    """A tour of the tested zones and person type: the probabilities of its leaves, (modes, pairs), and its legs, the
    utilities of its leaves and of the stations below them, and its hour pairs' utilities / time_scale, those of a car
    driver in X_car"""
    c, t = case.coefficients, PERSON_TYPE
    D, X = by_mode_terms(case, r, c.out_hour_pt[r, t], c.ret_hour_pt[r, t], c.duration_pt[r, t], busy)
    duration = c.duration_pt[r, t] + parking_charge(case, r, ORIGIN, DESTINATION, band, factor)
    D_car, X_car = by_mode_terms(case, r, c.out_hour_pt[r, t], c.ret_hour_pt[r, t], duration, busy)
    leg = legs(case, r, ORIGIN, DESTINATION, case.settings._fare_class[t], band, factor)
    arguments = {"extra": extra, "band": band, "D_car": D_car, "factor": factor}
    V, below = leaves(case, r, leg, D, DESTINATION, segment, **arguments)
    # X and X_car of the first mode, which has the purpose's hour terms in the cases without shifts
    return SimpleNamespace(
        probabilities=nested(case, r, V)[1], leg=leg, V=V, below=below, X=X[0], X_car=X_car[0], by_mode=(X, X_car)
    )


def pair_of(case, result, rows=slice(None)):
    n = len(case.settings.periods)
    index = np.zeros((n, n), int)
    index[np.triu_indices(n)] = np.arange(len(case.settings._pairs))
    return index[result["out_period"][rows], result["ret_period"][rows]]


def leaf_counts(case, result, rows=slice(None)):
    """The tours by (mode of the table, period pair)"""
    mode = result["mode"][rows]
    assert (mode >= 0).all()
    counts = np.zeros((len(case.settings._mode_table.names), len(case.settings._pairs)))
    np.add.at(counts, (mode, pair_of(case, result, rows)), 1)
    return counts


def assert_expected(case, result, tour, n):
    """The expected outputs of n tours like the analytic one: the sums of its probabilities by mode and period pair, and
    of parking at each lot by each parked mode"""
    probabilities = tour.probabilities
    np.testing.assert_allclose(result["expected_mode"][0] / n, probabilities.sum(axis=1), rtol=1e-6)
    assert not result["expected_mode"][1:].any()
    np.testing.assert_allclose(result["expected_pair"][0] / n, probabilities.sum(axis=0), rtol=1e-6)
    use = lot_use(case, tour)
    assert use.sum() > 0.05
    np.testing.assert_allclose(result["expected_lot_use"] / n, use, rtol=1e-6)


def lot_use(case, tour):
    """The probability of parking at each lot by each parked mode, (parked modes, S), of the analytic tour"""
    lot_scale, probabilities = case.coefficients.lot_scale[0], tour.probabilities
    parked = [m for m, kind in enumerate(kinds(case)) if kind in PARKED]
    use = np.zeros((len(parked), case.skims._road_zs.shape[-1]))
    for a, m in enumerate(parked):
        for k in np.flatnonzero(probabilities[m] > 0):
            share = np.exp((tour.below[m][:, k] - tour.V[m, k]) / lot_scale)
            use[a, tour.leg[m].stations] += probabilities[m, k] * share
    return use


def assert_station_draws(case, result, tour):
    """Below the period pair of its tour, a lot or an (outbound, return) station pair is drawn by the logit of their
    utilities at the lot scale; the tours of the other modes have none"""
    lot_scale = case.coefficients.lot_scale[0]
    pair = pair_of(case, result)
    for m, kind in enumerate(kinds(case)):
        rows = result["mode"] == m
        out, ret = result["out_station"][rows], result["ret_station"][rows]
        if kind not in STATION_ACCESS:
            assert (out == -1).all() and (ret == -1).all()
            continue
        at = tour.leg[m].stations
        position = np.full(case.skims._road_zs.shape[-1], -1)  # of each station among the candidates
        position[at] = np.arange(len(at))
        first, second = position[out], position[ret]
        assert rows.sum() > 1000 and (first >= 0).all() and (second >= 0).all()
        if kind in PARKED:
            assert np.array_equal(first, second)
        drawn = first if kind in PARKED else first * len(at) + second
        total = sum(
            count * np.exp((tour.below[m][:, k] - tour.V[m, k]) / lot_scale) for k, count in Counter(pair[rows]).items()
        )
        assert_shares(np.bincount(drawn, minlength=len(total)), total / rows.sum())


def test_shares_match_the_nested_logit(case):
    extra = np.zeros(6)
    extra[WALK_TRANSIT], extra[WALK] = 0.4, -0.3
    result = simulate(case, (0,), N, person_terms=np.tile(extra, (N, 1)), expected=True)
    tour = analytic(case, 0, extra=extra)
    assert np.all(tour.probabilities.sum(axis=1) > 0.01)
    assert_shares(leaf_counts(case, result), tour.probabilities)
    assert_expected(case, result, tour, N)
    assert_station_draws(case, result, tour)

    # Outbound and return hours: the probability of each period pair, shared among its hour pairs
    hours = case.settings._hour_period
    hour_pairs = np.zeros((24, 24))
    for k, (i, j) in enumerate(case.settings._pairs):
        cell = np.where(np.outer(hours == i, hours == j), tour.X, -np.inf)
        hour_pairs += tour.probabilities[:, k].sum() * np.exp(cell - lse(cell.ravel()))
    np.testing.assert_allclose(result["expected_out_hour"][0] / N, hour_pairs.sum(axis=1), rtol=1e-6)
    np.testing.assert_allclose(result["expected_ret_hour"][0] / N, hour_pairs.sum(axis=0), rtol=1e-6)

    # Hour pairs: conditional MNL within the period pair
    h1, h2, p, q = (result[name] for name in ("out_hour", "ret_hour", "out_period", "ret_period"))
    assert np.array_equal(hours[h1], p) and np.array_equal(hours[h2], q) and np.all(h2 >= h1)
    counts, expected = np.zeros((24, 24)), np.zeros((24, 24))
    np.add.at(counts, (h1, h2), 1)
    for (i, j), count in Counter(zip(p, q, strict=True)).items():
        cell = np.where(np.outer(hours == i, hours == j), tour.X, -np.inf)
        expected += count * np.exp(cell - lse(cell.ravel()))
    assert_shares(counts, expected / N)


@pytest.mark.parametrize("zone_fares", [False, True])
def test_tours_of_any_tree_match_the_nested_logit(tree_tours, zone_fares):
    case = with_zone_fares(tree_tours) if zone_fares else tree_tours
    extra = np.zeros(len(case.settings._mode_table.names))
    extra[[1, 9]] = 0.4, -0.3  # bus and the e-bike
    result = simulate(case, (0,), N, person_terms=np.tile(extra, (N, 1)), expected=True)
    tour = analytic(case, 0, extra=extra)
    assert np.all(tour.probabilities.sum(axis=1) > 0.01)
    assert_shares(leaf_counts(case, result), tour.probabilities)
    assert_expected(case, result, tour, N)
    assert_station_draws(case, result, tour)


# The bike leg reads the bike skims only: a station that they don't reach, or that lies beyond the mode's range, is
# never the lot of a bike-and-ride tour, though the car reaches it
def test_a_station_the_bike_skims_do_not_reach_is_never_chosen(tree_tours):
    case, table = SimpleNamespace(**vars(tree_tours)), tree_tours.settings._mode_table
    case.skims = copy.copy(case.skims)
    case.skims._bike_zs, case.skims._bike_sz = case.skims._bike_zs.copy(), case.skims._bike_sz.copy()
    bike, ebike = table.names.index("bike_and_ride"), table.names.index("ebike_bus")
    unreachable = case.candidates[bike][ORIGIN, 0]
    too_far = next(station for station in case.candidates[ebike][ORIGIN] if station != unreachable)
    case.skims._bike_zs[ORIGIN, unreachable] = np.inf  # no bike path there
    case.skims._bike_sz[too_far, ORIGIN] = table.max_km[ebike] + 0.5  # back from there beyond the e-bike's range
    assert np.isfinite(case.skims._road_zs[:, 0, ORIGIN, [unreachable, too_far]]).all()
    assert_matches_enumeration(case)
    result = simulate(case, (0,), N, expected=True)
    tour = analytic(case, 0)
    assert_shares(leaf_counts(case, result), tour.probabilities)
    assert_expected(case, result, tour, N)
    assert_station_draws(case, result, tour)
    parked = [m for m, kind in enumerate(kinds(case)) if kind in PARKED]
    for m, station in ((bike, unreachable), (ebike, too_far)):
        rows = result["mode"] == m
        assert rows.sum() > 1000 and not (result["out_station"][rows] == station).any()
        assert result["expected_lot_use"][parked.index(m), station] == 0


# Tours without a car fill the bike parks, whose prices then bring their use, by the reference's probabilities, down to
# their capacity; the lots without a limit get no price
def test_bike_parking_over_capacity_is_priced(tree_tours):
    n, table = 50_000, tree_tours.settings._mode_table
    parked = [m for m, kind in enumerate(kinds(tree_tours)) if kind in PARKED]
    bike = parked.index(table.names.index("bike_and_ride"))  # the row of its lots
    case = SimpleNamespace(**vars(tree_tours))
    free = np.full(tree_tours.stations.capacity.shape, np.inf)
    case.stations = dataclasses.replace(case.stations, capacity=free, shadow_price=np.zeros_like(free))

    def run(rows):
        return simulate(case, (0,), len(np.arange(n)[rows]), segment=0)

    use = run(slice(None))["expected_lot_use"][bike]
    over = use > 0.01 * n
    assert over.sum() > 1
    case.stations.capacity[bike] = np.where(over, use / 2, np.inf)
    tours = Tours.empty(n)
    tours.person_index[:], tours.household_index[:], tours.origin[:] = np.arange(n), np.arange(n), ORIGIN
    ctx = SimpleNamespace(
        stations=case.stations,
        coefficients=SimpleNamespace(departure_mode=case.coefficients),
        settings=SimpleNamespace(_mode_table=table, driving_age=16),
        tours=tours,
        segment=np.zeros(n, np.int8),
        population=SimpleNamespace(age=np.full(n, 40)),
    )
    departure_mode._price_lots(ctx, run, False, case.candidates)  # ty: ignore[invalid-argument-type]

    priced = np.zeros(free.shape, bool)
    priced[bike] = over
    np.testing.assert_array_equal(case.stations.shadow_price < 0, priced)
    found = n * lot_use(case, analytic(case, 0, segment=0))[bike]
    tolerance = case.coefficients.shadow_pricing["tolerance"]
    np.testing.assert_allclose(found[over], case.stations.capacity[bike][over], rtol=tolerance)


def test_zone_fares_match_enumeration(tmp_path):
    case = make_case(tmp_path, n_zones=75, n_stations=4)  # more zones than a block of destinations
    rng = np.random.default_rng(2)
    zone = rng.integers(0, 3, 75, np.int32)
    zone[[ORIGIN, DESTINATION]] = 0, 1
    tables = rng.uniform(0, 8, (len(case.settings._fares), 3, 3))  # by fare class, and not symmetric
    case.zone_fares = ZoneFares(tables, zone, np.array([2, 1, 0, 1], np.int32))
    out = kernel_logsums(case)
    for o, r, d in rng.integers(0, (75, out.shape[1], 75), (60, 3)):
        np.testing.assert_allclose(out[o, r, :, d], reference_logsum(case, r, o, d), rtol=0, atol=2e-5)
    result = simulate(case, (0,), 1, expected=True)  # one tour: its expected outputs are its probabilities
    probabilities = analytic(case, 0).probabilities.sum(axis=1)
    assert np.all(probabilities[[WALK_TRANSIT, PNR, KNR]] > 1e-4)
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
    assert_shares(leaf_counts(case, result, persons * 4 + 1), analytic(case, 3, busy=[(a, b)]).probabilities)
    # Expected outputs include the time windows of the simulated earlier tours
    share = np.bincount(result["mode"][result["mode"] >= 0], minlength=6) / len(result["mode"])
    np.testing.assert_allclose(result["expected_mode"].sum(axis=0) / len(result["mode"]), share, atol=0.004)
    for name in ("out_hour", "ret_hour"):
        share = np.bincount(result[name][result["mode"] >= 0], minlength=24) / len(result["mode"])
        np.testing.assert_allclose(result[f"expected_{name}"].sum(axis=0) / len(result["mode"]), share, atol=0.004)


@pytest.mark.parametrize("priced", [False, True])
def test_period_definition_does_not_change_shares(case, tmp_path, priced):
    source, results = with_parking(case) if priced else case, []
    for n in (1, 8, 24):
        case = make_case(tmp_path / str(n), periods=[(f"p{i}", (3 + i * 24 // n) % 24, "peak") for i in range(n)])
        for name in ("_road", "_road_zs", "_road_sz", "_transit", "_transit_zs", "_transit_sz"):
            getattr(case.skims, name)[:] = getattr(source.skims, name)[0]  # the same level of service all day
        case.skims._active[:] = source.skims._active
        case.stations, case.candidates, case.coefficients = source.stations, source.candidates, source.coefficients
        case.hourly, case.free_share = source.hourly, source.free_share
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
        assert not np.isin(mode, [CAR_DRIVER, PNR]).any() and (mode >= 0).any()

    # A better mode only takes tours from the others, and leaves its own tours where they were
    before = simulate(case, (0,), 50_000)
    asc = case.coefficients.asc.copy()
    try:
        case.coefficients.asc[:, :, WALK_TRANSIT] += 0.5
        after = simulate(case, (0,), 50_000)
    finally:
        case.coefficients.asc[:] = asc
    changed = np.any([before[name] != after[name] for name in before if not name.startswith("expected")], axis=0)
    assert changed.any()
    assert (after["mode"][changed] == WALK_TRANSIT).all()
    assert (before["mode"][changed] != WALK_TRANSIT).all()


# Lots and station pairs are alternatives of the one maximisation: a worse station loses its own tours only, a better
# one only attracts tours, and a closed lot moves only the tours that parked there
def test_a_change_at_one_station_moves_only_its_own_tours(case):
    station = 0  # a lot and a drop-off point, as is station 1
    skims, capacity = case.skims, case.stations.capacity
    ivt = skims._transit_sz[:, 0, station].copy(), skims._transit_zs[:, 0, :, station].copy()

    def run(minutes=0, closed=False):
        skims._transit_sz[:, 0, station], skims._transit_zs[:, 0, :, station] = ivt[0] + minutes, ivt[1] + minutes
        capacity[station] = 0 if closed else 100
        result = simulate(case, (0,), 50_000)
        del result["expected_lot_use"]
        return result

    def uses(result, mode=None):  # the tours with a leg through the station, of the mode if given
        through = (result["out_station"] == station) | (result["ret_station"] == station)
        return through if mode is None else through & (result["mode"] == mode)

    try:
        before, worse, better, closed = run(), run(10), run(-4), run(closed=True)
    finally:
        run()
    for after, movers in ((worse, uses(before)), (better, uses(better)), (closed, uses(before, PNR))):
        changed = np.any([before[name] != after[name] for name in before], axis=0)
        assert changed.any() and movers[changed].all()
    for mode in (PNR, KNR):
        assert ((before["mode"] == mode) & ~uses(before)).any()


def test_no_available_mode(case):
    unreachable = SimpleNamespace(**vars(case))
    unreachable.skims = empty_skims(case.settings, 5, 3)  # nothing connected
    result = simulate(unreachable, (0, 3), 10, expected=True)
    for name, values in result.items():
        assert np.all(values == (0 if name.startswith("expected") else -1)), name


# ---- Hourly and free parking ----


# With bands, fare zones and stations: the hourly charge alone, and free parking with a flat cost alone and with both
@pytest.mark.parametrize("hourly", [False, True])
def test_priced_logsums_match_the_nested_logit(tree_case, hourly):
    case = with_parking(with_bands(with_zone_fares(tree_case)))
    if not hourly:
        case.hourly = None
    assert_matches_enumeration(case)


def test_priced_tours_match_the_nested_logit(tree_tours):
    case = with_parking(with_bands(with_zone_fares(tree_tours)))
    result = simulate(case, (0,), N, expected=True)
    tour = analytic(case, 0)
    assert np.all(tour.probabilities.sum(axis=1) > 0.005)
    assert_shares(leaf_counts(case, result), tour.probabilities)
    assert_expected(case, result, tour, N)
    assert_station_draws(case, result, tour)

    # The hours of the car drivers follow their own utilities, those of the other modes the departure terms
    hours, driver = case.settings._hour_period, np.array(kinds(case)) == "car_driver"
    h1, h2, p, q = (result[name] for name in ("out_hour", "ret_hour", "out_period", "ret_period"))
    expected_sums = np.zeros((24, 24))
    for modes, X in ((driver, tour.X_car), (~driver, tour.X)):
        rows = modes[result["mode"]]
        counts, expected = np.zeros((24, 24)), np.zeros((24, 24))
        np.add.at(counts, (h1[rows], h2[rows]), 1)
        for k, (i, j) in enumerate(case.settings._pairs):
            cell = np.where(np.outer(hours == i, hours == j), X, -np.inf)
            within = np.exp(cell - lse(cell.ravel()))
            expected += ((p[rows] == i) & (q[rows] == j)).sum() * within
            expected_sums += tour.probabilities[modes, k].sum() * within
        assert_shares(counts, expected / rows.sum())
    np.testing.assert_allclose(result["expected_out_hour"][0] / N, expected_sums.sum(axis=1), rtol=1e-6)
    np.testing.assert_allclose(result["expected_ret_hour"][0] / N, expected_sums.sum(axis=0), rtol=1e-6)
    duration = [np.trace(expected_sums, offset=n) for n in range(24)]
    np.testing.assert_allclose(result["expected_duration"][0] / N, duration, rtol=1e-6)


# A cap of at most one hour's rate is what every tour pays
def test_a_cap_below_one_hour_is_a_cost_per_tour(tree_tours):
    amount = np.random.default_rng(4).uniform(1, 6, tree_tours.skims._road.shape[-1])
    flat = SimpleNamespace(**vars(tree_tours) | {"parking": amount})
    capped = SimpleNamespace(**vars(tree_tours) | {"parking": 0 * amount, "hourly": (amount + 1, amount)})
    np.testing.assert_allclose(kernel_logsums(capped), kernel_logsums(flat), rtol=0, atol=1e-5)
    expected, result = (simulate(case, (0, 3), 20_000, expected=True) for case in (flat, capped))
    for name, values in expected.items():
        rtol = 1e-10 if name.startswith("expected") else 0
        np.testing.assert_allclose(result[name], values, rtol=rtol, atol=0, err_msg=name)


def test_free_parking(tree_tours):
    case = with_parking(tree_tours)
    unpriced = SimpleNamespace(**vars(tree_tours) | {"parking": 0 * tree_tours.parking})
    n = 20_000
    result = simulate(case, (0, 3), n, free_parking=np.ones(2 * n, bool), expected=True)
    for name, values in simulate(unpriced, (0, 3), n, expected=True).items():
        np.testing.assert_array_equal(result[name], values, err_msg=name)

    def logsums(share, **changes):
        shares = np.full(case.free_share.shape, share)
        return kernel_logsums(SimpleNamespace(**vars(case) | {"free_share": shares} | changes))

    mode_terms = case.coefficients.mode_terms.copy()
    mode_terms[:, terms.MODE_TERMS.index("parking_share")] = 0.0
    nothing_to_pay = dataclasses.replace(case.coefficients, mode_terms=mode_terms)
    paid, free = logsums(0.0), logsums(0.0, coefficients=nothing_to_pay)
    np.testing.assert_array_equal(paid, kernel_logsums(SimpleNamespace(**vars(case) | {"free_share": None})))
    assert (free - paid).max() > 0.1
    np.testing.assert_allclose(logsums(1.0), free, rtol=0, atol=1e-5)
    np.testing.assert_allclose(logsums(0.3), 0.3 * free + 0.7 * paid, rtol=0, atol=1e-5)


# ---- VoT bands ----


def with_bands(case, factors=(1.6, 1.0, 0.4)):
    """The case with three VoT bands, whose costs are those of its purposes times `factors`"""
    cost = case.coefficients.cost_by_band * np.array(factors)
    return SimpleNamespace(**vars(case) | {"coefficients": dataclasses.replace(case.coefficients, cost_by_band=cost)})


# The cost of a band prices the car legs, the parking, the fares between fare zones and on each group, the lots and the
# access legs of park-and-ride, and leaves the walk and bike legs alone
@pytest.mark.parametrize("zone_fares", [False, True])
def test_logsums_by_band_match_the_nested_logit(tree_case, zone_fares):
    out = assert_matches_enumeration(with_bands(with_zone_fares(tree_case) if zone_fares else tree_case))
    segments = 5 * len(tree_case.settings._fares)  # of a band
    assert (out[:, :, :segments] < out[:, :, -segments:]).mean() > 0.9  # the dearest band against the cheapest


def test_tours_take_the_legs_of_their_band(tree_tours):
    case = with_bands(with_zone_fares(tree_tours))
    band = np.repeat(np.arange(3, dtype=np.int8), N)
    result = simulate(case, (0,), 3 * N, band=band, expected=True)
    tours = [analytic(case, 0, band=b) for b in range(3)]
    assert np.abs(tours[0].probabilities - tours[2].probabilities).sum() > 0.2  # the bands choose differently
    for b, tour in enumerate(tours):
        rows = band == b
        assert_shares(leaf_counts(case, result, rows), tour.probabilities)
        of_band = {name: values[rows] for name, values in result.items() if not name.startswith("expected")}
        assert_station_draws(case, of_band, tour)
    expected = sum(tour.probabilities.sum(axis=1) for tour in tours)
    np.testing.assert_allclose(result["expected_mode"][0] / N, expected, rtol=1e-6)
    np.testing.assert_allclose(result["expected_lot_use"] / N, sum(lot_use(case, tour) for tour in tours), rtol=1e-6)


# The design's gate: bands that share one cost, run as three, give each band the logsums and the choices of one band
def test_three_bands_with_one_cost_give_the_choices_of_one_band(tree_tours):
    one = with_zone_fares(tree_tours)
    three = with_bands(one, factors=(1.0, 1.0, 1.0))
    np.testing.assert_array_equal(kernel_logsums(three), np.tile(kernel_logsums(one), (1, 1, 3, 1)))
    n = 20_000
    band = np.repeat(np.arange(n) % 3, 2).astype(np.int8)  # the band of each person's two tours
    expected = simulate(one, (0, 3), n, expected=True)
    result = simulate(three, (0, 3), n, band=band, expected=True)
    for name, values in expected.items():
        np.testing.assert_array_equal(result[name], values, err_msg=name)


# ---- Forms of cost ----


def with_forms(case, log=-0.4, income=0.5, distance=0.4):
    """The case with a log cost term, an income elasticity and a distance damping of cost, in every purpose"""
    mode_terms = case.coefficients.mode_terms.copy()
    values = {
        "log_cost": log,
        "cost_income_elasticity": income,
        "income_reference": 40_000.0,
        "cost_distance_elasticity": distance,
        "cost_distance_reference": 10.0,
        "cost_distance_minimum": 3.0,
    }
    for term, value in values.items():
        mode_terms[:, terms.MODE_TERMS.index(term)] = value
    coefficients = dataclasses.replace(case.coefficients, mode_terms=mode_terms)
    return SimpleNamespace(**vars(case) | {"coefficients": coefficients})


FORMS = {
    "log": {"income": 0.0, "distance": 0.0},
    "income": {"log": 0.0, "distance": 0.0},
    "distance": {"log": 0.0, "income": 0.0},
    "all": {},
}


@pytest.mark.parametrize(("forms", "hourly"), [("log", True), ("income", True), ("distance", True), ("all", False)])
def test_logsums_with_forms_of_cost_match_the_nested_logit(tree_case, forms, hourly):
    case = with_forms(with_parking(with_bands(with_zone_fares(tree_case))), **FORMS[forms])
    case.band_scale = np.random.default_rng(12).uniform(0.5, 2.0, case.coefficients.cost_by_band.shape)
    if not hourly:
        case.hourly = None
    assert_matches_enumeration(case)


def test_tours_with_forms_of_cost_match_the_nested_logit(tree_tours):
    case = with_forms(with_parking(with_bands(with_zone_fares(tree_tours))), log=-0.05, distance=0.2)
    result = simulate(case, (0,), N, cost_scale=np.full(N, 1.2), expected=True)
    tour = analytic(case, 0, factor=1.2)
    assert np.all(tour.probabilities.sum(axis=1) > 0.003)
    assert_shares(leaf_counts(case, result), tour.probabilities)
    assert_expected(case, result, tour, N)
    assert_station_draws(case, result, tour)


def test_a_pair_without_a_road_path_is_not_damped(tmp_path):
    case = make_tree_case(tmp_path)
    make_choosable(case)
    case = with_forms(with_bands(case), log=-0.05, distance=0.2)
    case.skims._road[:, :2, ORIGIN, DESTINATION] = np.inf  # time and distance, so no car
    assert_matches_enumeration(case)
    result = simulate(case, (0,), N, expected=True)
    tour = analytic(case, 0)
    np.testing.assert_allclose(result["expected_mode"][0] / N, tour.probabilities.sum(axis=1), rtol=1e-6)
    mode_terms, cost = case.coefficients.mode_terms, case.coefficients.cost_by_band[:, 0]
    slope = common.money_slope
    np.testing.assert_array_equal(slope(mode_terms, cost, km=np.array(np.inf)), slope(mode_terms, cost))


def test_logsums_with_zone_terms_match_the_nested_logit(tree_case):
    case = with_parking(with_bands(tree_case))
    shape = (len(case.coefficients.time_scale), len(kinds(case)), case.skims._road.shape[-1])
    case.zone_terms = np.random.default_rng(3).normal(0.0, 1.0, shape)
    assert_matches_enumeration(case)


def test_logsums_with_distance_terms_match_the_nested_logit(tree_case):
    case = copy.copy(tree_case)
    zones = case.skims._road.shape[-1]
    rng = np.random.default_rng(5)
    case.distance_terms = {m: rng.normal(0.0, 1.0, (zones, zones)).astype(np.float32) for m in (1, 7)}
    assert_matches_enumeration(case)


# ---- Shifts of the hour terms by mode ----


def with_shifts(case):
    """The case with shifts of the hour terms of every other mode, the car driver among them"""
    rng = np.random.default_rng(13)
    shape = case.coefficients.out_hour_mode.shape
    shifts = {name: np.zeros(shape) for name in ("out_hour_mode", "ret_hour_mode", "duration_mode")}
    for values in shifts.values():
        values[:, ::2] = rng.uniform(-0.7, 0.7, values[:, ::2].shape)
    return SimpleNamespace(**vars(case) | {"coefficients": dataclasses.replace(case.coefficients, **shifts)})


@pytest.mark.parametrize("forms", [False, True])
def test_logsums_with_mode_shifts_match_the_nested_logit(tree_case, forms):
    case = with_shifts(with_parking(with_bands(with_zone_fares(tree_case))))
    if forms:
        case = with_forms(case)
    out = assert_matches_enumeration(case)
    names = ("out_hour_mode", "ret_hour_mode", "duration_mode")
    none = dataclasses.replace(case.coefficients, **{name: 0 * getattr(case.coefficients, name) for name in names})
    unshifted = SimpleNamespace(**vars(case) | {"coefficients": none})
    assert np.abs(kernel_logsums(unshifted) - out).max() > 0.01


def test_tours_with_mode_shifts_match_the_nested_logit(tree_tours):
    case = with_shifts(with_parking(tree_tours))
    result = simulate(case, (0,), N, expected=True, by_mode=True)
    tour = analytic(case, 0)
    assert np.all(tour.probabilities.sum(axis=1) > 0.005)
    assert_shares(leaf_counts(case, result), tour.probabilities)
    assert_expected(case, result, tour, N)
    assert_station_draws(case, result, tour)

    # The hours of each mode follow its own hour pairs, those of the car drivers with their charge
    hours, driver = case.settings._hour_period, np.array(kinds(case)) == "car_driver"
    h1, h2, p, q = (result[name] for name in ("out_hour", "ret_hour", "out_period", "ret_period"))
    by_mode = np.zeros((len(driver), 24, 24))
    for m in range(len(driver)):
        X = tour.by_mode[int(driver[m])][m]
        rows = result["mode"] == m
        counts, expected = np.zeros((24, 24)), np.zeros((24, 24))
        np.add.at(counts, (h1[rows], h2[rows]), 1)
        for k, (i, j) in enumerate(case.settings._pairs):
            cell = np.where(np.outer(hours == i, hours == j), X, -np.inf)
            within = np.exp(cell - lse(cell.ravel()))
            expected += ((p[rows] == i) & (q[rows] == j)).sum() * within
            by_mode[m] += tour.probabilities[m, k] * within
        assert_shares(counts, expected / rows.sum())
    np.testing.assert_allclose(result["expected_out_hour_mode"][0] / N, by_mode.sum(axis=2), rtol=1e-6)
    np.testing.assert_allclose(result["expected_ret_hour_mode"][0] / N, by_mode.sum(axis=1), rtol=1e-6)
    every = by_mode.sum(axis=0)
    np.testing.assert_allclose(result["expected_out_hour"][0] / N, every.sum(axis=1), rtol=1e-6)
    np.testing.assert_allclose(result["expected_ret_hour"][0] / N, every.sum(axis=0), rtol=1e-6)
    duration = [np.trace(every, offset=n) for n in range(24)]
    np.testing.assert_allclose(result["expected_duration"][0] / N, duration, rtol=1e-6)


# ---- Observed tours ----


def observe(case, mode, out_hour, ret_hour, **tours):
    """observed_tours of `case`; `tours` are the arrays by tour that simulate_tours takes"""
    return _departure_mode.observed_tours(
        case.skims,
        case.coefficients,
        departure_mode._probes(case.coefficients),
        case.stations,
        case.candidates,
        case.settings,
        case.parking,
        *(tours.get(name) for name in TOUR_ARRAYS),
        mode,
        out_hour,
        ret_hour,
        case.zone_fares,
        case.hourly,
        tours.get("free_parking"),
        tours.get("cost_scale"),
    )


def some_tours(rng, n_persons, purposes, case):
    """Each person makes the tours of the purposes, between random zones, with random attributes"""
    n, n_zones = n_persons * len(purposes), case.skims._road.shape[-1]

    def by_person(values):
        return np.repeat(values, len(purposes))

    return {
        "person_id": by_person(np.arange(n_persons) + 1),
        "purpose": np.tile(np.array(purposes, np.int8), n_persons),
        "instance": np.tile([purposes[: i + 1].count(r) for i, r in enumerate(purposes)], n_persons),
        "origin": by_person(rng.integers(0, n_zones, n_persons)),
        "destination": rng.integers(0, n_zones, n),
        "person_type": by_person(rng.integers(0, len(case.settings._fare_class), n_persons)),
        "segment": by_person(rng.integers(0, 3, n_persons)),
        "can_drive": by_person(rng.random(n_persons) < 0.8),
        "band": by_person(rng.integers(0, case.coefficients.cost_by_band.shape[1], n_persons)).astype(np.int8),
        "person_terms": rng.uniform(-0.5, 0.5, (n, len(case.settings._mode_table.names))),
    }


def utility_of_legs(case, tours, data):
    """beta * terms + offset of every tour, mode and period pair"""
    r, band = tours["purpose"], tours["band"]
    estimated = [terms.MODE_TERMS.index(term) for term in terms.ESTIMATED_TERMS]
    beta = case.coefficients.mode_terms[r][:, estimated]
    beta[:, terms.ESTIMATED_TERMS.index("cost")] = case.coefficients.cost_by_band[r, band]
    return np.einsum("nt,nmkt->nmk", beta, data["terms"]) + data["offset"]


# Every tour of a run fed back as observed: the constant, the departure term, the coefficients times the terms and the
# offset give the utility of every leaf, and the probabilities of the observed mode and hours follow
@pytest.mark.parametrize(
    ("zone_fares", "priced", "forms", "shifts"),
    [
        (False, False, False, False),
        (True, False, False, False),
        (True, True, False, False),
        (True, False, True, False),
        (True, True, True, False),
        (True, True, False, True),
        (True, True, True, True),
    ],
)
def test_observed_tours_split_the_leaf_utilities(tree_tours, zone_fares, priced, forms, shifts):
    case = with_bands(with_zone_fares(tree_tours) if zone_fares else tree_tours)
    if shifts:
        case = with_shifts(case)
    if forms:
        case = with_forms(case)
    tours = some_tours(np.random.default_rng(5), 100, (0, 3, 3), case)
    scale = np.random.default_rng(10).uniform(0.5, 2.0, 300) if forms else np.ones(300)
    free = np.zeros(300, bool)
    if priced:
        case, free = with_parking(case), np.random.default_rng(9).random(300) < 0.3
    drawn = _departure_mode.simulate_tours(
        case.skims,
        case.coefficients,
        case.stations,
        case.candidates,
        case.settings,
        case.parking,
        *(tours[name] for name in TOUR_ARRAYS),
        zone_fares=case.zone_fares,
        parking=case.hourly,
        free_parking=free,
        cost_scale=scale,
    )
    mode, h1, h2 = drawn["mode"], drawn["out_hour"], drawn["ret_hour"]
    data = observe(case, mode, h1, h2, free_parking=free, cost_scale=scale, **tours)

    pays = ~free & (case.hourly[0][tours["destination"]] > 0) if priced else free
    assert pays.sum() > 100 or not priced
    direct = [m for m, kind in enumerate(kinds(case)) if kind not in STATION_ACCESS]
    driver = np.array(kinds(case)) == "car_driver"
    assert np.isin(data["offset"][~pays][:, direct], [0, -np.inf]).all()
    assert np.isin(data["offset"][:, [m for m in direct if not driver[m]]], [0, -np.inf]).all()
    assert not data["parking_hours"][~pays].any() and not data["parking_pairs"][~pays].any()
    split, c, pairs = utility_of_legs(case, tours, data), case.coefficients, case.settings._pairs
    drives = np.isin(kinds(case), ["car_driver", "park_and_ride"])
    for i in range(len(mode)):
        r, t, segment = tours["purpose"][i], tours["person_type"][i], tours["segment"][i]
        earlier = range(i - i % 3, i)  # of the person
        busy = [(h1[j], h2[j]) for j in earlier if h1[j] >= 0]
        terms_pt = c.out_hour_pt[r, t], c.ret_hour_pt[r, t], c.duration_pt[r, t]
        D, _ = departure_terms(case, r, *terms_pt, busy)  # on the hour terms without the modes' shifts
        D_mode, X = by_mode_terms(case, r, *terms_pt, busy)
        o, d, band = tours["origin"][i], tours["destination"][i], tours["band"][i]
        leg = legs(case, r, o, d, case.settings._fare_class[t], band, scale[i])
        extra = tours["person_terms"][i]
        arguments = (segment, tours["can_drive"][i], extra, band)
        charge = parking_charge(case, r, o, d, band, scale[i]) * ~free[i]
        duration = c.duration_pt[r, t] + charge
        D_car, X_car = by_mode_terms(case, r, c.out_hour_pt[r, t], c.ret_hour_pt[r, t], duration, busy)
        V = leaves(case, r, leg, D_mode, d, *arguments, D_car=D_car, free=free[i], o=o, factor=scale[i])[0]
        constant = c.asc[r, segment] + extra
        constant[drives & (segment == 0 or not tours["can_drive"][i])] = -np.inf

        p, q = pairs.T
        np.testing.assert_allclose(data["departure"][i], D[p, q], rtol=0, atol=1e-10)
        given = np.isfinite(D[p, q])
        added = np.where(given, D_mode[:, p, q], 0) - np.where(given, D[p, q], 0)
        np.testing.assert_allclose(data["shift_pairs"][i], added, rtol=0, atol=1e-10)
        utility = constant[:, None] + data["departure"][i] + data["shift_pairs"][i] + split[i]
        np.testing.assert_allclose(utility, V, rtol=0, atol=1e-5)
        np.testing.assert_array_equal(data["window"][i], np.isfinite(X[0]))
        np.testing.assert_allclose(data["parking_hours"][i], charge, rtol=0, atol=1e-10)
        # of the observed car driver mode, else on the hour terms without shifts
        if mode[i] >= 0 and driver[mode[i]]:
            with_charge, without = D_car[mode[i]], D_mode[mode[i]]
        else:
            with_charge, without = departure_terms(case, r, *terms_pt[:2], duration, busy)[0], D
        added = np.where(given, with_charge[p, q], 0) - np.where(given, without[p, q], 0)
        np.testing.assert_allclose(data["parking_pairs"][i], added, rtol=0, atol=1e-10)
        if mode[i] >= 0:
            departure, hour = (D_car, X_car) if driver[mode[i]] else (D_mode, X)
            departure, hour = departure[mode[i]], hour[mode[i]]
            probabilities = nested(case, r, V)[1][mode[i]]
            np.testing.assert_allclose(data["log_probability"][i, 0], np.log(probabilities.sum()), atol=2e-5)
            k = np.flatnonzero((p == drawn["out_period"][i]) & (q == drawn["ret_period"][i]))[0]
            within = hour[h1[i], h2[i]] - departure[p[k], q[k]] / c.time_scale[r]
            hours = np.log(probabilities[k] / probabilities.sum()) + within
            np.testing.assert_allclose(data["log_probability"][i, 1], hours, atol=2e-5)
    assert {kinds(case)[m] for m in mode if m >= 0} == set(kinds(case))  # every kind was chosen


# A single tour observed with every mode and hour pair: its probabilities are its expected sums
@pytest.mark.parametrize("priced", [False, True])
def test_observed_log_probabilities_are_those_of_the_expected_sums(tree_tours, priced):
    if priced:
        tree_tours = with_parking(tree_tours)
    n_modes, (h1, h2) = len(tree_tours.settings._mode_table.names), np.triu_indices(24)
    mode, h1, h2 = np.repeat(np.arange(n_modes), len(h1)), np.tile(h1, n_modes), np.tile(h2, n_modes)
    n = len(mode)
    expected = simulate(tree_tours, (0,), 1, expected=True)
    data = observe(
        tree_tours,
        mode,
        h1,
        h2,
        person_id=np.arange(n) + 1,
        purpose=np.zeros(n),
        instance=np.ones(n),
        origin=np.full(n, ORIGIN),
        destination=np.full(n, DESTINATION),
        person_type=np.full(n, PERSON_TYPE),
        segment=np.full(n, 2),
        can_drive=np.ones(n, bool),
    )
    log_mode, log_hours = data["log_probability"].T
    np.testing.assert_allclose(np.exp(log_mode).reshape(n_modes, -1)[:, 0], expected["expected_mode"][0], rtol=1e-12)
    joint = np.exp(log_mode + log_hours)
    for name, hour in (("out_hour", h1), ("ret_hour", h2), ("duration", h2 - h1)):
        np.testing.assert_allclose(np.bincount(hour, joint, 24), expected[f"expected_{name}"][0], rtol=1e-12)


# A coefficient moved by 1% moves the legs of the station-access modes, and those of a car driver who pays by the hour,
# by what their terms predict, to the second order
@pytest.mark.parametrize(
    ("term", "priced", "forms"),
    [
        ("access_car_time", False, False),
        ("cost", False, False),
        ("transit_ivt", False, False),
        ("bike_time", False, False),
        ("cost", True, False),
        ("cost", False, True),
        ("log_cost", False, True),
        ("log_cost", True, True),
    ],
)
def test_observed_terms_give_the_slope_of_station_access(tree_tours, term, priced, forms):
    if forms:
        tree_tours = with_forms(tree_tours)
    if priced:
        tree_tours = with_parking(tree_tours)
    tours = some_tours(np.random.default_rng(6), 100, (0,), tree_tours)
    unknown = np.full(100, -1)
    base = observe(tree_tours, unknown, unknown, unknown, **tours)
    t, case = terms.MODE_TERMS.index(term), copy.deepcopy(tree_tours)
    values = case.coefficients.cost_by_band if term == "cost" else case.coefficients.mode_terms[:, t]
    step = 0.01 * values[0].copy()
    values[:] += step
    moved = observe(case, unknown, unknown, unknown, **tours)

    slope = ("car_driver",) if priced else STATION_ACCESS
    stations = [m for m, kind in enumerate(kinds(case)) if kind in slope]
    before = utility_of_legs(tree_tours, tours, base)[:, stations]
    after = utility_of_legs(case, tours, moved)[:, stations]
    made = np.isfinite(before)
    assert (np.isfinite(after) == made).all()
    predicted = step * base["terms"][..., terms.ESTIMATED_TERMS.index(term)][:, stations][made]
    assert np.abs(predicted).max() > 0.01
    np.testing.assert_array_less(np.abs(after[made] - before[made] - predicted), 0.02 * np.abs(predicted) + 1e-5)
