"""Step 8: out-of-home tours, which start and end at the primary destination of a home-based tour of an anchor purpose.

Each anchor tour whose stay lasts an hour or more chooses how many, and each of those its purpose, destination, hour of
leaving and hours away, and mode, from out_of_home.yml. The stay runs from the hour after the anchor tour arrives to the
hour it leaves for home, and each out-of-home tour of an anchor tour leaves once the one before it is back. Every draw
is keyed by person, anchor tour and the instance of the out-of-home tour.
"""

from __future__ import annotations

import numpy as np

from simpletour import _forms
from simpletour import _keys as keys
from simpletour import _terms as terms
from simpletour._context import ModelContext
from simpletour._data.containers import OutOfHomeTours
from simpletour._data.settings import OUT_OF_HOME_DURATIONS as DURATIONS
from simpletour._engine import _choice, _detour, _rng
from simpletour._steps import measures, parking
from simpletour._steps.common import UNREACHABLE_KM, road_matrix, term_codes, zone_constants

_BLOCK = 1 << 16  # choosers of the hour pairs at once
_ROWS = 256  # of the matrix of a distance term, evaluated at once
_TIME, _DISTANCE, _TOLL = range(len(terms.ROAD_FIELDS))
_CAR_DRIVER, _CAR_PASSENGER, _TRANSIT, _WALK, _BIKE = (
    terms.KINDS.index(kind) for kind in ("car_driver", "car_passenger", "transit", "walk", "bike")
)


def run(ctx: ModelContext) -> None:
    """Choose the out-of-home tours of every anchor tour and store them in `ctx.out_of_home`

    Takes `ctx.tours` with their departure hours and modes. A tour without a destination or an available mode is left
    out. A model without out_of_home.yml, or with `max_per_tour: 0`, has none.
    """
    ctx.out_of_home, ctx.out_of_home_open = OutOfHomeTours.empty(0), {}
    entry = ctx.coefficients.out_of_home
    if not entry:
        return
    settings, tours, population = ctx.settings, ctx.tours, ctx.population
    anchors = [settings.purposes.index(name) for name in entry["anchors"]]
    rows = np.flatnonzero(np.isin(tours.purpose, anchors))
    arrival = tours.out_hour[rows] + (_outbound_minutes(ctx, rows) // 60).astype(np.int64)
    stays = tours.ret_hour[rows] - arrival >= 1
    rows, arrival = rows[stays], arrival[stays]
    count = _numbers(ctx, rows, tours.ret_hour[rows] - arrival)

    # One row per out-of-home tour from here on: its anchor tour and the first hour that it may leave
    anchor, first = np.repeat(rows, count), np.repeat(arrival + 1, count)
    instance = _instances(anchor)

    def chooser(step: int) -> np.ndarray:
        return _rng.chooser_keys(
            settings.seed,
            step,
            population.person_id[tours.person_index[anchor]],
            settings._purpose_codes[tours.purpose[anchor]],
            tours.instance[anchor],
            instance,
        )

    purpose = _purposes(ctx, tours.purpose[anchor], chooser(keys.OUT_OF_HOME_PURPOSE))
    destination = _destinations(ctx, purpose, anchor, chooser(keys.OUT_OF_HOME_DESTINATION))
    found = destination >= 0
    anchor, first, purpose, destination = anchor[found], first[found], purpose[found], destination[found]
    instance = _instances(anchor)  # without those left out, whose hours stay free
    out, ret = _hours(ctx, anchor, first, instance, chooser(keys.OUT_OF_HOME_HOURS))
    mode = _modes(ctx, anchor, purpose, destination, out, ret, chooser(keys.OUT_OF_HOME_MODE))

    found = mode >= 0
    anchor, person = anchor[found], tours.person_index[anchor[found]]
    out, ret = out[found], ret[found]
    ctx.out_of_home = OutOfHomeTours(
        tour_id=population.person_id[person] * 100 + _instances(person),
        anchor_index=anchor.astype(np.int32),
        purpose=purpose[found].astype(np.int8),
        destination=destination[found].astype(np.int32),
        mode=mode[found].astype(np.int8),
        out_period=settings._hour_period[out],
        ret_period=settings._hour_period[ret],
        out_hour=out.astype(np.int8),
        ret_hour=ret.astype(np.int8),
    )


# The position from 1 of each value among those equal to it, which are next to each other
def _instances(values: np.ndarray) -> np.ndarray:
    return np.arange(len(values)) - np.searchsorted(values, values) + 1


# The in-vehicle, waiting and walking minutes of the transit legs of mode m in periods p, inf without transit, and the
# boardings
def _transit(
    ctx: ModelContext, m: int, p: np.ndarray, origin: np.ndarray, destination: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    settings, store = ctx.settings, ctx.skims._transit
    group = settings._mode_table.transit[m]
    at = group * len(settings.transit_periods) + settings._transit_period_of[p]
    ivt, wait, walk, boardings = (store[at, field, origin, destination] for field in range(len(terms.TRANSIT_FIELDS)))
    return np.where(boardings > 0, ivt + wait + walk, np.inf), boardings


# The minutes of a leg of mode m between zones in periods p, inf where it has none
def _minutes(ctx: ModelContext, m: int, p: np.ndarray, origin: np.ndarray, destination: np.ndarray) -> np.ndarray:
    table, skims = ctx.settings._mode_table, ctx.skims
    kind = table.kind[m]
    if kind in (_CAR_DRIVER, _CAR_PASSENGER):
        return skims._road[p, _TIME, origin, destination].astype(np.float64)
    if kind == _TRANSIT:
        return _transit(ctx, m, p, origin, destination)[0].astype(np.float64)
    km = skims._active[int(kind == _BIKE), origin, destination].astype(np.float64)
    return np.where(km <= table.max_km[m], km / table.speed_kmh[m] * 60, np.inf)


# The minutes from home to the primary destination of the tours `rows`, without their stops, by car for a
# station-access mode; 0 where the skims have none
def _outbound_minutes(ctx: ModelContext, rows: np.ndarray) -> np.ndarray:
    table, tours = ctx.settings._mode_table, ctx.tours
    minutes = np.zeros(len(rows))
    for m, stations in enumerate(table.stations):
        at = np.flatnonzero(tours.mode[rows] == m)
        of = rows[at]
        p, origin, destination = tours.out_period[of], tours.origin[of], tours.destination[of]
        if stations:
            minutes[at] = ctx.skims._road[p, _TIME, origin, destination]
        else:
            minutes[at] = _minutes(ctx, m, p, origin, destination)
    return np.nan_to_num(minutes, posinf=0.0)


# The number of out-of-home tours of each of the anchor tours `rows`, whose stays last `stay` hours
def _numbers(ctx: ModelContext, rows: np.ndarray, stay: np.ndarray) -> np.ndarray:
    settings, tours, population = ctx.settings, ctx.tours, ctx.population
    entry, modes = ctx.coefficients.out_of_home, settings._mode_table.names
    most = entry["max_per_tour"]
    V = np.zeros((len(rows), most + 1))  # none first
    for name, section in entry["number"].items():
        at = np.flatnonzero(tours.purpose[rows] == settings.purposes.index(name))
        of = rows[at]
        person, zone = tours.person_index[of], tours.destination[of]
        by_mode = np.array([section["by_mode"].get(mode, [0.0] * most) for mode in modes])
        value = np.array(section["constant"]) + by_mode[tours.mode[of]]
        added = [(section["stay_hours"], stay[at])]
        added += [(term, population.column(column, person)) for column, term in section["person_columns"].items()]
        added += [(term, measures.zone_column(ctx, column)[zone]) for column, term in section["zone_columns"].items()]
        for term, x in added:
            value += _forms.evaluate(term, np.asarray(x, np.float64), term_codes(ctx, term, person))
        V[at, 1:] = value
    chooser = _rng.chooser_keys(
        settings.seed,
        keys.OUT_OF_HOME_NUMBER,
        population.person_id[tours.person_index[rows]],
        settings._purpose_codes[tours.purpose[rows]],
        tours.instance[rows],
    )
    return _choice.mnl_choose(V, chooser, _rng.alt_keys(np.arange(most + 1)))


# The purpose of each out-of-home tour, by the weights of the purpose of its anchor tour
def _purposes(ctx: ModelContext, anchor_purpose: np.ndarray, chooser: np.ndarray) -> np.ndarray:
    purposes = ctx.settings.purposes
    weights = ctx.coefficients.out_of_home["purpose"]
    share = np.array([[weights.get(anchor, {}).get(p, 0.0) for p in purposes] for anchor in purposes])
    with np.errstate(divide="ignore"):
        V = np.log(share)[anchor_purpose]
    return _choice.mnl_choose(V, chooser, _rng.alt_keys(ctx.settings._purpose_codes))


# The destination zone of each out-of-home tour, from the zone of its anchor: the size of its purpose, the distance term
# of the road km there and `same_zone` for the anchor zone itself; -1 where every zone has no weight. A tour of its
# anchor tour's purpose can't go to the anchor zone, where its trips couldn't be told from the stay there
def _destinations(ctx: ModelContext, purpose: np.ndarray, anchor: np.ndarray, chooser: np.ndarray) -> np.ndarray:
    entry, landuse, tours = ctx.coefficients.out_of_home, ctx.landuse, ctx.tours
    zone = np.full(len(purpose), -1, np.int32)
    if not len(purpose):
        return zone
    km = road_matrix(ctx, "distance")
    # exp of the utility of a zone besides its size, from each anchor: any zone, and any but the anchor's
    weight = np.empty((2, *km.shape), np.float32)
    ones = np.ones((2, 1, len(km)), np.float32)  # no second factor: that of destination 0 for every tour
    alt = _rng.alt_keys(landuse.zone_ids)
    for r, name in enumerate(ctx.settings.purposes):
        at = np.flatnonzero(purpose == r)
        if not at.size:
            continue
        own = entry["destination"][name]
        term = own["distance"]
        _forms.check_domain(term, km)
        for i in range(0, len(km), _ROWS):
            weight[0, i : i + _ROWS] = _forms.evaluate(term, km[i : i + _ROWS], check=False)
        weight[0][np.diag_indices(len(km))] += own["same_zone"]
        np.exp(weight[0], out=weight[0])
        weight[0][km >= UNREACHABLE_KM] = 0
        weight[1] = weight[0]
        np.fill_diagonal(weight[1], 0)
        constants = zone_constants(landuse, ctx.coefficients.tour_destination.get(name))
        size = landuse.size(own["size"]) * np.exp(constants)
        none = np.zeros(len(at), np.int32)
        origin = tours.destination[anchor[at]]
        row = (tours.purpose[anchor[at]] == r).astype(np.int32)
        zone[at] = _detour.choose_stops(chooser[at], origin, none, row, none, weight, ones, size[None], alt)
    return zone


# The hour of leaving the anchor and of being back, hour indices: from `first`, or from when the out-of-home tour before
# it of the anchor tour is back, to the anchor tour's return hour
def _hours(
    ctx: ModelContext, anchor: np.ndarray, first: np.ndarray, instance: np.ndarray, chooser: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    settings, tours, entry = ctx.settings, ctx.tours, ctx.coefficients.out_of_home
    clock = (settings.day_start + np.arange(terms.HOURS)) % terms.HOURS
    utility = np.zeros((len(settings.purposes), terms.HOURS, DURATIONS))  # by anchor purpose
    for name in entry["anchors"]:
        leaving, away = entry["departure"][name], entry["duration"][name]
        utility[settings.purposes.index(name)] = leaving[clock, None] + np.array(away)
    start = np.repeat(np.arange(terms.HOURS), DURATIONS)  # of every pair of hour of leaving and hours away
    end = start + np.tile(np.arange(DURATIONS), terms.HOURS)
    utility = utility.reshape(len(settings.purposes), -1)
    alt = _rng.alt_keys(np.repeat(clock, DURATIONS) * DURATIONS + end - start)
    opened = np.zeros(utility.shape, bool)  # the pairs that some tour could take

    out, ret = np.zeros(len(anchor), np.int64), np.zeros(len(anchor), np.int64)
    for k in range(1, entry["max_per_tour"] + 1):  # each after the one before it
        turn = np.flatnonzero(instance == k)
        for i in range(0, len(turn), _BLOCK):
            at = turn[i : i + _BLOCK]
            available = (start >= first[at, None]) & (end <= tours.ret_hour[anchor[at], None])
            if k > 1:  # the rows of an anchor tour are next to each other
                available &= start >= ret[at - 1, None]
            purpose = tours.purpose[anchor[at]]
            for r in np.unique(purpose).tolist():
                opened[r] |= available[purpose == r].any(axis=0)
            chosen = _choice.mnl_choose(utility[purpose], chooser[at], alt, available)
            out[at], ret[at] = start[chosen], end[chosen]
    by_hour = opened.reshape(len(settings.purposes), terms.HOURS, DURATIONS).any(axis=2)
    ctx.out_of_home_open["out_of_home_hours"] = by_hour
    return out, ret


# The mode of each out-of-home tour among those its anchor tour's mode allows, by the time and money of both legs on the
# skims of the period of leaving; -1 where none is available
def _modes(
    ctx: ModelContext,
    anchor: np.ndarray,
    purpose: np.ndarray,
    destination: np.ndarray,
    out: np.ndarray,
    ret: np.ndarray,
    chooser: np.ndarray,
) -> np.ndarray:
    settings, tours, population, skims = ctx.settings, ctx.tours, ctx.population, ctx.skims
    entry, table = ctx.coefficients.out_of_home, settings._mode_table
    mode_terms = ctx.coefficients.departure_mode.mode_terms
    operating = settings._los_params[terms.LOS_PARAMS.index("operating_cost_per_km")]
    allowed = entry["allowed"][tours.mode[anchor]]  # (tours, modes)
    origin, period = tours.destination[anchor], settings._hour_period[out]
    V = np.full((len(anchor), len(table.names)), -np.inf)
    for m in np.flatnonzero(allowed.any(axis=0)).tolist():
        kind = table.kind[m]
        at = np.flatnonzero(allowed[:, m])
        person, household = tours.person_index[anchor[at]], tours.household_index[anchor[at]]
        p, o, d = period[at], origin[at], destination[at]
        minutes = _minutes(ctx, m, p, o, d) + _minutes(ctx, m, p, d, o)
        money = np.zeros(len(at))
        if kind in (_CAR_DRIVER, _CAR_PASSENGER):
            km = skims._road[p, _DISTANCE, o, d].astype(np.float64) + skims._road[p, _DISTANCE, d, o]
            money = operating * km + skims._road[p, _TOLL, o, d] + skims._road[p, _TOLL, d, o]
        if kind == _CAR_PASSENGER:
            money *= mode_terms[purpose[at], terms.MODE_TERMS.index("passenger_cost_share")]
        elif kind == _CAR_DRIVER:
            cost = ctx.landuse.column(settings.parking_cost_column)[d]
            if (priced := parking.zones(ctx)) is not None:
                rate, cap = (values[d] for values in priced)
                cost = cost + np.minimum(rate * np.maximum(ret[at] - out[at], 1), cap)
            money += mode_terms[purpose[at], terms.MODE_TERMS.index("parking_share")] * cost
            minutes[(ctx.segment[household] == 0) | (population.age[person] < settings.driving_age)] = np.inf
        elif kind == _TRANSIT:
            fare = settings._fare_class[population.person_type[person]]
            group = table.transit[m]
            base, extra, per_km = settings._fares[fare, group].T
            for a, b in ((o, d), (d, o)):
                boardings = _transit(ctx, m, p, a, b)[1]
                km = skims._road[p, _DISTANCE, a, b]
                money += base + extra * (boardings - 1) + per_km * np.where(np.isfinite(km), km, 0)
                if ctx.zone_fares is not None:
                    zone = ctx.zone_fares.zone
                    money += ctx.zone_fares.fare[fare, group, zone[a], zone[b]]
        with np.errstate(invalid="ignore"):  # inf - inf of a mode without the leg, which is left out
            utility = entry["constant"][purpose[at], m] + entry["time"] * minutes + entry["cost"] * money
        V[at, m] = np.where(np.isfinite(minutes) & np.isfinite(utility), utility, -np.inf)
    opened = np.zeros((len(settings.purposes), len(table.names)), bool)
    for r in np.unique(purpose).tolist():
        opened[r] = np.isfinite(V[purpose == r]).any(axis=0)
    ctx.out_of_home_open["out_of_home_mode_shares"] = opened
    return _choice.mnl_choose(V, chooser, _rng.alt_keys(table.code), np.isfinite(V))
