"""Step 7: stops on the way out and back, their number, purpose and zone.

The frequency chooses which legs have stops, then each such leg how many, up to `max_per_leg`. The stops of a leg are
placed in travel order, each by its detour from the place before it to the leg's end.
"""

from __future__ import annotations

from itertools import pairwise

import numpy as np

from simpletour import _forms
from simpletour import _keys as keys
from simpletour import _terms as terms
from simpletour._context import ModelContext
from simpletour._data.containers import STOP_NAMES, Tours
from simpletour._data.settings import Settings
from simpletour._engine import _choice, _detour, _rng
from simpletour._steps import measures
from simpletour._steps.common import road_matrix, term_codes, zone_constants

_LEGS = ("outbound", "return")
# The impedance of the stops of each kind of mode, its key in stops.yml, and the class of its stop frequency terms:
# 0 car, 1 transit, 2 active. The kinds with station access make no stops
_IMPEDANCE = {"car_driver": "car", "car_passenger": "car", "transit": "transit", "walk": "walk", "bike": "bike"}
_FREQUENCY_CLASS = {"car": 0, "transit": 1, "walk": 2, "bike": 2}
_ACTIVE_FIELD = {"walk": 0, "bike": 1}  # of skims._active


def run(ctx: ModelContext) -> None:
    """Choose the stops of every tour and write their purposes and zones to `ctx.tours`"""
    tours = ctx.tours
    row_of_mode, rows = _impedance_rows(ctx.settings)
    tour, leg = _stop_legs(ctx, tours, row_of_mode, rows)
    count = _stop_numbers(ctx, tours, tour, leg, row_of_mode, rows)
    purpose = np.full((ctx.coefficients.stops["max_per_leg"], len(tour)), -1, np.int32)  # (stop of the leg, leg)
    for k, drawn in enumerate(purpose):
        at = np.flatnonzero(count > k)
        drawn[at] = _stop_purposes(ctx, tours, tour[at], leg[at], k)
    zone = _stop_zones(ctx, tours, tour, leg, purpose, row_of_mode, rows)
    tours.allow_stops(len(purpose))
    for code in range(len(STOP_NAMES)):
        for k, (purposes, zones) in enumerate(tours.stops(code)):
            purposes[:] = -1
            zones[:] = -1
            chosen = (leg == code) & (zone[k] >= 0)  # a stop without any available zone is dropped, and those after it
            purposes[tour[chosen]] = purpose[k][chosen]
            zones[tour[chosen]] = zone[k][chosen]


# The rows of the impedance factor stack: the row of each mode of the mode table (-1: no stops), and what each row is,
# with its index: its impedance and the transit group or the range in km of its modes. Modes of a kind share a row
# where their skims or ranges are the same; the walk row of the settings' range is there with transit, whose stops
# within the origin or destination zone are walked to
def _impedance_rows(settings: Settings) -> tuple[np.ndarray, dict[tuple[str, float], int]]:
    table = settings._mode_table
    row_of_mode = np.full(len(table.names), -1, np.int32)
    rows: dict[tuple[str, float], int] = {}
    for m, kind in enumerate(table.kind.tolist()):
        impedance = _IMPEDANCE.get(terms.KINDS[kind])
        if impedance is None:
            continue
        detail = {"car": 0.0, "transit": table.transit[m]}.get(impedance, table.max_km[m])
        row_of_mode[m] = rows.setdefault((impedance, float(detail)), len(rows))
    if any(impedance == "transit" for impedance, _ in rows):
        rows.setdefault(_walk(settings), len(rows))
    return row_of_mode, rows


def _walk(settings: Settings) -> tuple[str, float]:
    """The key of the walk row of the settings' range"""
    return "walk", float(settings._los_params[terms.LOS_PARAMS.index("max_walk_km")])


def _keys(ctx: ModelContext, tours: Tours, rows: np.ndarray, step: int, leg: np.ndarray | None = None) -> np.ndarray:
    return _rng.chooser_keys(
        ctx.settings.seed,
        step,
        ctx.population.person_id[tours.person_index[rows]],
        ctx.settings._purpose_codes[tours.purpose[rows]],
        tours.instance[rows],
        None if leg is None else leg + 1,
    )


# Utilities of the alternatives of `section`, frequency or number, for the tours `rows`
def _utilities(
    ctx: ModelContext,
    tours: Tours,
    rows: np.ndarray,
    section: str,
    width: int,
    row_of_mode: np.ndarray,
    impedance_rows: dict[tuple[str, float], int],
) -> np.ndarray:
    frequency_class = np.array([_FREQUENCY_CLASS[impedance] for impedance, _ in impedance_rows], np.int8)
    entries = [ctx.coefficients.stops[section][p] for p in ctx.settings.purposes]

    # Utilities by purpose, tour duration in hours and mode class: few distinct rows for millions of tours
    hours = np.arange(terms.HOURS, dtype=np.float64)
    mode_class = np.arange(3)[:, None]

    def by_purpose(name: str) -> np.ndarray:  # (purposes, 1, 1, alternatives)
        return np.array([entry[name] for entry in entries])[:, None, None]

    duration = np.array(  # a `by` term differs between travellers, and is added tour by tour
        [
            np.zeros((terms.HOURS, width))
            if entry["duration"]["form"] == "by"
            else _forms.evaluate(entry["duration"], hours)
            for entry in entries
        ]
    )[:, :, None]
    table = by_purpose("constant") + duration
    table = table + by_purpose("transit") * (mode_class == 1)
    table += by_purpose("active") * (mode_class == 2)
    V = table[
        tours.purpose[rows], tours.ret_hour[rows] - tours.out_hour[rows], frequency_class[row_of_mode[tours.mode[rows]]]
    ]
    _add_tour_terms(ctx, tours, rows, entries, V)
    return V


# Stop frequency choice -> tour row and leg (0 outbound, 1 return) of every leg with stops
def _stop_legs(
    ctx: ModelContext, tours: Tours, row_of_mode: np.ndarray, impedance_rows: dict[tuple[str, float], int]
) -> tuple[np.ndarray, np.ndarray]:
    rows = np.flatnonzero(row_of_mode[tours.mode] >= 0)
    V = _utilities(ctx, tours, rows, "frequency", 4, row_of_mode, impedance_rows)
    chosen = _choice.mnl_choose(V, _keys(ctx, tours, rows, keys.STOP_FREQUENCY), _rng.alt_keys(np.arange(4)))
    out, ret = rows[chosen & 1 > 0], rows[chosen & 2 > 0]
    return np.concatenate([out, ret]), np.repeat(np.array([0, 1], np.int8), [len(out), len(ret)])


# The number of stops of each leg that has any, from 1
def _stop_numbers(
    ctx: ModelContext,
    tours: Tours,
    tour: np.ndarray,
    leg: np.ndarray,
    row_of_mode: np.ndarray,
    impedance_rows: dict[tuple[str, float], int],
) -> np.ndarray:
    most = ctx.coefficients.stops["max_per_leg"]
    if most == 1:
        return np.ones(len(tour), np.int8)
    V = _utilities(ctx, tours, tour, "number", most, row_of_mode, impedance_rows)
    returning = np.array([ctx.coefficients.stops["number"][p]["return_leg"] for p in ctx.settings.purposes])
    V[leg == 1] += returning[tours.purpose[tour[leg == 1]]]
    chooser = _keys(ctx, tours, tour, keys.STOP_NUMBER, leg)
    return (1 + _choice.mnl_choose(V, chooser, _rng.alt_keys(np.arange(most)))).astype(np.int8)


# Add to V, the stop utilities of the tours `rows`, the terms of each tour's traveller, household, home zone, return
# hour and road distance, for the purposes that have any
def _add_tour_terms(ctx: ModelContext, tours: Tours, rows: np.ndarray, frequency: list[dict], V: np.ndarray) -> None:
    population, purpose = ctx.population, tours.purpose[rows]
    road = None
    if any(not _forms.is_zero(section["distance"]) for section in frequency):
        road = road_matrix(ctx, "distance")
    for r, section in enumerate(frequency):
        columns = (section["person_columns"], section["household_columns"], section["zone_columns"])
        hour, distance = (not _forms.is_zero(section[name]) for name in ("return_hour", "distance"))
        duration = section["duration"]["form"] == "by"
        if not (any(columns) or hour or distance or duration):
            continue
        at = np.flatnonzero(purpose == r)
        of = rows[at]
        person, home = tours.person_index[of], tours.origin[of]
        household = population.household_index[person]
        added = [(term, population.person_columns[name][person]) for name, term in columns[0].items()]
        added += [(term, population.hh_columns[name][household]) for name, term in columns[1].items()]
        added += [(term, measures.zone_column(ctx, name)[home]) for name, term in columns[2].items()]
        if duration:
            added.append((section["duration"], tours.ret_hour[of] - tours.out_hour[of]))
        if hour:
            clock = (ctx.settings.day_start + tours.ret_hour[of].astype(np.int16)) % terms.HOURS
            added.append((section["return_hour"], clock))
        if road is not None and distance:
            added.append((section["distance"], road[home, tours.destination[of]]))
        for term, x in added:
            V[at] += _forms.evaluate(term, np.asarray(x, np.float64), term_codes(ctx, term, person))


# The purpose of stop k, from 0, of each leg
def _stop_purposes(ctx: ModelContext, tours: Tours, tour: np.ndarray, leg: np.ndarray, k: int) -> np.ndarray:
    purposes = ctx.settings.purposes
    table = ctx.coefficients.stops["purpose"]
    share = np.array([[[table[t][name].get(s, 0.0) for s in purposes] for name in _LEGS] for t in purposes])
    with np.errstate(divide="ignore"):
        V = np.log(share)[tours.purpose[tour], leg]
    chooser = _keys(ctx, tours, tour, keys.STOP_PURPOSE, leg + 2 * k)
    return _choice.mnl_choose(V, chooser, _rng.alt_keys(ctx.settings._purpose_codes))


# For a linear term, out = exp(beta * impedance) where available and 0 elsewhere; for another form, whose utility is
# of the detour, the impedance itself and inf where unavailable. out_t is its transpose; impedance may be out itself
def _fill(out: np.ndarray, out_t: np.ndarray, impedance: np.ndarray, term: dict, available: np.ndarray) -> None:
    if term["form"] == "linear":
        with np.errstate(invalid="ignore"):  # 0 * inf
            np.multiply(impedance, term["value"], out=out)
        np.exp(out, out=out)
        out[~available] = 0
    else:
        _forms.check_domain(term, 0.0)  # a detour goes down to 0
        np.copyto(out, impedance)
        out[~available] = np.inf
    _detour.transpose(out, out_t)


# Zone index of every stop, (stop of the leg, leg), -1 without a stop or an available zone. `purpose` has the same
# shape, -1 without a stop
def _stop_zones(
    ctx: ModelContext,
    tours: Tours,
    tour: np.ndarray,
    leg: np.ndarray,
    purpose: np.ndarray,
    row_of_mode: np.ndarray,
    impedance_rows: dict[tuple[str, float], int],
) -> np.ndarray:
    settings, skims = ctx.settings, ctx.skims
    location = ctx.coefficients.stops["location"]
    n_zones = len(ctx.landuse.zone_ids)
    tour_destination = ctx.coefficients.tour_destination  # whose zone constants also apply to stops of the purpose
    size = np.array(
        [
            ctx.landuse.size(location["size"].get(name, {}))
            * np.exp(zone_constants(ctx.landuse, tour_destination.get(name)))
            for name in settings.purposes
        ]
    )

    outbound = leg == 0
    home, destination = tours.origin[tour], tours.destination[tour]
    start_of_leg = np.where(outbound, home, destination)
    end = np.where(outbound, destination, home)
    period = np.where(outbound, tours.out_period[tour], tours.ret_period[tour])
    row = row_of_mode[tours.mode[tour]]
    alt = _rng.alt_keys(ctx.landuse.zone_ids)

    n_rows = len(impedance_rows)
    factors = np.empty((n_rows, n_zones, n_zones), np.float32)
    factors_t = np.empty_like(factors)
    term = [location["impedance"][impedance] for impedance, _ in impedance_rows]  # by row
    # The rows of a form other than linear, whose utility is of the detour: they take the direct impedance of each stop,
    # and a transit row the utility of walking to a stop within the origin or destination zone
    formed = np.array([t["form"] != "linear" for t in term], bool)
    walked = np.zeros((n_rows, n_zones))
    for (impedance, max_km), r in impedance_rows.items():
        if impedance in _ACTIVE_FIELD:
            distance = skims._active[_ACTIVE_FIELD[impedance]]
            within = distance <= np.float32(max_km)  # on each of the two legs, as for a tour
            _fill(factors[r], factors_t[r], distance, term[r], within)

    # The utility and factor of walking within each zone, for the transit rows
    if any(impedance == "transit" for impedance, _ in impedance_rows):
        walk = impedance_rows[_walk(settings)]
        distance = np.diagonal(skims._active[_ACTIVE_FIELD["walk"]])
        utility = _forms.evaluate(term[walk], distance.astype(np.float64))
        utility[~(distance <= np.float32(_walk(settings)[1]))] = -np.inf
        within_factor = np.exp(utility).astype(np.float32) if formed[walk] else np.diagonal(factors[walk]).copy()

    # The impedance from the origins to the destinations of the legs of row r in period p
    def direct(r: int, p: int, origin: np.ndarray, destination: np.ndarray) -> np.ndarray:
        impedance, group = list(impedance_rows)[r]
        if impedance == "car":
            return np.nan_to_num(skims._road[p, 0][origin, destination], posinf=0.0)
        if impedance == "transit":
            at = int(group) * len(settings.transit_periods) + settings._transit_period_of[p]
            ivt, wait, walk_time, boardings = skims._transit[at]
            total = ivt[origin, destination] + wait[origin, destination] + walk_time[origin, destination]
            return np.where(boardings[origin, destination] > 0, total, 0)
        return np.nan_to_num(skims._active[_ACTIVE_FIELD[impedance]][origin, destination], posinf=0.0)

    # The walk and bike rows, with their distances and range: a leg with several stops is within it as a whole
    ranges = {}
    if len(purpose) > 1:
        transposed = {f: np.ascontiguousarray(skims._active[f].T) for f in _ACTIVE_FIELD.values()}
        for (impedance, max_km), r in impedance_rows.items():
            if impedance in _ACTIVE_FIELD:
                f = _ACTIVE_FIELD[impedance]
                ranges[r] = skims._active[f], transposed[f], float(np.float32(max_km))
    travelled = np.zeros(len(tour) if ranges else 0)  # km of each walk or bike leg up to the stop before

    zone = np.full(purpose.shape, -1, np.int32)

    # Choose the zone of stop k of the legs `legs`, in period p, each from its `origin`; `bound` is the range of their
    # row where it holds for the whole leg
    def place(legs: np.ndarray, k: int, p: int, origin: np.ndarray, bound: tuple | None) -> None:
        def within(of: np.ndarray) -> tuple | None:
            return None if bound is None else (bound[0], bound[1], bound[2] - travelled[of])

        chooser = _keys(ctx, tours, tour[legs], keys.STOP_LOCATION, leg[legs] + 2 * k)
        linear = ~formed[row[legs]]
        of = legs[linear]
        zone[k, of] = _detour.choose_stops(
            chooser[linear], origin[of], end[of], row[of], purpose[k][of], factors, factors_t, size, alt, within(of)
        )
        for r in np.flatnonzero(formed):
            mine = row[legs] == r
            of = legs[mine]
            zone[k, of] = _detour.choose_form_stops(
                chooser[mine],
                origin[of],
                end[of],
                direct(int(r), p, origin[of], end[of]).astype(np.float64),
                purpose[k][of],
                factors[r],
                factors_t[r],
                walked[r],
                size,
                alt,
                _forms.FORMS.index(term[r]["form"]),
                np.hstack([*_forms.key(term[r])[1:], []]),
                _forms.coefficients(term[r]),
                within(of),
            )

    # By period, then factor row and origin so that the kernel reads the factor rows in order
    order = np.argsort((period.astype(np.int64) * n_rows + row) * n_zones + start_of_leg)
    bounds = np.searchsorted(period[order], np.arange(len(settings.periods) + 1))
    for p, (start, stop) in enumerate(pairwise(bounds)):
        if start == stop:
            continue
        now = order[start:stop]
        for (impedance, group), r in impedance_rows.items():
            if impedance == "car":
                time = skims._road[p, 0]
                _fill(factors[r], factors_t[r], time, term[r], np.isfinite(time))
            elif impedance == "transit":
                at = int(group) * len(settings.transit_periods) + settings._transit_period_of[p]
                ivt, wait, walk_time, boardings = skims._transit[at]
                total = np.add(ivt, wait, out=factors[r])
                total += walk_time
                _fill(factors[r], factors_t[r], total, term[r], boardings > 0)
                # There is no intrazonal transit: a transit tour walks to a stop in its own origin or destination zone
                if formed[r]:
                    walked[r] = utility
                for matrix in (factors[r], factors_t[r]):
                    np.fill_diagonal(matrix, 0 if formed[r] else within_factor)
        # The stops of each leg in turn, each from the zone of the one before
        origin = start_of_leg
        for k in range(len(purpose)):
            found = purpose[k][now] >= 0  # not on a leg without stop purposes
            if k:
                placed = now[zone[k - 1][now] >= 0]
                for r, (km, _, _) in ranges.items():
                    of = placed[row[placed] == r]
                    travelled[of] += km[origin[of], zone[k - 1][of]]
                origin = zone[k - 1]
                found &= origin[now] >= 0
            drawn = now[found]
            if k:
                drawn = drawn[np.argsort(row[drawn].astype(np.int64) * n_zones + origin[drawn])]
            # The walk and bike legs with several stops apart, by row: each of their stops has what is left of the range
            bounded = np.isin(row[drawn], list(ranges))
            if ranges:
                bounded &= purpose[1][drawn] >= 0
            place(drawn[~bounded], k, p, origin, None)
            for r, bound in ranges.items():
                place(drawn[bounded & (row[drawn] == r)], k, p, origin, bound)
            if not k and ranges:  # without a zone within the range, a leg has the one stop that it would have alone
                place(drawn[bounded & (zone[0][drawn] < 0)], k, p, origin, None)
    return zone
