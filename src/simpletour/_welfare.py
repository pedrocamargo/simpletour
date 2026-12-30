"""Welfare and accessibility: the expected tours of every person and the utility of a tour, and the consumer surplus.

Everything is an expectation on the model's current skims, lot prices and long-term decisions, and nothing is drawn. The
utility of a tour, W, is in the units of the departure-time and mode choice: the destination logsum at the usual zone;
the tour destination logsum over its logsum coefficient; or, for a purpose whose destinations don't respond to the
logsum, the mean destination logsum over the destination probabilities. The expected tours, N, follow the chain of tour
frequency exactly. The surplus of a scenario against its base is half the sum of their N times the change of W: the
exact change of the logit steps below tour frequency for a tour made in both, and the rule of half for the tours that
frequency adds or removes. In currency, W is over the marginal utility of money of the purpose and VoT band.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from simpletour import _forms
from simpletour import _terms as terms
from simpletour._scenarios import between
from simpletour._steps import destination, frequency, logsums, parking
from simpletour._steps.cars import log_income
from simpletour._steps.common import UNREACHABLE_KM, money_slope, road_matrix, term_codes
from simpletour._steps.departure_mode import band_income_factors

if TYPE_CHECKING:
    from simpletour._context import ModelContext
    from simpletour._model import DemandModel

logger = logging.getLogger(__name__)

CHUNK = 2048  # persons whose chains of tour frequency are evaluated at a time, in the cache
BY = ("income_band", "purpose", "home_zone_id")  # what consumer_surplus groups by
# What it reads of the person_logsums' metadata: two digests that it compares, and the marginal utility of money
DIGESTS = ("long_term_decisions", "destination_utilities", "money")
UNITS = ("minutes", "currency")  # over |car_time| in departure_mode.yml, and over the marginal utility of money
_CAR_DRIVER, _CAR_PASSENGER = terms.KINDS.index("car_driver"), terms.KINDS.index("car_passenger")
# The kinds of mode whose car legs the traveller pays in full, and those with transit legs
_CAR_LEGS = [_CAR_DRIVER, terms.KINDS.index("park_and_ride")]
_TRANSIT_LEGS = [terms.KINDS.index(k) for k in ("transit", "park_and_ride", "kiss_and_ride", "bike_and_ride")]
_PARKED = [terms.KINDS.index(name) for name in terms.PARKED_KINDS]  # the kinds that leave a vehicle at the station


def tables(ctx: ModelContext) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The person_logsums and zone_accessibility tables, from one pass of the logsums

    The person_logsums need the long-term decisions; their `attrs` hold the digests that `consumer_surplus` compares.
    """
    if not ctx.segment.size:
        raise ValueError(
            "person_logsums needs the long-term decisions: after run, run_long_term or load_long_term_decisions"
        )
    at_zone, by_zone = _utilities(ctx, usual=True)
    return _persons(ctx, at_zone, by_zone), _zones(ctx, by_zone)


def accessibility(ctx: ModelContext) -> pd.DataFrame:
    """The zone_accessibility table, from the logsums of the purposes without a usual location"""
    return _zones(ctx, _utilities(ctx, usual=False)[1])


def consumer_surplus(
    base: DemandModel | pd.DataFrame | str | Path,
    scenario: DemandModel | pd.DataFrame | str | Path,
    by: Sequence[str] = ("income_band", "purpose"),
) -> pd.DataFrame:
    """The consumer surplus of a scenario against its base, by groups of persons

    Per person and purpose, half the sum of the expected tours of the two runs times the change of the utility of a
    tour: the exact change of the logsums of the logit steps below tour frequency for a tour made in both runs (Small
    and Rosen, 1981), and the rule of half for the tours that frequency adds or removes. Nothing is drawn, so the
    surplus has no simulation noise. The two runs must have the same persons and long-term decisions, as when the
    scenario loads the base's, and the same coefficients but for those that the scenario is about. A person whose
    utility of a tour of a purpose is finite in one run only, who gains or loses all access to it, is left out of that
    purpose's surplus and counted in `excluded`. The surplus of a purpose with `logsum: 0` is exact where its
    destination utilities and the zones within reach are the same in both runs; where the utilities differ, as when a
    scenario changes the road distances, the road times of a time term or the land use, a warning says that its surplus
    includes the moves between destinations.

    Parameters
    ----------
    base, scenario : DemandModel, pandas.DataFrame, str or Path
        A model, whose `person_logsums` this computes, the table of `person_logsums`, or a person_logsums file of
        `write_outputs`.
    by : sequence of str
        Any of `income_band`, `purpose` and `home_zone_id`; none for one row.

    Returns
    -------
    pandas.DataFrame
        One row per group of `by`: the groups, `tours_base` and `tours_scenario` (the expected tours of all its
        persons), `minutes` and `currency` (the surplus of the day, positive for a gain), and `excluded`, the persons
        left out, summed over the purposes of the row. Currency is over the marginal utility of money of each person's
        income band, the base's for both runs. A purpose whose `car_time`, or marginal utility of money in the band of
        any of its persons, is 0 has no value in that unit: NaN in its rows, and left out of rows of several purposes.

    Raises
    ------
    ValueError
        Where the persons, their home zones or income bands, the purposes or the long-term decisions differ.
    """
    if unknown := [key for key in by if key not in BY]:
        raise ValueError(f"by: unknown {unknown[0]!r}; expected any of {', '.join(BY)}")
    runs = [_person_logsums(side) for side in (base, scenario)]
    persons = ["person_id", "home_zone_id", "income_band"]
    if not runs[0][persons].equals(runs[1][persons]):
        raise ValueError("consumer_surplus: the persons, their home zones or income bands differ between the runs")
    if list(runs[0].columns) != list(runs[1].columns):
        raise ValueError("consumer_surplus: the purposes differ between the runs")
    if runs[0].attrs["long_term_decisions"] != runs[1].attrs["long_term_decisions"]:
        raise ValueError("consumer_surplus: the long-term decisions differ between the runs: load the base's")
    utilities = [json.loads(run.attrs["destination_utilities"]) for run in runs]
    names = dict.fromkeys([*utilities[0], *utilities[1]])  # the purposes with `logsum: 0` in either run
    if moved := [name for name in names if utilities[0].get(name) != utilities[1].get(name)]:
        message = "consumer_surplus: the destination utilities of %s differ: their surplus includes moves between zones"
        logger.warning(message, ", ".join(moved))
    money = [json.loads(run.attrs["money"]) for run in runs]
    band = runs[0]["income_band"].to_numpy() - 1

    purposes = [column.removesuffix("_tours") for column in runs[0].columns if column.endswith("_tours")]
    keys = [key for key in by if key != "purpose"]
    parts = []
    for name in purposes:
        tours = [run[f"{name}_tours"].to_numpy(np.float64) for run in runs]
        reached = [run[[f"{name}_{unit}" for unit in UNITS]].notna().any(axis=1).to_numpy() for run in runs]
        both, half = reached[0] & reached[1], 0.5 * (tours[0] + tours[1])
        columns = {key: runs[0][key] for key in keys} | {"tours_base": tours[0], "tours_scenario": tours[1]}
        for unit in UNITS:
            before, after = (run[f"{name}_{unit}"].to_numpy(np.float64) for run in runs)
            if unit == "currency":  # the scenario's utility in the base's money
                at = [np.take(run_money[name], band, mode="clip") for run_money in money]  # one value, or by band
                with np.errstate(divide="ignore", invalid="ignore"):  # 0: no value in currency
                    after = after * (at[1] / at[0])
            change = np.where(both, half * (after - before), 0.0)
            columns[unit] = change if np.isfinite(change).all() else np.nan  # NaN: a unit without a value
        columns["excluded"] = reached[0] != reached[1]
        part = _sum(pd.DataFrame(columns), keys)
        parts.append(part.assign(purpose=pd.Categorical([name] * len(part), purposes)) if "purpose" in by else part)
    return _sum(pd.concat(parts, ignore_index=True), list(by))


def _utilities(ctx: ModelContext, usual: bool) -> tuple[dict[int, np.ndarray], dict[int, tuple[np.ndarray, ...]]]:
    """By purpose, from one pass over the groups of the logsums: with a usual location (if `usual`), the logsum at the
    usual zone of every person, NaN without one; without, its accessibility A and the utility of a tour W, by term
    segment of the purpose's destination terms (`destination.term_segment`), home zone and logsum segment (-inf where no
    zone is available)"""
    settings = ctx.settings
    at_zone, by_zone = {}, {}
    for group in logsums.plan(ctx):
        for purpose in group:
            role = settings.usual_location[purpose]
            if role and not usual:
                continue
            logsums.need(ctx, purpose)
            if role:
                zone = ctx.work_zone if role == "work" else ctx.school_zone
                persons = np.flatnonzero(zone >= 0)
                at_zone[purpose] = np.full(len(zone), np.nan)
                at_zone[purpose][persons] = logsums.at_usual_zone(ctx, role, ctx.segment, persons)
            else:
                access = logsums.accessibility(ctx, purpose)  # which fills term_accessibility
                access = ctx.term_accessibility.get(purpose, access[None])
                scale = ctx.coefficients.tour_destination[settings.purposes[purpose]]["logsum"]
                utility = access / scale if scale else destination.accessibility(ctx, purpose, True, True)
                by_zone[purpose] = access, utility
    return at_zone, by_zone


def _zones(ctx: ModelContext, by_zone: dict) -> pd.DataFrame:
    purposes, zone_ids = sorted(by_zone), ctx.landuse.zone_ids
    values = [_per_unit(_band_terms(ctx, p, by_zone[p][1]), _car_time(ctx, p)) for p in purposes]
    minutes = np.stack(values, axis=1) if values else np.empty((len(zone_ids), 0, 0), np.float32)
    _, n_purposes, n_segments = minutes.shape  # by zone, purpose and segment
    # The parts of a logsum segment: ((band * fare classes + fare class) * 5 + the segment of car sufficiency and age
    segment = np.tile(np.arange(n_segments), len(zone_ids) * n_purposes)
    own, fare_classes = segment % terms.N_LOGSUM_SEGMENTS, len(ctx.settings._fares)
    under_age = own >= terms.N_SEGMENTS
    return pd.DataFrame(
        {
            "zone_id": np.repeat(zone_ids, n_purposes * n_segments),
            "purpose": pd.Categorical.from_codes(
                np.tile(np.repeat(np.arange(n_purposes), n_segments), len(zone_ids)),
                [ctx.settings.purposes[purpose] for purpose in purposes],
            ),
            "income_band": (segment // (terms.N_LOGSUM_SEGMENTS * fare_classes) + 1).astype(np.int8),
            "fare_class": (segment // terms.N_LOGSUM_SEGMENTS % fare_classes).astype(np.int8),
            "car_sufficiency": (own - (terms.N_SEGMENTS - 1) * under_age).astype(np.int8),
            "under_driving_age": under_age,
            "minutes": minutes.ravel(),
        }
    )


# The utility of a tour of a purpose by home zone and logsum segment, from `utility` by term segment, home zone and
# logsum segment: with the entry's own destination terms or, where the logsum segments carry the income band, those
# of the band's `segments` or `by`
def _band_terms(ctx: ModelContext, purpose: int, utility: np.ndarray) -> np.ndarray:
    dims = destination.term_dims(ctx, ctx.coefficients.tour_destination[ctx.settings.purposes[purpose]])
    if ctx.bands == 1 or "income_band" not in dims:
        return utility[0]
    codes = dims["income_band"]
    stride = math.prod(len(others) + 1 for others in list(dims.values())[: list(dims).index("income_band")])
    rows = np.array([stride * (codes.index(band) + 1) if band in codes else 0 for band in range(ctx.bands)])
    column = np.arange(utility.shape[2])
    return utility[rows[column // (column.size // ctx.bands)], :, column].T


def _persons(ctx: ModelContext, at_zone: dict, by_zone: dict) -> pd.DataFrame:
    population = ctx.population
    household = population.household_index
    home, segment = population.home_zone[household], ctx.person_segment(ctx.segment)
    band = ctx.band(household)
    tours = _expected_tours(ctx, at_zone, by_zone, home, segment)
    money = _money(ctx)
    columns = {
        "person_id": population.person_id,
        "home_zone_id": ctx.landuse.zone_ids[home],
        "income_band": population.income_band[household] + 1,  # from 1
    }
    for purpose, name in enumerate(ctx.settings.purposes):
        if purpose in at_zone:
            utility = at_zone[purpose]
        else:
            utility = by_zone[purpose][1][_term_rows(ctx, purpose, np.arange(len(home))), home, segment]
        columns[f"{name}_tours"] = np.where(np.isfinite(utility), tours[purpose], 0.0)  # a tour that can't be made
        coefficients = _car_time(ctx, purpose), money[purpose, 0 if band is None else band]
        for unit, coefficient in zip(UNITS, coefficients, strict=True):
            columns[f"{name}_{unit}"] = _per_unit(utility, coefficient)
    frame = pd.DataFrame(columns)
    by_purpose = dict(zip(ctx.settings.purposes, money.tolist(), strict=True))
    frame.attrs.update(_digests(ctx) | {"money": json.dumps(by_purpose)})
    return frame


# The term segment of the destination terms of a purpose that each of the `persons` has
def _term_rows(ctx: ModelContext, purpose: int, persons: np.ndarray) -> np.ndarray | int:
    return destination.term_segment(ctx, ctx.coefficients.tour_destination[ctx.settings.purposes[purpose]], persons)


def _expected_tours(ctx: ModelContext, at_zone: dict, by_zone: dict, home: np.ndarray, segment: np.ndarray):
    """The expected tours of every purpose and person, float32 [purposes, persons]

    The chain of binary logits of `frequency.run`, evaluated exactly: the tours of a purpose depend on the number of
    tours of the purposes before it, whose distribution is carried from purpose to purpose. A worker of a hybrid tier
    makes work tours on a day with a commute, with the tier's `commute_probability`.
    """
    settings, population = ctx.settings, ctx.population
    n = len(population.person_id)
    income = log_income(population.income)[population.household_index]
    tiers = ctx.coefficients.work_location["work_from_home"]["hybrid"].values()
    commutes = np.array([1.0, 0.0, *(tier["commute_probability"] for tier in tiers)])[ctx.wfh_tier]  # by tier code
    tours = np.zeros((len(settings.purposes), n), np.float32)
    for start in range(0, n, CHUNK):
        persons = np.arange(start, min(start + CHUNK, n))
        so_far = np.ones((persons.size, 1))  # the probability of each number of tours so far, from 0
        for purpose, role in enumerate(settings.usual_location):
            if role:
                logsum = at_zone[purpose][persons]  # NaN: no usual zone, and no tours
                access = np.where(np.isnan(logsum), 0.0, logsum)
            else:
                access = by_zone[purpose][0][_term_rows(ctx, purpose, persons), home[persons], segment[persons]]
            section = ctx.coefficients.tour_frequency[settings.purposes[purpose]]
            value = frequency.utility(ctx, purpose, persons, access, np.zeros(persons.size), income[persons])
            width, term = so_far.shape[1], section["tours_so_far"]
            so_far_of = np.arange(1 if _forms.is_zero(term) else width)[:, None]  # by 1 or persons, with `by`
            effect = _forms.evaluate(term, so_far_of, term_codes(ctx, term, persons))
            steps = np.exp(-(effect - effect[0])).T  # exp(-utility) is linear in these, by tours so far
            constants, most = section["constant"], int(settings._max_tours[purpose])
            after = np.zeros((persons.size, width + most))
            mass, expected = so_far, np.zeros(persons.size)  # mass: tours so far, and at least k tours of the purpose
            for k in range(most):
                with np.errstate(over="ignore"):  # an infinite exp(-utility) is right: the tour is never made
                    odds = np.exp(-(value + constants[min(k, len(constants) - 1)]))[:, None] * steps  # of no tour
                made = mass / (1.0 + odds)
                after[:, k : k + width] += mass - made
                mass = made
                expected += mass.sum(axis=1)
            after[:, most:] += mass
            if role:  # the tours of those with the usual zone, and of a hybrid worker on a day with a commute
                share = np.where(np.isnan(logsum), 0.0, commutes[persons] if role == "work" else 1.0)
                expected *= share
                after *= share[:, None]
                after[:, :width] += (1.0 - share)[:, None] * so_far
            tours[purpose, persons] = expected
            so_far = after
    fixed = population.fixed_purposes(np.arange(n))  # one tour of that purpose, in place of tour frequency
    if (given := fixed >= 0).any():
        tours[:, given] = fixed[given] == np.arange(len(tours))[:, None]
    return tours


def _money(ctx: ModelContext) -> np.ndarray:
    """The marginal utility of money by purpose and VoT band, float64

    Where it varies with what is paid or the distance, with `log_cost` or `cost_distance_elasticity`, it is at the
    average tour of the purpose and band: at the mean of what the run's tours paid and of their road distance from home
    to the destination; without such tours, at a payment of 0 and the reference distance. Times the band's mean income
    factor.
    """
    coefficients = ctx.coefficients.departure_mode
    mode_terms, cost = coefficients.mode_terms, coefficients.cost_by_band
    log, alpha, reference = (
        mode_terms[:, terms.MODE_TERMS.index(name)]
        for name in ("log_cost", "cost_distance_elasticity", "cost_distance_reference")
    )
    formed = (log != 0) | (alpha != 0)
    names = [name for name, is_formed in zip(ctx.settings.purposes, formed, strict=True) if is_formed]
    paid, km = np.zeros(cost.shape), np.broadcast_to(reference[:, None], cost.shape)
    tours = ctx.tours
    if names and (tours.mode >= 0).any():
        band = ctx.band(tours.household_index)
        cell = tours.purpose.astype(np.intp) * cost.shape[1] + (0 if band is None else band)
        home_to_destination = road_matrix(ctx, "distance")[tours.origin, tours.destination]
        # a pair without a road path isn't damped: it counts at the reference distance
        home_to_destination = np.where(
            home_to_destination < UNREACHABLE_KM, home_to_destination, reference[tours.purpose]
        )
        count = np.bincount(cell, minlength=cost.size).reshape(cost.shape)
        paid, km = (
            np.where(count, np.bincount(cell, values, cost.size).reshape(cost.shape) / np.maximum(count, 1), without)
            for values, without in ((_tour_paid(ctx), paid), (home_to_destination, km))
        )
    elif names:
        message = "person_logsums: no tours, so the currency of %s is at a payment of 0 and the reference distance; "
        logger.warning(message + "consumer_surplus takes its base's", ", ".join(names))
    money = np.abs(money_slope(mode_terms, cost, paid, km))
    if (factors := band_income_factors(ctx, mode_terms)) is not None:
        money = money * factors
    return money


def _tour_paid(ctx: ModelContext) -> np.ndarray:
    """What each tour pays, in currency, float64: what its departure time and mode choice count

    The legs between home and the destination, through the chosen stations, in the chosen periods: driving costs and
    tolls, transit fares, the lot's daily cost and the parking at the destination. Stops are left out.
    """
    settings, stations, skims, tours = ctx.settings, ctx.stations, ctx.skims, ctx.tours
    table = settings._mode_table
    kind = table.kind[tours.mode]
    paid = parking.paid(ctx, tours)
    for row, mode in enumerate(np.flatnonzero(np.isin(table.kind, _PARKED))):  # the parked modes
        at = tours.mode == mode
        paid[at] += np.atleast_2d(stations.daily_cost)[row, tours.out_station[at]]

    share = ctx.coefficients.departure_mode.mode_terms[tours.purpose, terms.MODE_TERMS.index("passenger_cost_share")]
    share = np.where(kind == _CAR_PASSENGER, share, np.isin(kind, _CAR_LEGS))
    driven = np.flatnonzero(share)
    riding = np.flatnonzero(np.isin(kind, _TRANSIT_LEGS))
    mode, fare_class = tours.mode[riding], settings._fare_class[ctx.population.person_type[tours.person_index[riding]]]
    group = table.transit[mode]
    base, per_extra, per_km = settings._fares[fare_class, group].T
    per_operating_km = settings._los_params[terms.LOS_PARAMS.index("operating_cost_per_km")]
    road = skims._road, skims._road_zs, skims._road_sz
    transit = skims._transit, skims._transit_zs, skims._transit_sz
    centroid = np.append(stations.index, -1)  # of each station; -1 for none
    legs = ((False, tours.out_period, tours.out_station), (True, tours.ret_period, tours.ret_station))
    for back, period, station in legs:
        far = np.where(station >= 0, centroid[station], tours.destination)  # the car leg is between home and it
        near = np.where(station >= 0, centroid[station], tours.origin)  # transit is between it and the destination

        start, end = (far, tours.origin) if back else (tours.origin, far)
        of_leg = period[driven], start[driven], end[driven]
        km, toll = (
            between(ctx, road, of_leg[0], terms.ROAD_FIELDS.index(field), *of_leg[1:]) for field in ("distance", "toll")
        )
        paid[driven] += share[driven] * (per_operating_km * km + toll)

        start, end = (tours.destination, near) if back else (near, tours.destination)
        of_leg = start[riding], end[riding]
        matrix = group * len(skims.transit_periods) + skims._transit_period_of[period[riding]]
        boardings = between(ctx, transit, matrix, terms.TRANSIT_FIELDS.index("boardings"), *of_leg)
        km = between(ctx, road, period[riding], terms.ROAD_FIELDS.index("distance"), *of_leg)
        fare = base + per_extra * np.maximum(boardings - 1.0, 0.0) + per_km * np.where(np.isfinite(km), km, 0.0)
        if (zone_fares := ctx.zone_fares) is not None:
            home_end = np.where(  # the fare zone of the station, or of home
                station >= 0, np.append(zone_fares.station, -1)[station], zone_fares.zone[tours.origin]
            )[riding]
            other = zone_fares.zone[tours.destination[riding]]
            start, end = (other, home_end) if back else (home_end, other)
            fare = fare + zone_fares.fare[fare_class, group, start, end]
        paid[riding] += fare
    return paid


def _car_time(ctx: ModelContext, purpose: int) -> np.float64:
    return np.abs(ctx.coefficients.departure_mode.mode_terms[purpose, terms.MODE_TERMS.index("car_time")])


def _per_unit(utility: np.ndarray, coefficient: np.ndarray | np.float64) -> np.ndarray:
    """A utility of the departure-time and mode choice in a unit, float32: over |car_time| of the purpose, or over the
    marginal utility of money of each value; NaN where it isn't finite, or for a coefficient of 0"""
    with np.errstate(divide="ignore", invalid="ignore"):  # a term of 0 gives inf or NaN
        value = utility / coefficient
    return np.where(np.isfinite(value), value, np.nan).astype(np.float32)


def _digests(ctx: ModelContext) -> dict[str, str]:
    """What consumer_surplus compares: a digest of the long-term decisions, and a digest of the destination utilities
    without the logsum (sizes, distance and time terms, zone terms) of each purpose with `logsum: 0`, by name"""
    decisions = hashlib.blake2b(digest_size=16)
    for array in (ctx.landuse.zone_ids, ctx.work_zone, ctx.school_zone, ctx.wfh_tier, ctx.cars):
        decisions.update(np.ascontiguousarray(array))
    zero = {name: entry for name, entry in ctx.coefficients.tour_destination.items() if not entry["logsum"]}
    distance = hashlib.blake2b(road_matrix(ctx, "distance")).digest() if zero else b""
    utilities = {}
    for name, entry in zero.items():
        digest = hashlib.blake2b(distance, digest_size=16)
        digest.update(destination.zone_utility(ctx, entry))
        own = [entry, *entry["segments"]["values"].values()]
        timed = any("time" in values and not _forms.is_zero(values["time"]) for values in own)
        if timed:
            digest.update(road_matrix(ctx, "time"))
        if entry["distance"]["form"] == "linear_log" and not timed and not entry["segments"]["values"]:  # as in 0.6
            digest.update(np.array([entry["distance"]["linear"], entry["distance"]["log"], entry["intrazonal"]]))
        else:
            terms_of_zones = [entry["distance"], entry["time"], entry["segments"], entry["intrazonal"]]
            digest.update(json.dumps(terms_of_zones, sort_keys=True).encode())
        if entry["district_pairs"] or any(values.get("same_district") for values in own):
            digest.update(destination.zone_districts(ctx))
            digest.update(json.dumps([entry["same_district"], entry["district_pairs"]]).encode())
        utilities[name] = digest.hexdigest()
    return {"long_term_decisions": decisions.hexdigest(), "destination_utilities": json.dumps(utilities)}


def _person_logsums(side: DemandModel | pd.DataFrame | str | Path) -> pd.DataFrame:
    """The person_logsums of a model, a table or a file of `write_outputs`, with their digests in `attrs`"""
    if isinstance(side, pd.DataFrame):
        if any(key not in side.attrs for key in DIGESTS):
            raise ValueError("consumer_surplus: not a table of person_logsums: no digests in its attrs")
        return side
    if not isinstance(side, str | Path):
        return side.person_logsums()
    table = pq.read_table(side)
    metadata = table.schema.metadata or {}
    if missing := [key for key in DIGESTS if key.encode() not in metadata]:
        where = f"{Path(side).name}: not a person_logsums file of write_outputs of 0.7"
        raise ValueError(f"{where}: no {', '.join(missing)} in its metadata")
    frame = table.to_pandas()
    frame.attrs = {key: metadata[key.encode()].decode() for key in DIGESTS}
    return frame


def _sum(frame: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """The sums of the columns by `keys`, or one row of sums without; NaN only where every value is"""
    by = keys or np.zeros(len(frame), np.int8)  # one group: an array, as pandas calls a function once per row
    return frame.groupby(by, observed=True).sum(min_count=1).reset_index(drop=not keys)
