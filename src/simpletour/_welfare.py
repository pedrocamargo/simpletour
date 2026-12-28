"""Welfare and accessibility: the expected tours of every person and the utility of a tour, and the consumer surplus.

Everything is an expectation on the model's current skims, lot prices and long-term decisions, and nothing is drawn. The
utility of a tour, W, is in the units of the departure-time and mode choice: the destination logsum at the usual zone;
the tour destination logsum over its logsum coefficient; or, for a purpose whose destinations don't respond to the
logsum, the mean destination logsum over the destination probabilities. The expected tours, N, follow the chain of tour
frequency exactly. The surplus of a scenario against its base is half the sum of their N times the change of W: the
exact change of the logit steps below tour frequency for a tour made in both, and the rule of half for the tours that
frequency adds or removes.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from simpletour import _forms
from simpletour import _terms as terms
from simpletour._steps import destination, frequency, logsums
from simpletour._steps.cars import log_income
from simpletour._steps.common import road_matrix
from simpletour._steps.departure_mode import band_income_factors

if TYPE_CHECKING:
    from simpletour._context import ModelContext
    from simpletour._model import DemandModel

logger = logging.getLogger(__name__)

CHUNK = 2048  # persons whose chains of tour frequency are evaluated at a time, in the cache
BY = ("income_band", "purpose", "home_zone_id")  # what consumer_surplus groups by
DIGESTS = ("long_term_decisions", "destination_utilities")  # what it compares, in the person_logsums' metadata
UNITS = ("minutes", "currency")  # over |car_time| and over |cost| of the VoT band, in departure_mode.yml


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
        left out, summed over the purposes of the row. Currency is over the `cost` of each person's income band. A
        purpose whose `car_time` is 0, or whose `cost` is 0 in the band of any of its persons, has no value in that
        unit: NaN in its rows, and left out of rows of several purposes.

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
                access = ctx.term_accessibility.get(purpose, logsums.accessibility(ctx, purpose)[None])
                scale = ctx.coefficients.tour_destination[settings.purposes[purpose]]["logsum"]
                utility = access / scale if scale else destination.accessibility(ctx, purpose, True, True)
                by_zone[purpose] = access, utility
    return at_zone, by_zone


def _zones(ctx: ModelContext, by_zone: dict) -> pd.DataFrame:
    purposes, zone_ids = sorted(by_zone), ctx.landuse.zone_ids
    values = [_per_unit(ctx, purpose, by_zone[purpose][1][0], "minutes") for purpose in purposes]  # the own terms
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


def _persons(ctx: ModelContext, at_zone: dict, by_zone: dict) -> pd.DataFrame:
    population = ctx.population
    household = population.household_index
    home, segment = population.home_zone[household], ctx.person_segment(ctx.segment)
    band = ctx.band(household)
    tours = _expected_tours(ctx, at_zone, by_zone, home, segment)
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
        for unit in UNITS:
            columns[f"{name}_{unit}"] = _per_unit(ctx, purpose, utility, unit, band)
    frame = pd.DataFrame(columns)
    frame.attrs.update(_digests(ctx))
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
            effect = _forms.evaluate(term, np.arange(1 if _forms.is_zero(term) else width))
            steps = np.exp(-(effect - effect[0]))  # exp(-utility) is linear in these, by tours so far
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
    return tours


def _per_unit(
    ctx: ModelContext, purpose: int, utility: np.ndarray, unit: str, band: np.ndarray | None = None
) -> np.ndarray:
    """A utility of the departure-time and mode choice in a unit, float32: over |car_time| of the purpose, or over
    |cost| of the purpose and VoT band, by the `band` of each value (`ModelContext.band`); NaN where it isn't finite, or
    for a term of 0"""
    coefficients = ctx.coefficients.departure_mode
    if unit == "minutes":
        coefficient = np.abs(coefficients.mode_terms[purpose, terms.MODE_TERMS.index("car_time")])
    else:
        of_band = 0 if band is None else band
        coefficient = np.abs(coefficients.cost_by_band[purpose, of_band])
        if (factors := band_income_factors(ctx, coefficients.mode_terms)) is not None:
            coefficient = coefficient * factors[purpose, of_band]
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
    if any(key.encode() not in metadata for key in DIGESTS):
        raise ValueError(f"{Path(side).name}: not a person_logsums file of write_outputs: no digests in its metadata")
    frame = table.to_pandas()
    frame.attrs = {key: metadata[key.encode()].decode() for key in DIGESTS}
    return frame


def _sum(frame: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """The sums of the columns by `keys`, or one row of sums without; NaN only where every value is"""
    by = keys or np.zeros(len(frame), np.int8)  # one group: an array, as pandas calls a function once per row
    return frame.groupby(by, observed=True).sum(min_count=1).reset_index(drop=not keys)
