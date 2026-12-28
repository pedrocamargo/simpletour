"""Calibration of a visitor model, behind `VisitorModel.calibrate`.

First the parties, whose totals and lodging zones follow from their targets; then the choices, with the calibration of
`DemandModel` on the persons of the parties, so that every measure counts persons; then the gateway trips, on expected
values.
"""

from __future__ import annotations

import dataclasses
import logging
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import yaml

from simpletour import _calibration
from simpletour._context import ModelContext
from simpletour._data.settings import _read_yaml, check_mapping, check_number
from simpletour.visitors import _gateways, _parties
from simpletour.visitors._files import LEGS

if TYPE_CHECKING:
    from simpletour.visitors._model import VisitorModel

MEASURES = ("visitor_totals", "visitor_counts", "gateway_trips")
COLUMNS = ["measure", "purpose", "category", "target", "initial", "final"]

logger = logging.getLogger("simpletour")


def calibrate(model: VisitorModel, targets_path: str | Path, max_iterations: int, tolerance: float) -> pd.DataFrame:
    path = Path(targets_path)
    raw = check_mapping(_read_yaml(path), path.name, (*_calibration.MEASURES, *MEASURES), what="section")
    reports = []
    if rows := _synthesis(model, raw, path.name):
        model._new_parties()
        reports.append(pd.DataFrame(rows, columns=COLUMNS))

    def gateways() -> pd.DataFrame:
        rows = _gateway_trips(model, raw["gateway_trips"], path.name, max_iterations, tolerance)
        model._new_parties()  # who arrives and leaves follows the shares
        return pd.DataFrame(rows, columns=COLUMNS)

    # Before the choices, which may follow who arrives and leaves, and after them, as who has a car moves the modes
    first = gateways() if "gateway_trips" in raw else None
    if rest := {name: section for name, section in raw.items() if name not in MEASURES}:
        model._ready()
        with (
            tempfile.TemporaryDirectory() as folder
        ):  # the other sections, as the calibration of the choices reads them
            own = Path(folder) / path.name
            own.write_text(yaml.safe_dump(rest, sort_keys=False), encoding="utf-8")
            choices = _calibration.calibrate(_persons(model._context), own, max_iterations, tolerance)
        reports.append(choices)
    if first is not None:
        reports.append(gateways().assign(initial=first.initial))
    model.run()
    return pd.concat(reports, ignore_index=True)


def _positive(value: Any, where: str) -> float:
    number = check_number(value, where)
    if number <= 0:
        raise ValueError(f"{where}: targets must be positive")
    return number


def _synthesis(model: VisitorModel, raw: dict, file: str) -> list[tuple]:
    """Set the nights of the segments and the persons of day visitors to `visitor_totals` and the zone factors to
    `visitor_counts`, and return their rows of the report, of expected persons"""
    visitors, landuse, rows = model._visitors, model._context.landuse, []
    per_night = visitors.day_factor / 365  # persons on the day per visitor-night a year
    where = f"{file}: visitor_totals"
    totals = check_mapping(raw.get("visitor_totals"), where, tuple(visitors.names), what="segment")
    for segment, value in totals.items():
        at = f"{where}.{segment}"
        day = visitors.day_visitors.get(segment)
        kinds = ("persons",) if day else ("persons", "person_nights")
        value = check_mapping(value if isinstance(value, dict) else {"persons": value}, at, kinds)
        if len(value) != 1:
            raise ValueError(f"{at}: give persons or person_nights")
        ((kind, target),) = value.items()
        target = _positive(target, f"{at}.{kind}")
        if day:
            rows.append(("visitor_totals", segment, kind, target, day["persons"], target))
            day["persons"] = target
            continue
        unit = per_night if kind == "persons" else 1.0
        rows.append(("visitor_totals", segment, kind, target, visitors.nights[segment] * unit, target))
        visitors.nights[segment] = target / unit

    if "visitor_counts" not in raw:
        return rows
    where = f"{file}: visitor_counts"
    section = check_mapping(raw["visitor_counts"], where, ("by", "persons"), ("persons",))
    column = section.get("by")
    if column is not None and column not in landuse.columns:
        raise ValueError(f"{where}.by: land use has no numeric column {column!r}")
    districts = landuse.zone_ids if column is None else landuse.column(column)
    given = check_mapping(section["persons"], f"{where}.persons")
    goal = np.array([_positive(value, f"{where}.persons.{key}") for key, value in given.items()])
    group = pd.Index(list(given)).get_indexer(districts)  # -1: a zone without a target
    targeted = group >= 0

    def by_lodging() -> np.ndarray:  # the persons of the day by lodging type, day visitors apart
        return np.array(
            [
                sum(visitors.nights[s] * per_night * e["lodging"].get(k, 0) for s, e in visitors.segments.items())
                for k in visitors.lodging
            ]
        )

    def found() -> np.ndarray:  # expected persons of each district with a target
        persons = _parties.beds(visitors, landuse) @ by_lodging()
        return np.bincount(group[targeted], persons[targeted], len(goal))

    initial = found()
    if (initial <= 0).any():
        raise ValueError(f"{where}.persons.{list(given)[int(np.argmin(initial))]}: no zone there with lodging")
    total, wanted = by_lodging().sum(), goal
    lodges = (_parties.beds(visitors, landuse)[:, by_lodging() > 0] > 0).any(axis=1)
    if targeted[lodges].all():  # every zone with lodging: the counts set the total, or visitor_totals does
        if visitors.segments.keys() & totals.keys():
            wanted = goal * total / goal.sum()
        else:
            visitors.nights = {s: nights * goal.sum() / total for s, nights in visitors.nights.items()}
    elif goal.sum() >= total:
        rest = "while other zones lodge visitors too"
        raise ValueError(f"{where}: {goal.sum():.0f} persons counted, of {total:.0f} on the day, {rest}")

    factors = np.ones(len(landuse.zone_ids))
    for zone, factor in visitors.zone_factors.items():
        factors[landuse.index(np.array([zone]))[0]] = factor
    for _ in range(200):
        ratio = wanted / found()
        if np.abs(ratio - 1).max() <= 1e-6:
            break
        factors[targeted] *= ratio[group[targeted]]
        pairs = zip(landuse.zone_ids.tolist(), factors.tolist(), strict=True)
        visitors.zone_factors = {zone: factor for zone, factor in pairs if factor != 1}
    report = zip(given, goal.tolist(), initial.tolist(), found().tolist(), strict=True)
    return rows + [("visitor_counts", "all", key, target, before, after) for key, target, before, after in report]


def _persons(ctx: ModelContext) -> ModelContext:
    """`ctx` with every member of a party as a party of its own, so that each of its measures is of persons

    Members keep the party's ids, which key the draws: each makes the party's choices."""
    population = ctx.population
    member = np.repeat(np.arange(len(population.household_id)), population.hh_size)
    values: dict[str, Any] = {}
    for field in dataclasses.fields(population):
        value = getattr(population, field.name)
        values[field.name] = {n: v[member] for n, v in value.items()} if isinstance(value, dict) else value[member]
    values["household_index"] = np.arange(len(member), dtype=np.int32)
    return ModelContext(
        ctx.settings,
        ctx.coefficients,
        ctx.landuse,
        type(population)(**values),
        ctx.skims,
        ctx.stations,
        ctx.centroid_ids,
        ctx.zone_fares,
    )


def _gateway_targets(model: VisitorModel, section: object, file: str) -> list[tuple]:
    """(gateway, leg, persons or vehicles, mode or None, target) of each gateway_trips target"""
    visitors, rows = model._visitors, []
    where = f"{file}: gateway_trips"
    for name, legs in check_mapping(section, where, tuple(visitors.gateways), what="gateway").items():
        for direction, value in check_mapping(legs, f"{where}.{name}", LEGS).items():
            at = f"{where}.{name}.{direction}"
            for kind, target in check_mapping(value, at, ("persons", "vehicles")).items():
                leg = LEGS.index(direction)
                if not isinstance(target, dict):
                    rows.append((name, leg, kind, None, _positive(target, f"{at}.{kind}")))
                    continue
                offered = tuple(visitors.gateways[name]["modes"])
                for mode, own in check_mapping(target, f"{at}.{kind}", offered, what="mode").items():
                    rows.append((name, leg, kind, mode, _positive(own, f"{at}.{kind}.{mode}")))
    return rows


def _day_trips(model: VisitorModel, gateway: str, leg: int) -> dict[str, np.ndarray]:
    """The persons and vehicles by mode of the day visitors of a gateway who leave it, the first trip of each of their
    tours, or return to it, the last"""
    ctx, visitors = model._context, model._visitors
    trips, population = ctx.trips, ctx.population  # in tour order, then travel order
    ends = np.diff(trips.tour_index, prepend=-1, append=-1) != 0
    party = ctx.tours.person_index[trips.tour_index]
    of_type = [False] * len(visitors.segments)
    of_type += [entry["gateway"] == gateway for entry in visitors.day_visitors.values()]
    at = (ends[:-1] if leg == 0 else ends[1:]) & np.array(of_type)[population.person_type[party]]
    mode, size = trips.mode[at], population.hh_size[party[at]]
    seats = visitors.seats[mode]
    vehicles = np.where(seats > 0, -(-size // np.maximum(seats, 1)), 0)
    n = len(ctx.settings._mode_table.names)
    return {"persons": np.bincount(mode, size, n), "vehicles": np.bincount(mode, vehicles, n)}


def _gateway_trips(
    model: VisitorModel, section: object, file: str, max_iterations: int, tolerance: float
) -> list[tuple]:
    """Move the shares of parties of each gateway and direction to its totals, and the constants of its modes to its
    targets by mode, and return the rows of the report; the trips of day visitors count and stay as they are"""
    model.run()  # the mode choice follows who has a car, and the trips of day visitors are those of their tours
    ctx, visitors = model._context, model._visitors
    targets = _gateway_targets(model, section, file)
    settings, population = ctx.settings, ctx.population
    modes, table = settings._mode_table.names, settings._mode_table
    r = settings.purposes.index(visitors.gateway_purpose)

    # The parties whose members arrive alike: of one segment and size
    land = population.hh_columns["day_visitor"] == 0
    kind = population.person_type.astype(np.int64) * 100_000 + population.hh_size
    groups = [land & (kind == k) for k in np.unique(kind[land])]
    first = [int(np.argmax(group)) for group in groups]
    size = population.hh_size[first]
    segments = list(visitors.segments.values())
    stay = np.array([segments[s]["stay_nights"] for s in population.person_type[first]])
    seats = visitors.seats
    vehicles = np.where(seats > 0, -(-size[:, None] // np.maximum(seats, 1)), 0)  # (groups, modes)
    weights = {"persons": np.broadcast_to(size[:, None], vehicles.shape), "vehicles": vehicles}
    legs = sorted({(name, leg) for name, leg, *_ in targets})

    def trips() -> dict[tuple, dict[str, np.ndarray]]:  # the expected trips by mode of each gateway and direction
        out = {}
        for name, leg in legs:
            share = visitors.gateways[name][f"{LEGS[leg]}s"]
            parties = _gateways.expected(ctx, visitors, list(visitors.gateways).index(name), leg, groups)
            parties = parties * np.minimum(share / stay, 1)[:, None]
            out[name, leg] = {what: (parties * weight).sum(axis=0) for what, weight in weights.items()}
        return out

    def measure(found: dict) -> np.ndarray:
        values = [
            found[name, leg][what].sum() if mode is None else found[name, leg][what][modes.index(mode)]
            for name, leg, what, mode, _ in targets
        ]
        return np.array(values)

    goal = np.array([target for *_, target in targets])
    day = measure({(name, leg): _day_trips(model, name, leg) for name, leg in legs})
    rest = goal - day  # of the staying visitors
    for (name, leg, what, mode, _), made, left in zip(targets, day, rest, strict=True):
        if left <= 0:
            where = f"{file}: gateway_trips.{name}.{LEGS[leg]}.{what}{f'.{mode}' if mode else ''}"
            raise ValueError(f"{where}: day visitors alone make {made:.0f}; lower their persons")
    staying = [(*target[:4], left) for target, left in zip(targets, rest.tolist(), strict=True)]
    for iteration in range(max_iterations + 1):
        found = trips()
        moved = measure(found)
        values = day + moved
        if iteration == 0:
            initial = values
        for (name, leg, what, mode, _), value in zip(targets, moved, strict=True):
            if not value > 0:
                where = f"{file}: gateway_trips.{name}.{LEGS[leg]}.{what}"
                raise ValueError(f"{where}{f'.{mode}' if mode else ''}: no such trips of staying visitors")
        error = np.abs(values / goal - 1).max()
        logger.info("gateway calibration iteration %d: largest relative error %.4f", iteration, error)
        if error <= tolerance or iteration == max_iterations:
            break
        shifts: dict[tuple, list] = {}  # of the constants, by gateway and mode
        for name, leg in legs:
            gateway, share = visitors.gateways[name], f"{LEGS[leg]}s"
            for what in weights:
                own = [(mode, target) for n, d, w, mode, target in staying if (n, d, w) == (name, leg, what)]
                if not own:
                    continue
                by_mode = found[name, leg][what]
                if own[0][0] is None:  # a total
                    gateway[share] *= own[0][1] / by_mode.sum()
                    continue
                m = [modes.index(mode) for mode, _ in own]
                wanted = np.array([target for _, target in own])
                every = {modes.index(mode) for mode in gateway["modes"] if by_mode[modes.index(mode)] > 0} <= set(m)
                if every:  # the targets set the total and the split
                    gateway[share] *= wanted.sum() / by_mode.sum()
                    shift = np.log(wanted / wanted.sum()) - np.log(by_mode[m] / by_mode[m].sum())
                else:  # a logit step of each against the others
                    persons = found[name, leg]["persons"]
                    shift = np.log(wanted / by_mode[m]) / np.maximum(1 - persons[m] / persons.sum(), 0.05)
                for (mode, _), step in zip(own, shift.tolist(), strict=True):
                    shifts.setdefault((name, mode), []).append(step)
            gateway[share] = min(gateway[share], max(entry["stay_nights"] for entry in segments))
        for (name, mode), steps in shifts.items():  # the mean of the directions, which share the constants
            nest = table.nest[modes.index(mode)]
            scale = ctx.coefficients.departure_mode.nest_scale[r, nest] if nest >= 0 else 1.0
            step = float(np.clip(np.mean(steps), -_calibration.MAX_STEP, _calibration.MAX_STEP))
            visitors.gateways[name]["modes"][mode] += step * float(scale)

    report = []
    for (name, leg, what, mode, target), before, after in zip(targets, initial, values, strict=True):
        category = f"{LEGS[leg]}.{what}" + (f".{mode}" if mode else "")
        report.append(("gateway_trips", name, category, target, float(before), float(after)))
    return report
