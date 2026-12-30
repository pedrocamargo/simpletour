"""Calibration of a visitor model, behind `VisitorModel.calibrate`.

First the parties, whose totals and lodging zones follow from their targets; then the choices, with the calibration of
`DemandModel` on the parties, whose measures count persons; then the gateway trips, on expected values.
"""

from __future__ import annotations

import logging
import statistics
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import yaml

from simpletour import _calibration, _terms, _trips
from simpletour._data.settings import _read_yaml, check_mapping, check_number
from simpletour._steps import long_term
from simpletour._steps.cars import N_CARS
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
    if not any(raw.values()):
        raise ValueError(f"{path.name}: no targets")
    _check_car_targets(model, raw, path.name)
    reports, choices = [], None
    if synthesis := _synthesis(model, raw, path.name):
        model._new_parties()
        reports.append(pd.DataFrame(synthesis, columns=COLUMNS))

    def gateways() -> tuple[pd.DataFrame, bool]:
        rows, moved = _gateway_trips(model, raw["gateway_trips"], path.name, max_iterations, tolerance)
        model._new_parties()  # who arrives and leaves follows the shares
        return pd.DataFrame(rows, columns=COLUMNS), moved

    def choose(targets: Path, iterations: int) -> pd.DataFrame:
        model._ready()
        ctx = model._context
        return _calibration.calibrate(ctx, targets, iterations, tolerance, ctx.population.hh_size)

    # Before the choices, which may follow who arrives and leaves, and after them, as who has a car moves the modes
    first = gateways()[0] if "gateway_trips" in raw else None
    histories = []  # of each calibration of the choices
    rest = {name: section for name, section in raw.items() if name not in MEASURES}
    with tempfile.TemporaryDirectory() as folder:
        own = Path(folder) / path.name  # the other sections, as the calibration of the choices reads them
        own.write_text(yaml.safe_dump(rest, sort_keys=False), encoding="utf-8")
        if rest:
            choices = choose(own, max_iterations)
            histories.append(choices.attrs["history"])
            reports.append(choices)
        if first is not None:
            last, moved = gateways()
            if choices is not None:
                for _ in range(max_iterations):  # the choices and the gateways in turn, until neither moves
                    if not moved:
                        break
                    histories.append(choose(own, max_iterations).attrs["history"])
                    if histories[-1].shape[1] == 1:
                        break
                    last, moved = gateways()
                choices["final"] = choose(own, 0)["final"]  # the new shares change who arrives and leaves
            reports.append(last.assign(initial=first.initial))
    model.run()
    report = pd.concat(reports, ignore_index=True).reindex(columns=[*COLUMNS[:4], "goal", *COLUMNS[4:]])
    if choices is not None:
        history = pd.concat(histories, axis=1, ignore_index=True).rename_axis(columns="iteration")
        report.attrs["history"] = history.set_axis(history.index + len(synthesis))
    return report


def _positive(value: Any, where: str) -> float:
    number = check_number(value, where)
    if number <= 0:
        raise ValueError(f"{where}: targets must be positive")
    return number


def _synthesis(model: VisitorModel, raw: dict, file: str) -> list[tuple]:
    """Set the nights of the segments and the persons of day visitors to `visitor_totals` and the zone factors to
    `visitor_counts`, and return their rows of the report, of expected persons"""
    visitors, landuse = model._visitors, model._context.landuse
    per_night = visitors.day_factor / 365  # persons on the day per visitor-night a year
    where = f"{file}: visitor_totals"
    totals = check_mapping(raw.get("visitor_totals"), where, tuple(visitors.names), what="segment")

    def total_of(segment: str, kind: str) -> float:
        if day := visitors.day_visitors.get(segment):
            return day["persons"]
        return visitors.nights[segment] * (per_night if kind == "persons" else 1.0)

    wanted_totals = []  # (segment, persons or person_nights, target, initial)
    for segment, value in totals.items():
        at = f"{where}.{segment}"
        day = visitors.day_visitors.get(segment)
        kinds = ("persons",) if day else ("persons", "person_nights")
        value = check_mapping(value if isinstance(value, dict) else {"persons": value}, at, kinds)
        if len(value) != 1:
            raise ValueError(f"{at}: give persons or person_nights")
        ((kind, target),) = value.items()
        wanted_totals.append((segment, kind, _positive(target, f"{at}.{kind}"), total_of(segment, kind)))

    def set_totals() -> None:
        for segment, kind, target, _ in wanted_totals:
            if day := visitors.day_visitors.get(segment):
                day["persons"] = target
            else:
                visitors.nights[segment] = target / (per_night if kind == "persons" else 1.0)

    def total_rows() -> list[tuple]:
        return [("visitor_totals", s, k, t, before, total_of(s, k)) for s, k, t, before in wanted_totals]

    if "visitor_counts" not in raw:
        set_totals()
        return total_rows()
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

    initial = found()  # before the totals move the nights
    set_totals()
    if (empty := found() <= 0).any():
        raise ValueError(f"{where}.persons.{list(given)[int(np.argmax(empty))]}: no zone there with lodging")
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
    else:
        error = np.abs(wanted / found() - 1).max()
        logger.warning("%s: not met after 200 passes, largest relative error %.2g", where, error)
    report = zip(given, goal.tolist(), initial.tolist(), found().tolist(), strict=True)
    return total_rows() + [
        ("visitor_counts", "all", key, target, before, after) for key, target, before, after in report
    ]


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


def _check_car_targets(model: VisitorModel, raw: dict, file: str) -> None:
    """Refuse a car_ownership target by a column whose term has another form, and, beside car_driver targets of
    gateways, one of parties that hire their car at a gateway, as both move their choice"""
    if not (section := raw.get("car_ownership")):
        return
    ctx = model._context
    found = _calibration._purpose_targets(ctx, "car_ownership", "all", section, f"{file}: car_ownership")
    for group, _, at in found:
        if group:
            _calibration._check_group(ctx, "car_ownership", group, None, at)
    if "gateway_trips" not in raw:
        return
    table = ctx.settings._mode_table
    drivers = [name for name, k in zip(table.names, table.kind, strict=True) if k == _terms.KINDS.index("car_driver")]
    targets = _gateway_targets(model, raw["gateway_trips"], file)
    if not (mode := next((mode for *_, mode, _ in targets if mode in drivers), None)):
        return
    hired = ctx.population.hh_columns["gateway_car"] != 0
    for group, _, at in found:
        if (hired & _calibration._members(ctx, group, households=True) if group else hired).any():
            where = f"{at} and gateway_trips to {mode}"
            raise ValueError(f"{where}: would fight each other; give car_ownership by gateway_car, values of 0 alone")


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
    vehicles = visitors.vehicles(mode, size, trips.assignment_class[at])
    n = len(ctx.settings._mode_table.names)
    return {"persons": np.bincount(mode, size, n), "vehicles": np.bincount(mode, vehicles, n)}


def _car_shares(model: VisitorModel) -> pd.Series:
    """The share of the parties of each segment and entry of day visitors that have a car"""
    return pd.Series(model._context.cars > 0).groupby(model._table.segment.to_numpy(), sort=False).mean()


def _gateway_trips(
    model: VisitorModel, section: object, file: str, max_iterations: int, tolerance: float
) -> tuple[list[tuple], bool]:
    """Move the shares of parties of each gateway and direction to its totals, the constants of its modes to its targets
    by mode and, to its car_driver targets, the car choice of the gateway_car segments, whose several car_driver modes
    split them by their constants; the trips of day visitors count and stay as they are

    Returns the rows of the report, with the share of parties with a car by segment, and whether anything moved.
    """
    model.run()  # the mode choice follows who has a car, and the trips of day visitors are those of their tours
    ctx, visitors = model._context, model._visitors
    targets = _gateway_targets(model, section, file)
    settings, population = ctx.settings, ctx.population
    modes, table = settings._mode_table.names, settings._mode_table
    r = settings.purposes.index(visitors.gateway_purpose)
    drivers = table.kind == _terms.KINDS.index("car_driver")
    hired = population.hh_columns["gateway_car"] != 0
    shares = _car_shares(model)

    # The parties whose members arrive alike: of one segment and size
    land = population.hh_columns["day_visitor"] == 0
    kind = population.person_type.astype(np.int64) * 100_000 + population.hh_size
    groups = [land & (kind == k) for k in np.unique(kind[land])]
    first = [int(np.argmax(group)) for group in groups]
    size = population.hh_size[first]
    segments = list(visitors.segments.values())
    stay = np.array([segments[s]["stay_nights"] for s in population.person_type[first]])
    classes = _trips._mode_classes(table)[:, 1]  # of a trip of each mode
    vehicles = visitors.vehicles(np.arange(len(modes)), size[:, None], classes)  # (groups, modes)
    weights = {"persons": np.broadcast_to(size[:, None], vehicles.shape), "vehicles": vehicles}
    legs = sorted({(name, leg) for name, leg, *_ in targets})
    shortest = min(entry["stay_nights"] for entry in segments)

    # The expected trips by mode of each gateway and direction, and by leg the parties as those who travel
    def trips() -> tuple[dict[tuple, dict[str, np.ndarray]], dict]:
        out, travellers = {}, {leg: _gateways.travelling(ctx, leg) for _, leg in legs}
        for name, leg in legs:
            g = list(visitors.gateways).index(name)
            share = [gateway[f"{LEGS[leg]}s"] for gateway in visitors.gateways.values()]
            upto = np.minimum(np.cumsum(share) / stay[:, None], 1)  # as synthesis draws the gateway
            parties = _gateways.expected(travellers[leg], visitors, g, leg, groups)
            parties = parties * np.diff(upto, axis=1, prepend=0)[:, g, None]
            out[name, leg] = {what: (parties * weight).sum(axis=0) for what, weight in weights.items()}
        return out, travellers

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
        found, travellers = trips()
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
        car_steps: list[float] = []  # of the gateway_car segments
        for name, leg in legs:
            gateway, share, ratios = visitors.gateways[name], f"{LEGS[leg]}s", []
            for what in weights:
                own = [(mode, target) for n, d, w, mode, target in staying if (n, d, w) == (name, leg, what)]
                if not own:
                    continue
                by_mode = found[name, leg][what]
                if own[0][0] is None:  # a total
                    ratios.append(own[0][1] / by_mode.sum())
                    continue
                m = [modes.index(mode) for mode, _ in own]
                wanted = np.array([target for _, target in own])
                every = {modes.index(mode) for mode in gateway["modes"] if by_mode[modes.index(mode)] > 0} <= set(m)
                drive = drivers[m]  # whose trips follow who has a car, and their constants only split them
                chosen = np.array(m)[~drive]
                ratio = wanted / by_mode[m]
                to_share = 1.0  # of a ratio of trips
                if every:  # the targets set the total and the split
                    ratios.append(wanted.sum() / by_mode.sum())
                    to_share = by_mode[m].sum() / wanted.sum()
                    ratio *= to_share
                    others = wanted[~drive] / wanted[~drive].sum()
                    shift = np.log(others) - np.log(by_mode[chosen] / by_mode[chosen].sum())
                else:  # a logit step of each against the others
                    persons = found[name, leg]["persons"]
                    share_of = persons[chosen] / persons[~drivers].sum()
                    shift = np.log(ratio[~drive]) / np.maximum(1 - share_of, 0.05)
                if drive.any():
                    goals, made = wanted[drive], by_mode[m][drive]
                    having = population.hh_size[hired & (travellers[leg].segment > 0)].sum()
                    has_car = having / max(population.hh_size[hired].sum(), 1)
                    car_steps.append(np.log(goals.sum() / made.sum() * to_share) / max(1 - has_car, 0.05))
                    split = np.log(goals / goals.sum()) - np.log(made / made.sum())  # 0 for one mode
                    chosen, shift = np.append(chosen, np.array(m)[drive]), np.append(shift, split)
                for i, step in zip(chosen.tolist(), shift.tolist(), strict=True):
                    shifts.setdefault((name, modes[i]), []).append(step)
            if ratios:  # one step of the share for persons and vehicles
                others = sum(entry[share] for entry in visitors.gateways.values()) - gateway[share]
                room = max(shortest - others, gateway[share])
                gateway[share] = min(gateway[share] * statistics.geometric_mean(ratios), room)
        for (name, mode), steps in shifts.items():  # the mean of the directions, which share the constants
            nest = table.nest[modes.index(mode)]
            scale = ctx.coefficients.departure_mode.nest_scale[r, nest] if nest >= 0 else 1.0
            step = float(np.clip(np.mean(steps), -_calibration.MAX_STEP, _calibration.MAX_STEP))
            visitors.gateways[name]["modes"][mode] += step * float(scale)
        if car_steps:
            step = float(np.clip(np.mean(car_steps), -_calibration.MAX_STEP, _calibration.MAX_STEP))
            columns = ctx.coefficients.car_ownership["household_columns"]
            if (term := columns.get("gateway_car")) and term["form"] == "linear":
                term["value"][1] += step
            else:  # by code, so that car_ownership targets by gateway_car move the other parties alone
                change = [0.0, step, 0.0, 0.0]
                _calibration._add_code(settings, columns, "gateway_car", 1, change, [0.0] * N_CARS)
            long_term.run(ctx)

    report = []
    for (name, leg, what, mode, target), before, after in zip(targets, initial, values, strict=True):
        category = f"{LEGS[leg]}.{what}" + (f".{mode}" if mode else "")
        report.append(("gateway_trips", name, category, target, float(before), float(after)))
    after = _car_shares(model)
    report += [
        ("car_share", name, "parties", np.nan, float(share), float(after[name])) for name, share in shares.items()
    ]
    return report, iteration > 0
