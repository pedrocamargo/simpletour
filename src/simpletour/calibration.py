"""Calibration of a base year on fixed skims: tour rates, mode shares, tour distances, departure and return hours,
stop rates, car ownership and the trips arriving at chosen zones (special generators).

The model chain runs without assignment, on the skims that a converged run saved or on the free-flow road skims of an
AequilibraE project. Mode and departure and return hour shares are expected values, from the tours' probabilities. The
other measures are simulated; the keyed errors make them deterministic, so they serve as their own expectations.

    python -m simpletour.calibration SETTINGS TARGETS OUTPUT_FOLDER (--skims RUN_OUTPUT | --project PROJECT)
"""

from __future__ import annotations

import argparse
import logging
import math
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from aequilibrae.project.project import Project

from simpletour import terms
from simpletour._engine import _rng
from simpletour.context import ModelContext
from simpletour.data.aequilibrae_io import AequilibraeSupply
from simpletour.data.settings import (
    USUAL_LOCATION,
    Coefficients,
    check_mapping,
    check_number,
    load_coefficients,
)
from simpletour.model import entry, trips
from simpletour.model.feedback import STEPS, initial_skims, load_state
from simpletour.steps import departure_mode
from simpletour.steps.cars import N_CARS

MEASURES = (
    "tour_rates",
    "mode_shares",
    "tour_distances",
    "departure_hours",
    "return_hours",
    "stop_rates",
    "car_ownership",
    "zone_arrivals",
)
SHARES = ("mode_shares", "departure_hours", "return_hours", "car_ownership")  # of alternatives excluding each other
# The measures from expected values, and their tables in ModelContext.expected_departure
EXPECTED = {"mode_shares": "mode", "departure_hours": "out_hour", "return_hours": "ret_hour"}
# The stop frequency alternatives [none, outbound, return, both] with a stop on each leg
STOP_ALTERNATIVES = {"outbound": (1, 3), "return": (2, 3)}
MIN_REST = 0.005  # smallest share taken for the alternatives without a target
MIN_SENSITIVITY = 0.05  # of a tour rate to its constants
MAX_STEP = 2.0  # largest step of one adjustment, in logs of the share, rate or odds
MIN_VALUE = 1e-6  # taken for a model value of zero, so that it can recover

logger = logging.getLogger(__name__)


def calibrate(
    ctx: ModelContext,
    targets_path: str | Path,
    max_iterations: int = 10,
    tolerance: float = 0.01,
    skims: str | Path | None = None,
) -> pd.DataFrame:
    """Adjust the context's coefficients until the model reproduces the targets on fixed skims

    Each iteration runs the model chain, then adjusts the coefficients of every target:

    - tour frequency constants (or person-type terms) by ln(target / model) over the rate's sensitivity to them;
    - mode constants by the nest scale times ln(target / model), less the same for the modes without a target;
    - outbound and return hour terms likewise, with the time scale in place of the nest scale;
    - car ownership constants by the same logit update, relative to no car, whose constant stays;
    - stop frequency constants of a leg by the change of the log-odds of a stop on it;
    - the zone constants of a zone target's purposes, in the tour destination and stop location choices, by
      ln(target / model);
    - destination distance terms (for work and education: those of the usual location) are multiplied by
      (model / target) squared, because the mean distance responds weakly to them: the mode logsum also deters
      distance. In large regions it responds more strongly and the square overshoots, so a purpose's exponent is
      halved when its mean distance crosses the target, and doubled back up to 2 while it stays on one side.

    No step is longer than MAX_STEP, as a rate near saturation or a value near zero would call for one that overshoots.
    A mode or hour share of exactly zero, which no tour can take, is left alone.

    The alternatives without a target take the share that the targets leave. Where they have none, as with modes that
    are not available, the targets of the others are rescaled to add up to 1.

    Parameters
    ----------
    ctx : ModelContext
        Loaded inputs; its coefficients are changed in place.
    targets_path : str or Path
        YAML file of targets, as in the Model files section of the documentation
        (https://pedrocamargo.github.io/simpletour/).
    max_iterations : int
        Largest number of adjustments of the coefficients.
    tolerance : float
        Stop once every model value is within this share of its target.
    skims : str or Path, optional
        Output folder of a run, whose skims, shadow prices and station candidates the context takes. Without it, the
        context must hold skims already.

    Returns
    -------
    pd.DataFrame
        One row per target: measure, purpose ("all" for car ownership, and for a zone target that names none),
        category (person type or "all", mode, clock hour, leg, number of cars or zone id), target, and the initial
        and final model values.
    """
    if skims is not None:
        load_state(ctx, skims)
    elif not np.isfinite(ctx.skims.road[0]).any():
        raise ValueError("calibration needs skims: give the output folder of a run, or fill them from a project")
    ctx.od_terms = None  # of earlier skims
    targets, zones = _read_targets(Path(targets_path), ctx)
    _rng.set_num_threads(ctx.settings.threads)
    history = []  # model values with the coefficients of each iteration
    exponent, side = np.full(len(targets), 2.0), np.zeros(len(targets))  # of distance steps; side of each target
    while True:
        for step in STEPS:
            if step is departure_mode:
                departure_mode.run(ctx, expected=True)
            else:
                step.run(ctx)
        history.append(_measure(ctx, targets, zones))
        goal = _goals(targets, history[-1])
        errors = np.abs(history[-1] / goal - 1)
        error, median = errors.max(), np.median(errors)
        logger.info(
            "calibration iteration %d: largest relative error %.4f, median %.4f", len(history) - 1, error, median
        )
        if error <= tolerance or len(history) > max_iterations:
            return targets.assign(initial=history[0], final=history[-1])
        before, side = side, np.sign(history[-1] - goal)
        exponent = np.where(side * before < 0, exponent / 2, np.minimum(2 * exponent, 2.0))
        _adjust(ctx, targets, zones, goal, history[-1], exponent)


def write_coefficients(ctx: ModelContext, folder: str | Path) -> None:
    """Write a copy of the coefficient files that holds the context's calibrated values

    Values that differ from the context's own files become entries of their purpose; files with such values lose
    their comments.

    Parameters
    ----------
    ctx : ModelContext
    folder : str or Path
        Output folder, created if missing; not the context's coefficients folder.
    """
    settings, new = ctx.settings, ctx.coefficients
    old = load_coefficients(settings, ctx.landuse)
    changes = []  # (file, keys down to the value, value)

    def compare(file: str, keys: tuple, value: object, before: object) -> None:
        if value != before:
            changes.append((file, keys, value))

    for r, purpose in enumerate(settings.purposes):
        section, before = new.tour_frequency[purpose], old.tour_frequency[purpose]
        compare("tour_frequency.yml", (purpose, "constant"), section["constant"], before["constant"])
        for name, value in section["person_type"].items():
            compare("tour_frequency.yml", (purpose, "person_type", name), value, before["person_type"][name])
        if purpose in new.tour_destination:
            for key in ("distance", "zone_constants"):
                values, before = new.tour_destination[purpose][key], old.tour_destination[purpose][key]
                compare("tour_destination.yml", (purpose, key), values, before)
        stops, before = new.detours["frequency"][purpose], old.detours["frequency"][purpose]
        compare("detours.yml", ("frequency", purpose, "constant"), stops["constant"], before["constant"])
        for m, mode in enumerate(terms.MODES):
            asc, before = new.departure_mode.asc[r, :, m], old.departure_mode.asc[r, :, m]
            compare("departure_mode.yml", ("constants", purpose, mode), asc.tolist(), before.tolist())
        for term in ("out_hour", "ret_hour"):
            hours, before = getattr(new.departure_mode, term)[r], getattr(old.departure_mode, term)[r]
            compare("departure_mode.yml", ("departure", purpose, term), hours.tolist(), before.tolist())
    distance, before = new.work_location["commute"]["distance"], old.work_location["commute"]["distance"]
    compare("work_location.yml", ("commute", "distance"), distance, before)
    for level, values in new.school_location["levels"].items():
        before = old.school_location["levels"][level]["distance"]
        compare("school_location.yml", ("levels", level, "distance"), values["distance"], before)
    constant, before = new.car_ownership["terms"]["constant"], old.car_ownership["terms"]["constant"]
    compare("car_ownership.yml", ("terms", "constant"), constant, before)

    folder = Path(folder)
    shutil.copytree(settings.coefficients_folder, folder, dirs_exist_ok=True)
    for file in {file for file, _, _ in changes}:
        data = yaml.safe_load((folder / file).read_text(encoding="utf-8")) or {}
        for _, path, value in (change for change in changes if change[0] == file):
            node = data
            for key in path[:-1]:
                node[key] = node = dict(node.get(key) or {})
            node[path[-1]] = value
        text = yaml.safe_dump(data, sort_keys=False, default_flow_style=None, width=120)
        (folder / file).write_text(text, encoding="utf-8")


# The targets, and by zone id the purposes, mode index and period index (None: any) that each zone target counts
def _read_targets(path: Path, ctx: ModelContext) -> tuple[pd.DataFrame, dict[int, tuple]]:
    settings, file = ctx.settings, path.name
    raw = check_mapping(yaml.safe_load(path.read_text(encoding="utf-8")), file, MEASURES, what="section")
    modes = [mode for mode, enabled in zip(terms.MODES, settings.modes_enabled, strict=True) if enabled]
    rows, zones = [], {}
    for measure, section in raw.items():
        if measure == "zone_arrivals":
            where = f"{file}: {measure}"
            for zone, value in check_mapping(section, where).items():
                label, trips_wanted, zones[zone] = _read_zone(zone, value, f"{where}.{zone}", ctx, modes)
                rows.append((measure, label, zone, trips_wanted))
            continue
        if measure == "car_ownership":  # of households, not by purpose
            section = {"all": section}
        else:
            section = check_mapping(section, f"{file}: {measure}", settings.purposes, what="purpose")
        for purpose, value in section.items():
            where = f"{file}: {measure}.{purpose}"
            if measure == "tour_rates":
                value = value if isinstance(value, dict) else {"all": value}
                entries = check_mapping(value, where, ("all", *terms.PERSON_TYPES), what="person type")
                entries = dict(sorted(entries.items(), key=lambda entry: entry[0] != "all"))  # as _adjust reads them
            elif measure == "mode_shares":
                entries = check_mapping(value, where, modes, what="mode")
            elif measure == "tour_distances":
                entries = {"all": value}
            elif measure == "stop_rates":
                entries = check_mapping(value, where, tuple(STOP_ALTERNATIVES), what="leg")
            else:  # by clock hour or number of cars
                cars = measure == "car_ownership"
                allowed, what = (range(N_CARS), "number of cars") if cars else (range(terms.HOURS), "clock hour")
                entries = check_mapping(value, where)
                for key in entries:
                    if key not in allowed:
                        raise ValueError(f"{where}: unknown {what} {key!r}; expected 0..{allowed[-1]}")
            entries = {category: check_number(entry, f"{where}.{category}") for category, entry in entries.items()}
            if not all(target > 0 for target in entries.values()):
                raise ValueError(f"{where}: targets must be positive")
            if measure in SHARES and sum(entries.values()) > 1.001:
                raise ValueError(f"{where}: the shares add up to more than 1")
            if measure == "stop_rates" and any(target >= 1 for target in entries.values()):
                raise ValueError(f"{where}: a leg has at most one stop, so its rate is below 1")
            rows += [(measure, purpose, category, target) for category, target in entries.items()]
    if not rows:
        raise ValueError(f"{file}: no targets")
    return pd.DataFrame(rows, columns=["measure", "purpose", "category", "target"]), zones


# A zone target: the report's purpose, the trips per day, and the (purposes, mode, period) of the trips counted
def _read_zone(zone: object, value: object, where: str, ctx: ModelContext, modes: list) -> tuple[str, float, tuple]:
    settings, landuse = ctx.settings, ctx.landuse
    if zone not in landuse.zone_ids.tolist():
        raise ValueError(f"{where}: unknown zone id {zone!r}")
    value = value if isinstance(value, dict) else {"trips": value}
    value = check_mapping(value, where, ("trips", "purposes", "mode", "period"), ("trips",))
    target = check_number(value["trips"], f"{where}.trips")
    if target <= 0:
        raise ValueError(f"{where}: targets must be positive")
    others = [name for name in settings.purposes if name not in USUAL_LOCATION]
    purposes = value.get("purposes", others)
    if not isinstance(purposes, list) or not purposes or any(name not in others for name in purposes):
        raise ValueError(f"{where}.purposes: expected a list of purposes among {', '.join(others)}")
    mode, period = value.get("mode"), value.get("period")
    if mode is not None and mode not in modes:
        raise ValueError(f"{where}.mode: expected one of {', '.join(modes)}")
    periods = [p.name for p in settings.periods]
    if period is not None and period not in periods:
        raise ValueError(f"{where}.period: expected one of {', '.join(periods)}")
    index = landuse.index(np.array([zone]))[0]
    if not any(landuse.size(ctx.coefficients.tour_destination[name]["size"])[index] for name in purposes):
        raise ValueError(f"{where}: the zone's size is 0 for {', '.join(purposes)}, so no constant brings tours there")
    counted = (
        purposes,
        None if mode is None else terms.MODES.index(mode),
        None if period is None else periods.index(period),
    )
    return "+".join(purposes) if "purposes" in value else "all", target, counted


# Trips arriving at a zone for one of the purposes: at the primary destination of a tour or at a stop
def _arrivals(ctx: ModelContext, zone: int, purposes: list[str], mode: int | None, period: int | None) -> int:
    found = ctx.trips.destination == ctx.landuse.index(np.array([zone]))[0]
    found &= np.isin(ctx.trips.dest_purpose, [ctx.settings.purposes.index(name) for name in purposes])
    if mode is not None:
        found &= ctx.trips.mode == mode
    if period is not None:
        found &= ctx.trips.period == period
    return int(np.count_nonzero(found))


def _measure(ctx: ModelContext, targets: pd.DataFrame, zones: dict[int, tuple]) -> np.ndarray:
    if zones:
        trips.build(ctx)
    settings, population, tours, cars = ctx.settings, ctx.population, ctx.tours, ctx.cars
    person_type = population.person_type[tours.person_index]
    road_km = ctx.skims.road[settings.reference_period, terms.ROAD_FIELDS.index("distance")]
    distance = road_km[tours.origin, tours.destination]
    values = []
    for measure, purpose, category, _ in targets.itertuples(index=False):
        if measure == "zone_arrivals":
            values.append(_arrivals(ctx, category, *zones[category]))
            continue
        if measure == "car_ownership":
            values.append(np.count_nonzero(cars == category) / len(cars))
            continue
        r = settings.purposes.index(purpose)
        if measure in EXPECTED:
            sums = ctx.expected_departure[EXPECTED[measure]][r]
            hour = measure != "mode_shares"  # a clock hour, counted from day_start in the table
            column = (category - settings.day_start) % terms.HOURS if hour else terms.MODES.index(category)
            values.append(sums[column] / sums.sum() if sums.any() else 0.0)
            continue
        of_purpose = tours.purpose == r
        if measure == "tour_rates":
            persons = len(population.person_id)
            if category != "all":
                kind = terms.PERSON_TYPES.index(category)
                of_purpose &= person_type == kind
                persons = int(np.count_nonzero(population.person_type == kind))
            values.append(np.count_nonzero(of_purpose) / max(persons, 1))
            continue
        if measure == "tour_distances":
            found = distance[of_purpose]
        else:
            stop = tours.stop_out_zone if category == "outbound" else tours.stop_ret_zone
            found = stop[of_purpose] >= 0
        values.append(found.mean() if found.size else 0.0)
    return np.array(values, np.float64)


# The targets, except where the alternatives without one have no share (none is available): the shares of the others
# can't then add up to less than 1, so their targets are rescaled to do so
def _goals(targets: pd.DataFrame, model: np.ndarray) -> np.ndarray:
    groups = [targets["measure"], targets["purpose"]]
    used = model > 0
    modelled = pd.Series(model).groupby(groups).transform("sum")
    wanted = targets["target"].where(used, 0.0).groupby(groups).transform("sum")
    full = used & targets["measure"].isin(SHARES) & (modelled > 1 - 1e-9)
    return np.where(full, targets["target"] / wanted, targets["target"])


def _adjust(
    ctx: ModelContext,
    targets: pd.DataFrame,
    zones: dict[int, tuple],
    goal: np.ndarray,
    model: np.ndarray,
    exponent: np.ndarray,
) -> None:
    settings, coefficients = ctx.settings, ctx.coefficients
    departure = coefficients.departure_mode
    # Share of each group's tours or households in the alternatives without a target
    groups = [targets["measure"], targets["purpose"]]
    rest_goal = 1 - pd.Series(goal).groupby(groups).transform("sum").to_numpy()
    rest_model = 1 - pd.Series(model).groupby(groups).transform("sum").to_numpy()
    everyone = {}  # shift of each purpose's frequency constants, which its person types get too
    car_shift = np.zeros(N_CARS)
    for i, (measure, purpose, category, _) in enumerate(targets.itertuples(index=False)):
        value, target = float(model[i]), float(goal[i])
        # An expected share of zero: no tour can take the alternative. A distance of zero: no tours
        if value <= 0 and (measure in EXPECTED or measure == "tour_distances"):
            continue
        value = max(value, MIN_VALUE)
        shift = math.log(target / value)
        if measure in SHARES:
            # The logit update relative to the alternatives without a target, which don't move
            shift -= math.log(max(rest_goal[i], MIN_REST) / max(rest_model[i], MIN_REST))
        elif measure == "tour_rates":
            # A Newton step: near saturation the rate barely responds to ln(target / model)
            shift /= max(_sensitivity(ctx, purpose, category), MIN_SENSITIVITY)
        elif measure == "stop_rates":
            shift -= math.log((1 - target) / max(1 - value, MIN_REST))  # the change of the log-odds
        shift = min(max(shift, -MAX_STEP), MAX_STEP)
        if measure == "car_ownership":
            car_shift[category] = shift
            continue
        if measure == "zone_arrivals":
            for name in zones[category][0]:
                constants = coefficients.tour_destination[name]["zone_constants"]
                constants[category] = constants.get(category, 0.0) + shift
            continue
        r = settings.purposes.index(purpose)
        if measure == "tour_distances":
            for distance in _distance_terms(coefficients, purpose):
                for term in distance:
                    distance[term] *= math.exp(-exponent[i] * shift)  # (model / target) ** exponent
        elif measure == "tour_rates":
            section = coefficients.tour_frequency[purpose]
            if category == "all":
                everyone[purpose] = shift
                section["constant"] = [constant + shift for constant in section["constant"]]
            else:
                section["person_type"][category] += shift - everyone.get(purpose, 0.0)
        elif measure == "stop_rates":
            constant = coefficients.detours["frequency"][purpose]["constant"]
            for alternative in STOP_ALTERNATIVES[category]:
                constant[alternative] += shift
        elif measure == "mode_shares":
            # A mode constant enters the choice as asc / nest scale
            m = terms.MODES.index(category)
            departure.asc[r, :, m] += shift * departure.nest_scale[r, terms.MODE_NEST[m]]
        else:
            # Hour terms enter as term / time_scale, so time_scale * ln(target / model) is the Newton step
            shift *= departure.time_scale[r]
            h = (category - settings.day_start) % terms.HOURS
            of_purpose, of_type = departure.out_hour, departure.out_hour_pt
            if measure == "return_hours":
                of_purpose, of_type = departure.ret_hour, departure.ret_hour_pt
            of_purpose[r, h] += shift
            of_type[r, :, h] += shift
    # Relative to the base alternative, no car
    constant = coefficients.car_ownership["terms"]["constant"]
    constant[:] = (np.array(constant) + car_shift - car_shift[0]).tolist()


# The distance coefficients that move a purpose's mean tour distance
def _distance_terms(coefficients: Coefficients, purpose: str) -> list[dict]:
    if purpose == "work":
        return [coefficients.work_location["commute"]["distance"]]
    if purpose == "education":
        return [level["distance"] for level in coefficients.school_location["levels"].values()]
    return [coefficients.tour_destination[purpose]["distance"]]


# d ln(tour rate) / d constant of a purpose's chain of binary logits (of one person type, unless "all"), from the
# share q of persons taking each link: the mean over the tours of the sum of 1 - q up to the tour's instance
def _sensitivity(ctx: ModelContext, purpose: str, category: str) -> float:
    population, tours = ctx.population, ctx.tours
    zone = {"work": ctx.work_zone, "education": ctx.school_zone}.get(purpose)
    eligible = np.ones(len(population.person_id), bool) if zone is None else zone >= 0
    if category != "all":
        eligible &= population.person_type == terms.PERSON_TYPES.index(category)
    of_purpose = (tours.purpose == ctx.settings.purposes.index(purpose)) & eligible[tours.person_index]
    counts = np.bincount(tours.instance[of_purpose])[1:]  # tours of each instance
    taking = counts / np.maximum(np.concatenate([[np.count_nonzero(eligible)], counts[:-1]]), 1)
    return float(np.sum(counts * np.cumsum(1 - taking)) / max(counts.sum(), 1))


def _calibrate_and_write(ctx: ModelContext, targets_path: Path, output: Path, **options) -> pd.DataFrame:
    # What the command line and entry.calibrate do with a loaded context; the options are those of calibrate
    report = calibrate(ctx, targets_path, **options)
    write_coefficients(ctx, output)
    report.to_csv(output / "calibration_report.csv", index=False)
    return report


def main(argv: list[str] | None = None) -> None:
    """Calibrate the base year of a settings file and write the coefficient files and calibration_report.csv"""
    parser = argparse.ArgumentParser(prog="python -m simpletour.calibration", description=main.__doc__)
    parser.add_argument("settings", type=Path, help="settings file of the base year")
    parser.add_argument("targets", type=Path, help="YAML file of calibration targets")
    parser.add_argument("output", type=Path, help="folder for the calibrated coefficient files and the report")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--skims", type=Path, help="output folder of a run, to calibrate on its skims")
    source.add_argument("--project", type=Path, help="AequilibraE project, to calibrate on its free-flow road skims")
    parser.add_argument("--max-iterations", type=int, default=10, help="default: %(default)s")
    parser.add_argument("--tolerance", type=float, default=0.01, help="relative to each target; default: %(default)s")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    ctx = entry.load(args.settings)
    if args.project is not None:
        with Project.open(args.project) as project:
            initial_skims(ctx, AequilibraeSupply(project, ctx.settings, ctx.landuse.zone_ids, ctx.stations))
    options = {"max_iterations": args.max_iterations, "tolerance": args.tolerance, "skims": args.skims}
    _calibrate_and_write(ctx, args.targets, args.output, **options)


if __name__ == "__main__":
    main()
