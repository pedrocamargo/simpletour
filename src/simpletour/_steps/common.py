"""Helpers shared by the location and destination steps."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from simpletour._terms import ROAD_FIELDS

if TYPE_CHECKING:
    from simpletour._context import ModelContext
    from simpletour._data.landuse import LandUse

# Distance given to zone pairs without a road path, km
UNREACHABLE_KM = 10_000.0
UNREACHABLE = {"distance": UNREACHABLE_KM, "time": 10_000.0}  # of the road skims that the location choices read
# Earlier shadow price updates that the next one extrapolates from
ACCELERATION_DEPTH = 3


def road_matrix(ctx: ModelContext, field: str) -> np.ndarray:
    """A road skim of the reference period, float32 [Z, Z]: `distance` in km or `time` in minutes; pairs without a road
    path are 10,000 apart"""
    road = ctx.skims._road[ctx.settings._reference_index, ROAD_FIELDS.index(field)].astype(np.float32)
    road[~np.isfinite(road)] = UNREACHABLE[field]
    return road


def by_codes(
    ctx: ModelContext,
    by: str,
    persons: np.ndarray | None = None,
    households: np.ndarray | None = None,
    cars: np.ndarray | None = None,
) -> np.ndarray | None:
    """Of each chooser, the data code that a `by` tells apart: the income band from 0, the position of the person type,
    the car sufficiency `cars`, or a column of the persons or else of the households; None where that isn't given"""
    population = ctx.population
    if households is None and persons is not None:
        households = population.household_index[persons]
    if by == "car_sufficiency":
        return cars
    if by == "person_type":
        return None if persons is None else population.person_type[persons]
    if by == "income_band":
        return None if households is None else population.income_band[households]
    if persons is not None and by in population.person_columns:
        return population.person_columns[by][persons]
    if households is not None and by in population.hh_columns:
        return population.hh_columns[by][households]
    return None


def term_codes(
    ctx: ModelContext, term: dict, persons: np.ndarray | None = None, households: np.ndarray | None = None
) -> np.ndarray | None:
    """The `codes` of a term (`_forms.basis`) for the choosers `persons` or `households`, whose cars are chosen; None
    for a term without `by`"""
    if term["form"] != "by":
        return None
    if households is None:
        households = ctx.population.household_index[persons]
    cars = ctx.segment[households] if term["by"] == "car_sufficiency" else None
    return by_codes(ctx, term["by"], persons, households, cars)


def size_utility(landuse: LandUse, entry: dict, weights: dict[str, float]) -> np.ndarray:
    """The size term of each zone for the columns of `weights`, by the `size_form` of a location entry, float64:
    `size_scale` * ln of their weighted sum, -inf where that is 0; or, `separate`, the sum of coefficient *
    ln(1 + column), -inf where every column is 0
    """
    if entry["size_form"] == "separate":
        total = np.zeros(len(landuse.zone_ids))
        for column, coefficient in weights.items():
            total += coefficient * np.log1p(landuse.column(column))
        return np.where(np.any([landuse.column(column) > 0 for column in weights], axis=0), total, -np.inf)
    size = landuse.size(weights)
    return entry["size_scale"] * np.log(size, out=np.full(size.shape, -np.inf), where=size > 0)


def zone_constants(landuse: LandUse, section: dict | None) -> np.ndarray:
    """The `zone_constants` of a tour destination section by zone, float64; 0 for the zones without one."""
    constants = section["zone_constants"] if section else {}
    out = np.zeros(len(landuse.zone_ids))
    out[landuse.index(np.array(list(constants), np.int64))] = list(constants.values())
    return out


def update_shadow_prices(
    shadow: np.ndarray, target: np.ndarray, expected: np.ndarray, damping: float, history: list | None = None
) -> float:
    """Move shadow prices towards the targets, in place.

    Each zone's step is damping * ln(target / expected) where both are positive. Zones that compete for the same
    choosers converge slowly on those steps alone, so each row is extrapolated from its last updates.

    Parameters
    ----------
    shadow, target, expected : float64 [K, Z]
        Utility added to each zone's size term, the choosers it should attract and those it is expected to attract.
    damping : float
    history : list, optional
        Prices and steps of the earlier updates of the same prices: empty before the first one, and kept by this
        function. None takes the plain step.

    Returns
    -------
    float
        Largest |expected - target| / target over the zones with a positive target, before the update.
    """
    wanted = target > 0
    both = wanted & (expected > 0)
    step = np.zeros(shadow.shape)
    step[both] = damping * np.log(target[both] / expected[both])
    accelerate(shadow, step, [] if history is None else history)
    return float(np.max(np.abs(expected[wanted] - target[wanted]) / target[wanted], initial=0.0))


def accelerate(values: np.ndarray, step: np.ndarray, history: list) -> None:
    """Move each row of `values` towards a fixed point, in place: by its `step`, extrapolated from the values and steps
    of its last updates in `history` (Anderson acceleration), which is empty before the first one and kept here"""
    history.append((values.copy(), step))
    del history[: -ACCELERATION_DEPTH - 1]
    values += step
    if len(history) > 1:
        value_changes, step_changes = (np.diff(of_all, axis=0) for of_all in zip(*history, strict=True))
        for k in range(len(values)):
            weights = np.linalg.lstsq(step_changes[:, k].T, step[k], rcond=None)[0]
            values[k] -= weights @ (value_changes[:, k] + step_changes[:, k])
