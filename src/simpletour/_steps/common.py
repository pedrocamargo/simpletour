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
# Earlier shadow price updates that the next one extrapolates from
ACCELERATION_DEPTH = 3


def od_terms(ctx: ModelContext) -> np.ndarray:
    """Distance terms of the location choices, from the road distance of the reference period.

    Returns
    -------
    float32 [2, Z, Z]
        Distance in km and ln(1 + distance); pairs without a road path are 10,000 km apart.
    """
    road = ctx.skims.road[ctx.settings.reference_period, ROAD_FIELDS.index("distance")]
    terms = np.empty((2, *road.shape), np.float32)
    terms[0] = road
    terms[0][~np.isfinite(road)] = UNREACHABLE_KM
    np.log1p(terms[0], out=terms[1])
    return terms


def ln_size(landuse: LandUse, weights: dict[str, float]) -> np.ndarray:
    """Log of the size term of each zone, float64; -inf where the size is 0."""
    size = landuse.size(weights)
    return np.log(size, out=np.full(size.shape, -np.inf), where=size > 0)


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
    choosers converge slowly on those steps alone, so each row is extrapolated from its last updates (Anderson
    acceleration).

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
    history = [] if history is None else history
    history.append((shadow.copy(), step))
    del history[: -ACCELERATION_DEPTH - 1]
    shadow += step
    if len(history) > 1:
        price_changes, step_changes = (np.diff(values, axis=0) for values in zip(*history, strict=True))
        for k in range(len(shadow)):
            weights = np.linalg.lstsq(step_changes[:, k].T, step[k], rcond=None)[0]
            shadow[k] -= weights @ (price_changes[:, k] + step_changes[:, k])
    return float(np.max(np.abs(expected[wanted] - target[wanted]) / target[wanted], initial=0.0))
