"""The accessibility measures of the settings, values per zone that the coefficient files read as zone columns."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from simpletour import _terms as terms

if TYPE_CHECKING:
    from simpletour._context import ModelContext
    from simpletour._data.settings import Measure

ROWS = 256  # origins at a time, so that no array of every zone pair is made


def zone_column(ctx: ModelContext, name: str) -> np.ndarray:
    """float64 [Z]: the `accessibility` measure of this name, computed once per demand iteration, or else the land-use
    column"""
    measure = ctx.settings.accessibility.get(name)
    if measure is None:
        return ctx.landuse.column(name)
    if name not in ctx.measures:
        ctx.measures[name] = _opportunities(ctx, measure) if measure.purpose is None else _logsum(ctx, measure)
    return ctx.measures[name]


def prepare(ctx: ModelContext, renew: bool) -> None:
    """Compute the measures of destination logsums, after dropping every measure if `renew`

    Their logsums may take the logsum buffer, so this goes before a step that reads it.
    """
    if renew:
        ctx.measures.clear()
    for name, measure in ctx.settings.accessibility.items():
        if measure.purpose is not None:
            zone_column(ctx, name)
    ctx.measures_current = True


def _logsum(ctx: ModelContext, measure: Measure) -> np.ndarray:
    from simpletour._steps import logsums  # it imports destination, which imports this module

    purpose = ctx.settings.purposes.index(measure.purpose)
    # the segment of car sufficiency of the first VoT band and fare class; 0 where no destination is within reach
    values = logsums.accessibility(ctx, purpose)[:, measure.car_sufficiency]
    return np.where(np.isfinite(values), values, 0.0)


def _opportunities(ctx: ModelContext, measure: Measure) -> np.ndarray:
    """The measure's land-use column summed over the zones within its minutes, by origin"""
    skims, mode = ctx.skims, measure.mode
    period = [p.name for p in ctx.settings.periods].index(measure.period)
    values = ctx.landuse.column(measure.column)
    out = np.empty(len(values))
    for start in range(0, len(values), ROWS):
        rows = slice(start, start + ROWS)
        if mode == "car":
            within = skims._road[period, terms.ROAD_FIELDS.index("time"), rows] <= measure.minutes
        elif mode == "transit":
            within = np.zeros((len(out[rows]), len(values)), bool)
            for group in range(len(skims.transit_groups)):
                at = group * len(skims.transit_periods) + skims._transit_period_of[period]
                ivt, wait, walk, boardings = skims._transit[at, :, rows]
                within |= (boardings > 0) & (ivt + wait + walk <= measure.minutes)
        else:
            speed = ctx.settings._los_params[terms.LOS_PARAMS.index(f"{mode}_speed_kmh")]
            distance = skims._active[terms.ACTIVE_FIELDS.index(f"{mode}_distance"), rows]
            within = distance <= measure.minutes * speed / 60
        out[rows] = within @ values
    return out
