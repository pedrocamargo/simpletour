"""Destination logsums of the departure-time and mode choice, for every origin, purpose and logsum segment."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from simpletour import _terms as terms
from simpletour._engine import _departure_mode

if TYPE_CHECKING:
    from simpletour._context import ModelContext


def run(ctx: ModelContext) -> None:
    """Fill `ctx.logsums`, float32 (zones, purposes, logsum segments, zones), keeping the array between iterations."""
    zones = len(ctx.landuse.zone_ids)
    shape = (zones, len(ctx.settings.purposes), terms.N_LOGSUM_SEGMENTS, zones)
    if ctx.logsums.shape != shape:
        ctx.logsums = np.empty(shape, np.float32)
    _departure_mode.destination_logsums(
        ctx.skims,
        ctx.coefficients.departure_mode,
        ctx.stations,
        ctx.settings,
        ctx.landuse.column(ctx.settings.parking_cost_column),
        ctx.logsums,
    )
