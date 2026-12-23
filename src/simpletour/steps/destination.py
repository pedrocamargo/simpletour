"""Step 4, tour destinations, and the grouped destination choice it shares with step 1."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np

from simpletour import keys
from simpletour._engine import _destination, _rng
from simpletour.data.settings import USUAL_LOCATION
from simpletour.steps.common import ln_size, od_terms, zone_constants
from simpletour.terms import N_LOGSUM_SEGMENTS

if TYPE_CHECKING:
    from simpletour.context import ModelContext

logger = logging.getLogger(__name__)


class GroupedChoice:
    """Destination MNL over all zones of choosers grouped by origin, kind and logsum segment.

    A kind is what shares one set of coefficients: a sector, a school level or a tour purpose. The methods take
    `base`, float64 [K, Z]: the ln size and other zone terms of each kind, -inf where a zone is unavailable.

    Parameters
    ----------
    ctx : ModelContext
        With the destination logsums of the iteration; the zone ids of its land use key the errors.
    od : np.ndarray
        float32 [2, Z, Z]: the distance and log distance of every zone pair, from `common.od_terms`.
    origin : np.ndarray
        int [n]: home zone index of each chooser.
    kind : np.ndarray
        int [n]: kind of each chooser, 0..K-1.
    segment : np.ndarray
        int [n]: logsum segment of each chooser, 0..4 (`ModelContext.person_segment`).
    purpose_of_kind : array-like
        int [K]: purpose index whose destination logsums each kind uses.
    coefficients : list of dict
        Per kind, the `logsum`, `distance` (`linear`, `log`) and `intrazonal` coefficients.
    """

    def __init__(
        self,
        ctx: ModelContext,
        od: np.ndarray,
        origin: np.ndarray,
        kind: np.ndarray,
        segment: np.ndarray,
        purpose_of_kind: np.ndarray | list[int],
        coefficients: list[dict],
    ):
        kind = kind.astype(np.int64)  # industry codes are int8
        self.order, origin, types, self.offsets = _destination.group_choosers(
            origin, kind * N_LOGSUM_SEGMENTS + segment
        )
        self.group = np.empty(self.order.size, np.int32)
        self.group[self.order] = np.repeat(np.arange(types.size, dtype=np.int32), np.diff(self.offsets))
        purpose = np.asarray(purpose_of_kind)[types // N_LOGSUM_SEGMENTS]

        def per_type(values: list) -> np.ndarray:
            return np.repeat(np.array(values, np.float64), N_LOGSUM_SEGMENTS, axis=0)

        self.arguments = {
            "group_origin": origin,
            "group_type": types,
            "group_ls_row": (origin * len(ctx.settings.purposes) + purpose) * N_LOGSUM_SEGMENTS
            + types % N_LOGSUM_SEGMENTS,
            "logsums": ctx.logsums.reshape(-1, ctx.logsums.shape[-1]),
            "ls_coef": per_type([c["logsum"] for c in coefficients]),
            "od_terms": od,
            "od_coef": per_type([[c["distance"]["linear"], c["distance"]["log"]] for c in coefficients]),
            "intrazonal": per_type([c["intrazonal"] for c in coefficients]),
            "alt_keys": _rng.alt_keys(ctx.landuse.zone_ids),
        }

    def _kernel(self, base: np.ndarray, offsets: np.ndarray, chooser_keys: np.ndarray | None = None, **expected):
        return _destination.destination_choice(
            offsets=offsets,
            chooser_keys=chooser_keys,
            base=np.repeat(base, N_LOGSUM_SEGMENTS, axis=0),
            choose=chooser_keys is not None,
            **self.arguments,
            **expected,
        )

    def logsums(self, base: np.ndarray) -> np.ndarray:
        """Destination logsum of each chooser, float64 [n]."""
        return self._kernel(base, self.offsets)[1][self.group]

    def expected(self, base: np.ndarray, counted: np.ndarray) -> np.ndarray:
        """Expected choosers per (kind, zone), float64 [K, Z], over the choosers where `counted`."""
        counts = np.bincount(self.group[counted], minlength=self.offsets.size - 1)
        return self._kernel(
            base,
            np.concatenate([[0], counts.cumsum()]),
            expected_row_of_type=np.repeat(np.arange(len(base)), N_LOGSUM_SEGMENTS),
            n_expected_rows=len(base),
        )[2]

    def choose(self, base: np.ndarray, chooser_keys: np.ndarray) -> np.ndarray:
        """Zone index of each chooser with keyed errors, int32 [n]; -1 when no zone is available."""
        choices = self._kernel(base, self.offsets, chooser_keys[self.order])[0]
        out = np.empty_like(choices)
        out[self.order] = choices
        return out


def distance_terms(ctx: ModelContext) -> np.ndarray:
    """`common.od_terms` of this feedback iteration, computed once: the skims only change at its end"""
    if ctx.od_terms is None:
        ctx.od_terms = od_terms(ctx)
    return ctx.od_terms


def _zone_utility(ctx: ModelContext, coefficients: dict) -> np.ndarray:
    utility = ln_size(ctx.landuse, coefficients["size"]) + ctx.landuse.size(coefficients["zone_columns"])
    return utility + zone_constants(ctx.landuse, coefficients)


def accessibility(ctx: ModelContext, purpose_index: int) -> np.ndarray:
    """Tour destination logsum of a purpose without a usual location, from every zone.

    Parameters
    ----------
    ctx : ModelContext
        With the destination logsums of the iteration.
    purpose_index : int
        Position of the purpose in the settings.

    Returns
    -------
    np.ndarray
        float64 [Z, 5], by home zone and logsum segment; -inf where no destination is available.
    """
    n_zones = len(ctx.landuse.zone_ids)
    coefficients = ctx.coefficients.tour_destination[ctx.settings.purposes[purpose_index]]
    choice = GroupedChoice(
        ctx,
        distance_terms(ctx),
        origin=np.repeat(np.arange(n_zones), N_LOGSUM_SEGMENTS),
        kind=np.zeros(n_zones * N_LOGSUM_SEGMENTS, np.int64),
        segment=np.tile(np.arange(N_LOGSUM_SEGMENTS), n_zones),
        purpose_of_kind=[purpose_index],
        coefficients=[coefficients],
    )
    return choice.logsums(_zone_utility(ctx, coefficients)[None]).reshape(n_zones, N_LOGSUM_SEGMENTS)


def run(ctx: ModelContext) -> None:
    """Set the destination of every tour and drop the tours that find none."""
    tours, purposes = ctx.tours, ctx.settings.purposes
    destination = np.full(len(tours), -1, np.int32)
    for name, usual_zone in (("work", ctx.work_zone), ("education", ctx.school_zone)):
        if name in purposes:
            of_purpose = tours.purpose == purposes.index(name)
            destination[of_purpose] = usual_zone[tours.person_index[of_purpose]]

    others = [i for i, name in enumerate(purposes) if name not in USUAL_LOCATION]
    rows = np.flatnonzero(np.isin(tours.purpose, others))
    if rows.size:
        coefficients = [ctx.coefficients.tour_destination[purposes[i]] for i in others]
        purpose = tours.purpose[rows]
        choice = GroupedChoice(
            ctx,
            distance_terms(ctx),
            origin=tours.origin[rows],
            kind=np.searchsorted(others, purpose),
            segment=ctx.person_segment(ctx.segment, tours.person_index[rows]),
            purpose_of_kind=others,
            coefficients=coefficients,
        )
        chooser_keys = _rng.chooser_keys(
            ctx.settings.seed,
            keys.TOUR_DESTINATION,
            ctx.population.person_id[tours.person_index[rows]],
            ctx.settings.purpose_codes[purpose],
            tours.instance[rows],
        )
        destination[rows] = choice.choose(np.stack([_zone_utility(ctx, c) for c in coefficients]), chooser_keys)

    tours.destination = destination
    found = destination >= 0
    ctx.tours = tours if found.all() else tours.take(found)
    logger.info("Dropped %d of %d tours without a destination", len(tours) - len(ctx.tours), len(tours))
