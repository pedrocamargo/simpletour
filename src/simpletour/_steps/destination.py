"""Step 4, tour destinations, and the grouped destination choice it shares with step 1."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from simpletour import _keys as keys
from simpletour._engine import _destination, _rng
from simpletour._steps.common import ln_size, od_terms, zone_constants

if TYPE_CHECKING:
    from simpletour._context import ModelContext


class GroupedChoice:
    """Destination MNL over all zones of choosers grouped by origin, kind and logsum segment.

    A kind is what shares one set of coefficients: a sector, a school level or a tour purpose. The methods take
    `base`, float64 [K, Z]: the ln size and other zone terms of each kind, -inf where a zone is unavailable.

    Parameters
    ----------
    ctx : ModelContext
        With the destination logsums of the kinds' purposes held; the zone ids of its land use key the errors.
    od : np.ndarray
        float32 [2, Z, Z]: the distance and log distance of every zone pair, from `common.od_terms`.
    origin : np.ndarray
        int [n]: home zone index of each chooser.
    kind : np.ndarray
        int [n]: kind of each chooser, 0..K-1.
    segment : np.ndarray
        int [n]: logsum segment of each chooser (`ModelContext.person_segment`).
    purpose_of_kind : array-like
        int [K]: index of the purpose whose destination logsums each kind uses.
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
        n_segments = self.n_segments = ctx.logsums.shape[2]
        self.order, origin, types, self.offsets = _destination.group_choosers(origin, kind * n_segments + segment)
        self.group = np.empty(self.order.size, np.int32)
        self.group[self.order] = np.repeat(np.arange(types.size, dtype=np.int32), np.diff(self.offsets))
        held = np.array([ctx.logsum_purposes.index(purpose) for purpose in purpose_of_kind])[types // n_segments]

        def per_type(values: list) -> np.ndarray:
            return np.repeat(np.array(values, np.float64), n_segments, axis=0)

        self.arguments = {
            "group_origin": origin,
            "group_type": types,
            "group_ls_row": (origin * ctx.logsums.shape[1] + held) * n_segments + types % n_segments,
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
            base=np.repeat(base, self.n_segments, axis=0),
            choose=chooser_keys is not None,
            **self.arguments,
            **expected,
        )

    def logsums(self, base: np.ndarray) -> np.ndarray:
        """Destination logsum of each chooser, float64 [n]."""
        return self._kernel(base, self.offsets)[1][self.group]

    def mean_logsums(self, base: np.ndarray) -> np.ndarray:
        """Mean of each chooser's row of destination logsums over its destination probabilities, float64 [n]; -inf
        when no zone is available."""
        return self._kernel(base, self.offsets, mean_logsums=True)[3][self.group]

    def expected(self, base: np.ndarray, counted: np.ndarray) -> np.ndarray:
        """Expected choosers per (kind, zone), float64 [K, Z], over the choosers where `counted`."""
        counts = np.bincount(self.group[counted], minlength=self.offsets.size - 1)
        return self._kernel(
            base,
            np.concatenate([[0], counts.cumsum()]),
            expected_row_of_type=np.repeat(np.arange(len(base)), self.n_segments),
            n_expected_rows=len(base),
        )[2]

    def choose(self, base: np.ndarray, chooser_keys: np.ndarray) -> np.ndarray:
        """Zone index of each chooser with keyed errors, int32 [n]; -1 when no zone is available."""
        choices = self._kernel(base, self.offsets, chooser_keys[self.order])[0]
        out = np.empty_like(choices)
        out[self.order] = choices
        return out


def distance_terms(ctx: ModelContext) -> np.ndarray:
    """`common.od_terms` of the current skims, computed once"""
    if ctx.od_terms is None:
        ctx.od_terms = od_terms(ctx)
    return ctx.od_terms


def zone_utility(ctx: ModelContext, coefficients: dict) -> np.ndarray:
    """The zone terms of a tour destination entry, float64 [Z]: ln size, zone columns and constants; -inf for size 0"""
    utility = ln_size(ctx.landuse, coefficients["size"]) + ctx.landuse.size(coefficients["zone_columns"])
    return utility + zone_constants(ctx.landuse, coefficients)


def accessibility(ctx: ModelContext, purpose_index: int, mean: bool = False) -> np.ndarray:
    """Tour destination logsum of a purpose without a usual location, from every zone.

    Parameters
    ----------
    ctx : ModelContext
        With the destination logsums of the purpose held.
    purpose_index : int
        Position of the purpose in the settings.
    mean : bool
        Instead, the mean of the purpose's destination logsums (those of departure time and mode) over the destination
        probabilities.

    Returns
    -------
    np.ndarray
        float64 [Z, logsum segments], by home zone and segment; -inf where no destination is available.
    """
    n_zones, n_segments = len(ctx.landuse.zone_ids), ctx.logsums.shape[2]
    coefficients = ctx.coefficients.tour_destination[ctx.settings.purposes[purpose_index]]
    choice = GroupedChoice(
        ctx,
        distance_terms(ctx),
        origin=np.repeat(np.arange(n_zones), n_segments),
        kind=np.zeros(n_zones * n_segments, np.int64),
        segment=np.tile(np.arange(n_segments), n_zones),
        purpose_of_kind=[purpose_index],
        coefficients=[coefficients],
    )
    base = zone_utility(ctx, coefficients)[None]
    return (choice.mean_logsums(base) if mean else choice.logsums(base)).reshape(n_zones, n_segments)


def run(ctx: ModelContext, person: np.ndarray, purpose: np.ndarray, instance: np.ndarray) -> np.ndarray:
    """Destination of each of some tours of purposes without a usual location, whose logsums are held

    Parameters
    ----------
    ctx : ModelContext
    person, purpose, instance : np.ndarray
        int [n]: the person index, purpose index and instance of each tour.

    Returns
    -------
    np.ndarray
        int32 [n]: the zone index, with keyed errors; -1 where no zone is available.
    """
    if not person.size:  # the purposes waiting for destinations made no tours
        return np.empty(0, np.int32)
    population, settings = ctx.population, ctx.settings
    kinds = np.unique(purpose)
    coefficients = [ctx.coefficients.tour_destination[settings.purposes[i]] for i in kinds]
    choice = GroupedChoice(
        ctx,
        distance_terms(ctx),
        origin=population.home_zone[population.household_index[person]],
        kind=np.searchsorted(kinds, purpose),
        segment=ctx.person_segment(ctx.segment, person),
        purpose_of_kind=kinds,
        coefficients=coefficients,
    )
    chooser_keys = _rng.chooser_keys(
        settings.seed, keys.TOUR_DESTINATION, population.person_id[person], settings._purpose_codes[purpose], instance
    )
    return choice.choose(np.stack([zone_utility(ctx, c) for c in coefficients]), chooser_keys)
