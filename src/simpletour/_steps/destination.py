"""Step 4, tour destinations, and the grouped destination choice it shares with step 1."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, cast

import numpy as np

from simpletour import _forms
from simpletour import _keys as keys
from simpletour._engine import _destination, _rng
from simpletour._steps import measures
from simpletour._steps.common import by_codes, road_matrix, size_utility, zone_constants
from simpletour._terms import N_LOGSUM_SEGMENTS, N_SEGMENTS

if TYPE_CHECKING:
    from simpletour._context import ModelContext


class GroupedChoice:
    """Destination MNL over all zones of choosers grouped by origin, kind, term segment and logsum segment.

    A kind is what shares one set of coefficients: a sector, a school level or a tour purpose. The methods take
    `base`, float64 [K, Z]: the ln size and other zone terms of each kind, -inf where a zone is unavailable.

    Parameters
    ----------
    ctx : ModelContext
        With the destination logsums of the kinds' purposes held; the zone ids of its land use key the errors.
    origin : np.ndarray
        int [n]: home zone index of each chooser.
    kind : np.ndarray
        int [n]: kind of each chooser, 0..K-1.
    segment : np.ndarray
        int [n]: logsum segment of each chooser (`ModelContext.person_segment`).
    purpose_of_kind : array-like
        int [K]: index of the purpose whose destination logsums each kind uses.
    coefficients : list of dict
        Per kind, the location entry: `logsum`, `distance`, `time`, `intrazonal`, `same_district`, `district_pairs` and
        `segments`.
    persons : np.ndarray, optional
        int [n]: the person index of each chooser, which gives the income band, person type and population column of
        `segments`.
    term_segments : np.ndarray, optional
        int [n]: instead, the term segment of each chooser (`term_segment`).
    """

    def __init__(
        self,
        ctx: ModelContext,
        origin: np.ndarray,
        kind: np.ndarray,
        segment: np.ndarray,
        purpose_of_kind: np.ndarray | list[int],
        coefficients: list[dict],
        persons: np.ndarray | None = None,
        term_segments: np.ndarray | None = None,
    ):
        kind = kind.astype(np.int64)  # industry codes are int8
        n_segments = ctx.logsums.shape[2]
        if term_segments is None:
            term_segments = np.zeros(kind.size, np.int64)
            for k, entry in enumerate(coefficients):
                if term_dims(ctx, entry):
                    rows = np.flatnonzero(kind == k)
                    who = None if persons is None else persons[rows]
                    term_segments[rows] = term_segment(ctx, entry, persons=who, segment=segment[rows])
        n_terms = int(term_segments.max(initial=0)) + 1
        self.n_rows = n_terms * n_segments  # rows of `base` and the coefficients of each kind
        types = (kind * n_terms + term_segments) * n_segments + segment
        self.order, origin, types, self.offsets = _destination.group_choosers(origin, types)
        self.group = np.empty(self.order.size, np.int32)
        self.group[self.order] = np.repeat(np.arange(types.size, dtype=np.int32), np.diff(self.offsets))
        held = np.array([ctx.logsum_purposes.index(purpose) for purpose in purpose_of_kind])[types // self.n_rows]

        od, district, district_terms, od_coef = _od_terms(ctx, coefficients, n_terms)

        def per_type(values: list) -> np.ndarray:
            return np.repeat(np.array(values, np.float64), self.n_rows, axis=0)

        self.arguments = {
            "group_origin": origin,
            "group_type": types,
            "group_ls_row": (origin * ctx.logsums.shape[1] + held) * n_segments + types % n_segments,
            "logsums": ctx.logsums.reshape(-1, ctx.logsums.shape[-1]),
            "ls_coef": per_type([c["logsum"] for c in coefficients]),
            "od_terms": od,
            "district": district,
            "district_terms": district_terms,
            "od_coef": np.repeat(od_coef, n_segments, axis=0),
            "intrazonal": per_type([c["intrazonal"] for c in coefficients]),
            "alt_keys": _rng.alt_keys(ctx.landuse.zone_ids),
        }

    def _kernel(self, base: np.ndarray, offsets: np.ndarray, chooser_keys: np.ndarray | None = None, **expected):
        return _destination.destination_choice(
            offsets=offsets,
            chooser_keys=chooser_keys,
            base=np.repeat(base, self.n_rows, axis=0),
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
            expected_row_of_type=np.repeat(np.arange(len(base)), self.n_rows),
            n_expected_rows=len(base),
        )[2]

    def choose(self, base: np.ndarray, chooser_keys: np.ndarray) -> np.ndarray:
        """Zone index of each chooser with keyed errors, int32 [n]; -1 when no zone is available."""
        choices = self._kernel(base, self.offsets, chooser_keys[self.order])[0]
        out = np.empty_like(choices)
        out[self.order] = choices
        return out


def _od_terms(
    ctx: ModelContext, coefficients: list[dict], n_terms: int
) -> tuple[list[np.ndarray], np.ndarray | None, list[np.ndarray], np.ndarray]:
    """The kernel's terms of the location entries `coefficients`: K od terms, float32 [Z, Z]; the district index of
    every zone, int32 [Z]; M district terms, float32 [D, D]; and their coefficients, float64 [kinds * n_terms, K + M], a
    row for the entry's own terms, then one for those of each of its segments
    """
    of_entries = [
        [{name: term for name, (term, _) in own.items()} for own in term_sets(ctx, entry)] for entry in coefficients
    ]
    used: dict[tuple, dict] = {}  # by road field and form, a term with those basis functions
    for terms in (terms for sets in of_entries for terms in sets):
        for field in ("distance", "time"):
            term = terms[field]
            # The linear_log distance terms stay whatever their coefficients, and come first
            if (field == "distance" and term["form"] == "linear_log") or not _forms.is_zero(term):
                used.setdefault((field, _forms.key(term)), term)
    used = dict(sorted(used.items(), key=lambda item: item[0] != ("distance", ("linear_log",))))

    od = [matrix for (field, _), term in used.items() for matrix in od_basis(ctx, field, term)]
    od_coef, same = [], []
    for sets in of_entries:
        for k in range(n_terms):
            terms = sets[k] if k < len(sets) else sets[0]
            row = []
            for (field, form), like in used.items():
                own = _forms.key(terms[field]) == form
                row += _forms.coefficients(terms[field]) if own else [0.0] * len(_forms.coefficients(like))
            od_coef.append(row)
            same.append(terms["same_district"])
    od_coef = np.array(od_coef, np.float64)
    district, tables = None, []
    if any(same):
        district, table = district_basis(ctx)
        tables.append(table)
        od_coef = np.column_stack([od_coef, same])
    pairs_of_kind = [entry["district_pairs"] for entry in coefficients]
    for pairs in dict.fromkeys(filter(None, pairs_of_kind)):  # kinds with equal pairs share a table
        district, table = district_basis(ctx, pairs)
        tables.append(table)
        od_coef = np.column_stack([od_coef, np.repeat([own == pairs for own in pairs_of_kind], n_terms)])
    return od, district, tables, od_coef


def od_basis(ctx: ModelContext, field: str, term: dict) -> list[np.ndarray]:
    """The basis functions of a term over the road `field` of the current skims, each float32 [Z, Z], computed once"""
    key = (field, _forms.key(term))
    if key not in ctx.od_terms:
        ctx.od_terms[key] = _forms.basis(term, road_matrix(ctx, field))
    return ctx.od_terms[key]


def zone_districts(ctx: ModelContext) -> np.ndarray:
    """The district id of every zone, float64 [Z], of `districts` in the settings, which must give them"""
    return ctx.landuse.column(cast("str", ctx.settings.districts))


def district_basis(
    ctx: ModelContext, pairs: tuple[tuple[int, int, float], ...] | str = "same"
) -> tuple[np.ndarray, np.ndarray]:
    """The district index of every zone, int32 [Z], and a table by the origin's district and the destination's, float32
    [D, D]: 1 on the same district, or for `pairs` of (from, to, value) the sum of the values of those between the two
    """
    ids, district = np.unique(zone_districts(ctx), return_inverse=True)
    if isinstance(pairs, str):
        table = (ids[:, None] == ids).astype(np.float32)
    else:
        table = np.zeros((ids.size, ids.size), np.float32)
        for a, b, value in pairs:
            table[np.ix_(ids == a, ids == b)] += value
    return district.astype(np.int32), table


def term_dims(ctx: ModelContext, entry: dict) -> dict[str, list]:
    """What tells the term segments of a location entry apart, the `by` of its `segments` and of its distance and time
    terms, each with the data codes that have terms of their own, those of the segments first"""
    segments = entry["segments"]
    by, names = segments["by"], list(segments["values"])
    dims: dict[str, list] = {}
    if by == "income_band":
        dims[by] = [band - 1 for band in names]
    elif by == "person_type":
        dims[by] = [ctx.settings.person_types.index(name) for name in names]
    elif by:
        dims[by] = names[:]
    for own in (entry, *segments["values"].values()):
        for term in (own.get("distance"), own.get("time")):
            if term and term["form"] == "by":
                codes = dims.setdefault(term["by"], [])
                codes += [code for code in term["codes"] if code not in codes]
    return dims


def term_sets(ctx: ModelContext, entry: dict) -> list[dict]:
    """The distance, time and same_district terms of every term segment of a location entry, by name: the term that its
    choosers have, and whose it is, (segment, code): the segment (None: the entry) and, of a `by` term, the code (None:
    its own term)"""
    segments, dims = entry["segments"], term_dims(ctx, entry)
    names = list(segments["values"])
    sets = []
    for index in range(math.prod(len(codes) + 1 for codes in dims.values())):
        code, segment, rest = {}, None, index
        for by, codes in dims.items():
            rest, k = divmod(rest, len(codes) + 1)
            code[by] = codes[k - 1] if k else None
            if by == segments["by"] and 0 < k <= len(names):
                segment = names[k - 1]
        own = {}
        for field in ("distance", "time", "same_district"):
            holder = segment if segment is not None and field in segments["values"][segment] else None
            term = entry[field] if holder is None else segments["values"][holder][field]
            at = None
            if field != "same_district" and term["form"] == "by":
                of_code = dict(_forms.parts(term))
                at = code[term["by"]] if code[term["by"]] in of_code else None
                term = of_code[at]
            own[field] = term, (holder, at)
        sets.append(own)
    return sets


def term_segment(
    ctx: ModelContext,
    entry: dict,
    persons: np.ndarray | None = None,
    households: np.ndarray | None = None,
    segment: np.ndarray | None = None,
) -> np.ndarray | int:
    """Which distance and time terms of a location entry each chooser has, a position in `term_sets`: 0 its own

    By the chooser's income band (of `households`, or of those of `persons`), person type (of `persons`), car
    sufficiency (of the logsum `segment`) or population column (a person column of `persons`, a household one of
    `households`), as the entry's `segments` and the `by` of its terms are; what isn't given counts as no code.
    """
    cars = None
    if segment is not None:
        own = segment % N_LOGSUM_SEGMENTS
        cars = own - (N_SEGMENTS - 1) * (own >= N_SEGMENTS)
    index, stride = 0, 1
    for by, codes in term_dims(ctx, entry).items():
        value = by_codes(ctx, by, persons, households, cars)
        if value is not None:
            index += stride * np.select([value == code for code in codes], list(range(1, len(codes) + 1)), 0)
        stride *= len(codes) + 1
    return index


def zone_utility(ctx: ModelContext, coefficients: dict) -> np.ndarray:
    """The zone terms of a tour destination entry, float64 [Z]: size, zone columns and constants; -inf for size 0"""
    utility = size_utility(ctx.landuse, coefficients, coefficients["size"]) + zone_column_utility(ctx, coefficients)
    return utility + zone_constants(ctx.landuse, coefficients)


def zone_column_utility(ctx: ModelContext, coefficients: dict) -> np.ndarray:
    """The `zone_columns` terms of a location entry, float64 [Z]"""
    total = np.zeros(len(ctx.landuse.zone_ids))
    for column, term in coefficients["zone_columns"].items():
        total += _forms.evaluate(term, measures.zone_column(ctx, column))
    return total


def accessibility(
    ctx: ModelContext, purpose_index: int, mean: bool = False, by_term_segment: bool = False
) -> np.ndarray:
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
    by_term_segment : bool
        Where the purpose's terms differ by other than car sufficiency (`segments`, `by`), give every term segment
        (`term_segment`).

    Returns
    -------
    np.ndarray
        float64 [Z, logsum segments], by home zone and segment, with the entry's own distance and time terms, or those
        of the segment's car sufficiency; -inf where no destination is available. With `by_term_segment`, float64 [term
        segments, Z, logsum segments], the first being these.
    """
    n_zones, n_segments = len(ctx.landuse.zone_ids), ctx.logsums.shape[2]
    coefficients = ctx.coefficients.tour_destination[ctx.settings.purposes[purpose_index]]
    dims = term_dims(ctx, coefficients)
    n_terms = 1
    if by_term_segment and set(dims) - {"car_sufficiency"}:
        n_terms = math.prod(len(codes) + 1 for codes in dims.values())
    segment = np.tile(np.arange(n_segments), n_terms * n_zones)
    term_segments = None
    if n_terms > 1:
        term_segments = np.repeat(np.arange(n_terms), n_zones * n_segments)
        stride = 1
        for by, codes in dims.items():
            if by == "car_sufficiency":  # that of the logsum segment, whichever the term segment
                term_segments -= term_segments // stride % (len(codes) + 1) * stride
                term_segments += term_segment(ctx, coefficients, segment=segment)
            stride *= len(codes) + 1
    choice = GroupedChoice(
        ctx,
        origin=np.tile(np.repeat(np.arange(n_zones), n_segments), n_terms),
        kind=np.zeros(n_terms * n_zones * n_segments, np.int64),
        segment=segment,
        purpose_of_kind=[purpose_index],
        coefficients=[coefficients],
        term_segments=term_segments,
    )
    base = zone_utility(ctx, coefficients)[None]
    values = (choice.mean_logsums(base) if mean else choice.logsums(base)).reshape(n_terms, n_zones, n_segments)
    return values if by_term_segment else values[0]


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
        origin=population.home_zone[population.household_index[person]],
        kind=np.searchsorted(kinds, purpose),
        segment=ctx.person_segment(ctx.segment, person),
        purpose_of_kind=kinds,
        coefficients=coefficients,
        persons=person,
    )
    chooser_keys = _rng.chooser_keys(
        settings.seed, keys.TOUR_DESTINATION, population.person_id[person], settings._purpose_codes[purpose], instance
    )
    return choice.choose(np.stack([zone_utility(ctx, c) for c in coefficients]), chooser_keys)
