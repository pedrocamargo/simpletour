"""Step 7: stops on the way out and back, their number, purpose and zone."""

from __future__ import annotations

from itertools import pairwise

import numpy as np

from simpletour import _keys as keys
from simpletour import _terms as terms
from simpletour._context import ModelContext
from simpletour._data.containers import Tours
from simpletour._data.settings import Settings
from simpletour._engine import _choice, _detour, _rng
from simpletour._steps.common import zone_constants

_LEGS = ("outbound", "return")
# The impedance of the stops of each kind of mode, its key in detours.yml, and the class of its stop frequency terms:
# 0 car, 1 transit, 2 active. The kinds with station access make no stops
_IMPEDANCE = {"car_driver": "car", "car_passenger": "car", "transit": "transit", "walk": "walk", "bike": "bike"}
_FREQUENCY_CLASS = {"car": 0, "transit": 1, "walk": 2, "bike": 2}
_ACTIVE_FIELD = {"walk": 0, "bike": 1}  # of skims.active


def run(ctx: ModelContext) -> None:
    """Choose the stops of every tour and write their purposes and zones to `ctx.tours`"""
    tours = ctx.tours
    row_of_mode, rows = _impedance_rows(ctx.settings)
    tour, leg = _stop_legs(ctx, tours, row_of_mode, rows)
    purpose = _stop_purposes(ctx, tours, tour, leg)
    found = purpose >= 0  # not on a leg without stop purposes
    tour, leg, purpose = tour[found], leg[found], purpose[found]
    zone = _stop_zones(ctx, tours, tour, leg, purpose, row_of_mode, rows)
    fields = (
        (tours.stop_out_purpose, tours.stop_out_zone),
        (tours.stop_ret_purpose, tours.stop_ret_zone),
    )
    for code, (purposes, zones) in enumerate(fields):
        purposes[:] = -1
        zones[:] = -1
        chosen = (leg == code) & (zone >= 0)  # a stop without any available zone is dropped
        purposes[tour[chosen]] = purpose[chosen]
        zones[tour[chosen]] = zone[chosen]


# The rows of the impedance factor stack: the row of each mode by its column in the mode table (-1: no stops), and what
# each row is, with its index: its impedance and the transit group or the range in km of its modes. Modes of a kind
# share a row where their skims or ranges are the same; the walk row of the settings' range is there with transit,
# whose stops within the origin or destination zone are walked to
def _impedance_rows(settings: Settings) -> tuple[np.ndarray, dict[tuple[str, float], int]]:
    table = settings.mode_table
    row_of_mode = np.full(table.column.max(initial=-1) + 1, -1, np.int32)
    rows: dict[tuple[str, float], int] = {}
    for m, kind in enumerate(table.kind.tolist()):
        impedance = _IMPEDANCE.get(terms.KINDS[kind])
        if impedance is None:
            continue
        detail = {"car": 0.0, "transit": table.transit[m]}.get(impedance, table.max_km[m])
        row_of_mode[table.column[m]] = rows.setdefault((impedance, float(detail)), len(rows))
    if any(impedance == "transit" for impedance, _ in rows):
        rows.setdefault(_walk(settings), len(rows))
    return row_of_mode, rows


def _walk(settings: Settings) -> tuple[str, float]:
    """The key of the walk row of the settings' range"""
    return "walk", float(settings.los_params[terms.LOS_PARAMS.index("max_walk_km")])


def _keys(ctx: ModelContext, tours: Tours, rows: np.ndarray, step: int, leg: np.ndarray | None = None) -> np.ndarray:
    return _rng.chooser_keys(
        ctx.settings.seed,
        step,
        ctx.population.person_id[tours.person_index[rows]],
        ctx.settings.purpose_codes[tours.purpose[rows]],
        tours.instance[rows],
        None if leg is None else leg + 1,
    )


# Stop frequency choice -> tour row and leg (0 outbound, 1 return) of every stop
def _stop_legs(
    ctx: ModelContext, tours: Tours, row_of_mode: np.ndarray, impedance_rows: dict[tuple[str, float], int]
) -> tuple[np.ndarray, np.ndarray]:
    rows = np.flatnonzero(row_of_mode[tours.mode] >= 0)
    frequency_class = np.array([_FREQUENCY_CLASS[impedance] for impedance, _ in impedance_rows], np.int8)
    frequency = ctx.coefficients.detours["frequency"]

    def term(name: str) -> np.ndarray:  # (purposes, 1, 1, [none, outbound, return, both])
        return np.array([frequency[p][name] for p in ctx.settings.purposes])[:, None, None]

    # Utilities by purpose, tour duration in hours and mode class: few distinct rows for millions of tours
    hours = np.arange(terms.HOURS)[:, None, None]
    mode_class = np.arange(3)[:, None]
    table = term("constant") + term("duration") * hours
    table = table + term("transit") * (mode_class == 1)
    table += term("active") * (mode_class == 2)
    V = table[
        tours.purpose[rows], tours.ret_hour[rows] - tours.out_hour[rows], frequency_class[row_of_mode[tours.mode[rows]]]
    ]
    chosen = _choice.mnl_choose(V, _keys(ctx, tours, rows, keys.STOP_FREQUENCY), _rng.alt_keys(np.arange(4)))
    out, ret = rows[chosen & 1 > 0], rows[chosen & 2 > 0]
    return np.concatenate([out, ret]), np.repeat(np.array([0, 1], np.int8), [len(out), len(ret)])


def _stop_purposes(ctx: ModelContext, tours: Tours, tour: np.ndarray, leg: np.ndarray) -> np.ndarray:
    purposes = ctx.settings.purposes
    table = ctx.coefficients.detours["purpose"]
    share = np.array([[[table[t][name].get(s, 0.0) for s in purposes] for name in _LEGS] for t in purposes])
    with np.errstate(divide="ignore"):
        V = np.log(share)[tours.purpose[tour], leg]
    chooser = _keys(ctx, tours, tour, keys.STOP_PURPOSE, leg)
    return _choice.mnl_choose(V, chooser, _rng.alt_keys(ctx.settings.purpose_codes))


# out = exp(beta * impedance) where available and 0 elsewhere, and its transpose; impedance may be out itself
def _fill(out: np.ndarray, out_t: np.ndarray, impedance: np.ndarray, beta: float, available: np.ndarray) -> None:
    with np.errstate(invalid="ignore"):  # 0 * inf
        np.multiply(impedance, beta, out=out)
    np.exp(out, out=out)
    out[~available] = 0
    _detour.transpose(out, out_t)


# Zone index of every stop, -1 when no zone is available
def _stop_zones(
    ctx: ModelContext,
    tours: Tours,
    tour: np.ndarray,
    leg: np.ndarray,
    purpose: np.ndarray,
    row_of_mode: np.ndarray,
    impedance_rows: dict[tuple[str, float], int],
) -> np.ndarray:
    settings, skims = ctx.settings, ctx.skims
    location = ctx.coefficients.detours["location"]
    beta = location["impedance"]
    n_zones = len(ctx.landuse.zone_ids)
    tour_destination = ctx.coefficients.tour_destination  # whose zone constants also apply to stops of the purpose
    size = np.array(
        [
            ctx.landuse.size(location["size"].get(name, {}))
            * np.exp(zone_constants(ctx.landuse, tour_destination.get(name)))
            for name in settings.purposes
        ]
    )

    outbound = leg == 0
    home, destination = tours.origin[tour], tours.destination[tour]
    origin = np.where(outbound, home, destination)
    end = np.where(outbound, destination, home)
    period = np.where(outbound, tours.out_period[tour], tours.ret_period[tour])
    row = row_of_mode[tours.mode[tour]]
    chooser = _keys(ctx, tours, tour, keys.STOP_LOCATION, leg)
    alt = _rng.alt_keys(ctx.landuse.zone_ids)

    n_rows = len(impedance_rows)
    factors = np.empty((n_rows, n_zones, n_zones), np.float32)
    factors_t = np.empty_like(factors)
    for (impedance, max_km), r in impedance_rows.items():
        if impedance in _ACTIVE_FIELD:
            distance = skims.active[_ACTIVE_FIELD[impedance]]
            within = distance <= np.float32(max_km)  # on each of the two legs, as for a tour
            _fill(factors[r], factors_t[r], distance, beta[impedance], within)

    # By period, then factor row and origin so that the kernel reads the factor rows in order
    order = np.argsort((period.astype(np.int64) * n_rows + row) * n_zones + origin)
    bounds = np.searchsorted(period[order], np.arange(len(settings.periods) + 1))
    zone = np.empty(len(tour), np.int32)
    for p, (start, stop) in enumerate(pairwise(bounds)):
        if start == stop:
            continue
        for (impedance, group), r in impedance_rows.items():
            if impedance == "car":
                time = skims.road[p, 0]
                _fill(factors[r], factors_t[r], time, beta["car"], np.isfinite(time))
            elif impedance == "transit":
                at = int(group) * len(settings.transit_periods) + settings.transit_period_of[p]
                ivt, wait, walk, boardings = skims.transit[at]
                total = np.add(ivt, wait, out=factors[r])
                total += walk
                _fill(factors[r], factors_t[r], total, beta["transit"], boardings > 0)
                # There is no intrazonal transit: a transit tour walks to a stop in its own origin or destination zone
                for matrix in (factors[r], factors_t[r]):
                    np.fill_diagonal(matrix, np.diagonal(factors[impedance_rows[_walk(settings)]]))
        now = order[start:stop]
        zone[now] = _detour.choose_stops(
            chooser[now], origin[now], end[now], row[now], purpose[now], factors, factors_t, size, alt
        )
    return zone
