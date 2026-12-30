"""Out-of-home tours: those of the survey's trips, the estimation of `out_of_home.yml` and the survey's targets."""

from __future__ import annotations

import copy
import logging
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import yaml

from simpletour import _forms
from simpletour import _terms as terms
from simpletour._data.settings import OUT_OF_HOME_DURATIONS as DURATIONS
from simpletour._data.settings import OUT_OF_HOME_MOST, _merge_purpose, usual_purposes
from simpletour._steps import measures, parking
from simpletour._steps.common import zone_constants
from simpletour.estimation._linear import power_columns
from simpletour.estimation._spec import EstimationData, Result, _element, _purpose_key, _six

if TYPE_CHECKING:
    from simpletour._context import ModelContext
    from simpletour.estimation._spec import Spec
    from simpletour.estimation._survey import Survey

HOME = -2  # the purpose of a trip home
MAX_PER_TOUR = 2  # without `max_per_tour` in `out_of_home.yml`, or less where the model doesn't load as many

logger = logging.getLogger(__name__)


def _file(survey: Survey) -> tuple[dict, list[int], int]:
    """The model's `out_of_home.yml`, {} without one, and its anchor purposes, by index, and `max_per_tour`"""
    settings = survey.model.settings
    path = settings.coefficients_folder / "out_of_home.yml"
    raw = (yaml.safe_load(path.read_text(encoding="utf-8")) or {}) if path.is_file() else {}
    names = raw.get("anchors") or usual_purposes(settings)
    anchors = [r for r, name in enumerate(settings.purposes) if name in names]
    most = raw.get("max_per_tour")
    if most is None:
        most = min(MAX_PER_TOUR, OUT_OF_HOME_MOST // max(int(settings._max_tours[anchors].sum()), 1))
    return raw, anchors, most


def out_of_home_tours(survey: Survey) -> pd.DataFrame:
    """The out-of-home tours of the survey's trips: `tour` (the row of the anchor tour in the survey's), `purpose`,
    `destination`, `mode`, `out_hour` and `ret_hour`, as indices and hours from `day_start`, -1 unknown

    A person is at an anchor from a trip to the destination of an anchor tour with its purpose to the next trip home.
    The trips from there to the next one back, with the same purpose and zone, are one out-of-home tour, if any of them
    goes elsewhere: to the place of the first purpose of the settings among those in between, by the mode of that trip.
    """
    if survey._trips is None:
        raise ValueError("out-of-home tours need the `trips` of the Survey")
    tours = survey._tours
    rows = np.flatnonzero(np.isin(tours.purpose, _file(survey)[1]) & (tours.destination >= 0))
    anchored: dict[tuple, list[int]] = {}  # the tours of a person, purpose and zone, by hour of departure
    for row in rows[np.argsort(tours.out_hour[rows], kind="stable")].tolist():
        key = (tours.person_index[row], tours.purpose[row], tours.destination[row])
        anchored.setdefault(key, []).append(row)

    found, person, at, chain = [], -1, -1, []
    trips = (survey._trips[column].tolist() for column in ("person", "purpose", "destination", "mode", "hour"))
    for who, purpose, destination, mode, hour in zip(*trips, strict=True):
        if who != person or purpose == HOME:
            person, at = who, -1
            if purpose == HOME:
                continue
        if at < 0:
            if own := anchored.get((person, purpose, destination)):
                at = ([row for row in own if tours.out_hour[row] <= hour] or own[:1])[-1]
                chain = []
            continue
        chain.append((purpose, destination, mode, hour))
        if purpose == tours.purpose[at] and destination == tours.destination[at]:
            if stops := [stop for stop in chain[:-1] if stop[0] >= 0]:
                found.append((at, *min(stops, key=lambda stop: stop[0])[:3], chain[0][3], hour))
            chain = []
    table = pd.DataFrame(found, columns=["tour", "purpose", "destination", "mode", "out_hour", "ret_hour"])
    return table.astype(np.int64).sort_values("tour", kind="stable", ignore_index=True)


def _leg(
    ctx: ModelContext, mode: int, period: np.ndarray, origin: np.ndarray, destination: np.ndarray, persons: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The minutes of one leg of a mode without station access, inf where it has none, and its money before the shares
    of car passengers, as the model's step takes them"""
    settings, table, skims = ctx.settings, ctx.settings._mode_table, ctx.skims
    kind = terms.KINDS[table.kind[mode]]
    if kind in ("walk", "bike"):
        km = skims._active[("walk", "bike").index(kind), origin, destination].astype(np.float64)
        return np.where(km <= table.max_km[mode], km / table.speed_kmh[mode] * 60, np.inf), np.zeros(km.shape)
    time, km, toll = (skims._road[period, f, origin, destination].astype(np.float64) for f in range(3))
    if kind != "transit":
        operating = settings._los_params[terms.LOS_PARAMS.index("operating_cost_per_km")]
        return time, operating * km + toll
    group = table.transit[mode]
    at = group * len(settings.transit_periods) + settings._transit_period_of[period]
    ivt, wait, walk, boardings = (skims._transit[at, f, origin, destination].astype(np.float64) for f in range(4))
    fare_class = settings._fare_class[ctx.population.person_type[persons]]
    base, extra, per_km = settings._fares[fare_class, group].T
    money = base + extra * (boardings - 1) + per_km * np.where(np.isfinite(km), km, 0)
    if (zoned := ctx.zone_fares) is not None:
        money = money + zoned.fare[fare_class, group, zoned.zone[origin], zoned.zone[destination]]
    return np.where(boardings > 0, ivt + wait + walk, np.inf), money


def _anchor_tours(survey: Survey, ctx: ModelContext) -> dict[str, np.ndarray]:
    """Of every tour of the survey, the clock of the stay at its destination: `arrive` and `leave`, hours from
    `day_start`, -1 unknown

    A tour arrives its outbound hour plus the whole hours of that leg's minutes, none where the skims have no leg; by
    car where its mode is unknown or has station access.
    """
    tours, table = survey._tours, ctx.settings._mode_table
    known = (tours.out_hour >= 0) & (tours.destination >= 0)
    out = np.where(known, tours.out_hour, 0).astype(np.intp)
    period = ctx.settings._hour_period[out]
    destination = np.where(known, tours.destination, 0)
    minutes = ctx.skims._road[period, 0, tours.origin, destination].astype(np.float64)
    for m in np.unique(tours.mode[tours.mode >= 0]).tolist():
        if terms.KINDS[table.kind[m]] in ("transit", "walk", "bike"):
            at = np.flatnonzero(tours.mode == m)
            minutes[at] = _leg(ctx, m, period[at], tours.origin[at], destination[at], tours.person_index[at])[0]
    minutes = np.where(np.isfinite(minutes), minutes, 0)
    arrive = np.where(known, out + (minutes // 60).astype(np.intp), -1)
    return {"arrive": arrive, "leave": np.where(known, tours.ret_hour, -1)}


def _shares(survey: Survey, found: pd.DataFrame) -> dict[str, dict[str, float]]:
    """The weighted share of each purpose of the out-of-home tours, by anchor purpose"""
    purposes = survey.model.settings.purposes
    anchor = survey._tours.purpose[found.tour]
    table = pd.DataFrame({"anchor": anchor, "purpose": found.purpose, "weight": survey.weights["tours"][found.tour]})
    total = table.groupby(["anchor", "purpose"]).weight.sum()
    shares = total / total.groupby("anchor").transform("sum")
    out: dict[str, dict[str, float]] = {}
    for (r, s), share in shares.items():
        out.setdefault(purposes[r], {})[purposes[s]] = float(share)
    return out


class _Places:
    """The places of a likelihood, and the term of the file that each is a coefficient of"""

    def __init__(self) -> None:
        self.values: dict[str, float | list[float]] = {}
        # The path of its term in the file, and its position there, or the suffix of a power
        self.slots: dict[str, tuple[tuple, int | str]] = {}
        self.terms: dict[tuple, dict] = {}
        self.sizes: dict[str, dict] = {}  # the size weights of each purpose

    def term(self, path: tuple, node: Any, width: int | None = None) -> tuple[dict, list[str]]:
        """The parsed term at `path`, and the place of each of its coefficients"""
        name = ".".join(map(str, path))
        term = _forms.Term(width).parse(node, f"out_of_home.yml: {name}")
        places = _forms.places(name, term)
        for k, (place, coefficient) in enumerate(zip(places, _forms.coefficients(term), strict=True)):
            self.values[place], self.slots[place] = coefficient, (path, k)
        self.terms[path] = term
        return term, places

    def power(self, path: tuple, place: str, power: float) -> None:
        """Add the place of a power of the term at `path`"""
        self.values[place], self.slots[place] = power, (path, place.removeprefix(".".join(map(str, path)) + "."))


def _number_constants(survey: Survey, anchor: int, anchors: list[int], most: int) -> list[float]:
    """The constants of 1 to `most` out-of-home tours that give the survey's shares of the tours of an anchor purpose,
    or of all anchors where it has none, half a tour added to each"""
    tours = survey._tours
    of = (tours.purpose == anchor) & (tours.destination >= 0)
    if not of.any():
        of = np.isin(tours.purpose, anchors) & (tours.destination >= 0)
    made = np.minimum(np.bincount(out_of_home_tours(survey).tour, minlength=len(tours)), most)[of]
    weights = np.bincount(made, survey.weights["tours"][of], most + 1) + 0.5
    return [_six(float(np.log(weight / weights[0]))) for weight in weights[1:]]


def _writer(survey: Survey, places: _Places) -> Callable[[dict, dict], dict]:
    """Put the values of places into the data of `out_of_home.yml`, for `Result.write`

    With them go `anchors`, `max_per_tour`, `mode.allowed` without the modes that `_allowed` leaves out and, where the
    file has none, what the model doesn't load it without: by anchor purpose its purpose weights and number constants,
    the survey's shares. It returns the term that the files must load with at each path that it set.
    """
    purposes = survey.model.settings.purposes
    _, anchors, most = _file(survey)

    def write(raw: dict, values: dict) -> dict:
        raw |= {"anchors": [purposes[r] for r in anchors], "max_per_tour": most}
        raw["mode"] = raw.get("mode") or {}
        listed, allowed = _listed(survey, raw), _allowed(survey, raw)
        if left := sorted(set().union(*listed.values()) - set().union(*allowed.values())):
            logger.warning(
                "out_of_home.yml: mode.allowed: left out %s, with no surveyed out-of-home tour and no constant",
                ", ".join(left),
            )
        raw["mode"]["allowed"] = allowed
        raw["purpose"] = raw.get("purpose") or {}
        found = out_of_home_tours(survey)
        shares = _shares(survey, found)
        # An anchor without surveyed tours takes the purposes of all, but those of its anchor's own, such as business
        other = found[found.purpose != survey._tours.purpose[found.tour]]
        other = other if len(other) else found
        total = pd.Series(survey.weights["tours"][other.tour]).groupby(other.purpose.to_numpy()).sum()
        pooled = {purposes[s]: float(weight / total.sum()) for s, weight in total.items()}
        for r in anchors if shares and "all" not in raw["purpose"] else []:
            own = shares.get(purposes[r], pooled)
            raw["purpose"].setdefault(purposes[r], {name: _six(share) for name, share in own.items()})

        constants = raw["mode"].get("constant") or {}
        for name, value in constants.items():  # one number for every purpose
            if not isinstance(value, dict):
                constants[name] = {"all": value}

        terms_of: dict[tuple, dict] = {}  # the term of each path with all of its values
        out: dict[tuple, dict] = {}  # the terms to put, by path
        shared: dict[tuple, tuple] = {}  # the path under `all` of each path that a value of `all` replaces
        for place, value in values.items():
            stem, i = _element(place)
            keys = stem.split(".")
            by_purpose = _purpose_key("out_of_home", stem)
            targets = [stem]
            if by_purpose is not None and keys[by_purpose] == "all":
                concrete = (".".join([*keys[:by_purpose], p, *keys[by_purpose + 1 :]]) for p in purposes)
                targets = [target for target in concrete if target in places.slots]
            for target in targets:
                path, k = places.slots[target]
                changed = [terms_of.setdefault(path, copy.deepcopy(places.terms[path]))]
                # the whole of a coefficient, or a power, under `all`
                if by_purpose is not None and target != stem and i is None:
                    shared[path] = of_all = (*path[:by_purpose], "all", *path[by_purpose + 1 :])
                    changed.append(out.setdefault(of_all, copy.deepcopy(places.terms[path])))
                for term in changed:
                    if isinstance(k, str):
                        _forms.set_power(term, k, value)
                        continue
                    coefficient = value
                    if i is not None:
                        coefficient = list(_forms.coefficients(term)[k])
                        coefficient[i] = value
                    _forms.set_coefficient(term, k, coefficient)
        removed = []  # the paths of purposes that the entry of `all` replaces
        for path, term in terms_of.items():
            if path in shared and _forms.plain(term) == _forms.plain(out[shared[path]]):
                removed.append(path)
            else:  # its own entry, such as where its power isn't that of `all`
                out[path] = term
        for path in removed:
            node = raw
            for key in path[:-1]:
                node = node.get(key) or {}
            node.pop(path[-1], None)
        for path, term in out.items():
            node = raw
            for key in path[:-1]:
                node[key] = node.get(key) or {}
                node = node[key]
            node[path[-1]] = _forms.plain(term)
        # The model loads no anchor purpose without constants: those of the survey's shares of the numbers of tours
        number = raw["number"] = raw.get("number") or {}
        for r in [r for r in anchors if "constant" not in _merge_purpose(number, purposes[r])]:
            constant = _number_constants(survey, r, anchors, most)
            number[purposes[r]] = (number.get(purposes[r]) or {}) | {"constant": constant}
        # The size weights of a purpose replace those of `stops.yml`, so all of them go with any
        for purpose in {path[1] for path in out if path[2:3] == ("size",)}:
            for name in places.sizes if purpose == "all" else [purpose]:
                entry = raw["destination"].setdefault(name, {})
                shared = (raw["destination"].get("all") or {}).get("size") or {}
                entry["size"] = places.sizes[name] | shared | (entry.get("size") or {})
        return terms_of

    return write


def _logit(
    survey: Survey,
    name: str,
    places: _Places,
    entries: list[tuple[str, int | None, int, str]],
    columns: dict[str, np.ndarray],
    available: np.ndarray,
    choice: np.ndarray,
    weight: np.ndarray,
    ids: dict[str, np.ndarray],
    dropped: dict[str, int],
    sizes: Sequence[tuple[str, int, str]] = (),
    offset: np.ndarray | None = None,
    powered: dict[str, tuple[str, list[str]]] | None = None,
) -> EstimationData:
    """A logit whose utility of alternative j is its offset, the sum of coefficient k of each entry's place times its
    column, and with `sizes` the ln of the sum of their places times their columns

    Parameters
    ----------
    entries : list of (str, int or None, int, str)
        Place, position in the list it holds (None: a number), alternative and column.
    sizes : list of (str, int, str)
        Place, alternative and column of the terms of the size.
    available : np.ndarray
        bool (n, alternatives).
    powered : dict, optional
        `EstimationData._powers`.
    """
    n, alternatives = available.shape
    offset = np.zeros((n, alternatives)) if offset is None else np.where(available, offset, 0.0)

    def number(place: str, k: int | None) -> Any:
        value = places.values[place]
        return value if k is None else value[k]  # ty: ignore[not-subscriptable]

    v = offset.copy()
    for place, k, j, column in entries:
        v[:, j] += number(place, k) * columns[column]
    if sizes:
        size = np.zeros((n, alternatives))
        for place, j, column in sizes:
            size[:, j] += number(place, None) * columns[column]
        v += np.log(np.where(available, size, 1.0))
    v = np.where(available, v, -np.inf)
    top = v.max(axis=1)
    log_probability = v[np.arange(n), choice] - top - np.log(np.exp(v - top[:, None]).sum(axis=1))

    table = ids | {"choice": choice.astype(np.int64), "weight": weight / weight.mean()} | columns
    table |= {f"open.{j}": available[:, j].astype(np.int8) for j in range(alternatives)}
    table |= {f"offset.{j}": offset[:, j] for j in range(alternatives)}

    def loglike(spec: Spec) -> Any:
        from biogeme import models
        from biogeme.expressions import Variable, log

        utilities: dict[int, Any] = {j: Variable(f"offset.{j}") for j in range(alternatives)}
        is_open: dict[int, Any] = {j: Variable(f"open.{j}") for j in range(alternatives)}

        def held(place: str, k: int | None) -> Any:
            value = spec._at(place)
            return value if k is None else value[k]

        for place, k, j, column in entries:
            coefficient = held(place, k)
            if not (isinstance(coefficient, (int, float)) and coefficient == 0):
                utilities[j] = utilities[j] + coefficient * spec._variable(column)
        if sizes:
            for j in range(alternatives):
                size = sum(held(place, None) * Variable(column) for place, of, column in sizes if of == j)
                utilities[j] = utilities[j] + log(size + (1 - is_open[j]))
        return models.loglogit(utilities, is_open, Variable("choice"))

    return EstimationData(
        name=name,
        file="out_of_home",
        model=survey.model,
        table=pd.DataFrame(table),
        log_probability=log_probability,
        dropped={reason: count for reason, count in dropped.items() if count},
        values=places.values,
        loglike=loglike,
        _write=_writer(survey, places),
        _powers=powered or {},
    )


def _keep(reasons: dict[str, np.ndarray]) -> tuple[np.ndarray, dict[str, int]]:
    """The rows without any of the reasons to leave them out, and those of each, the first that applies"""
    keep = np.ones(len(next(iter(reasons.values()))), bool)
    dropped = {}
    for reason, out in reasons.items():
        dropped[reason] = int((keep & out).sum())
        keep &= ~out
    return keep, dropped


def _ids(survey: Survey, rows: np.ndarray) -> dict[str, np.ndarray]:
    tours, population = survey._tours, survey._population
    return {
        "household_id": population.household_id[tours.household_index[rows]],
        "person_id": population.person_id[tours.person_index[rows]],
        "tour_id": tours.tour_id[rows],
    }


def out_of_home_number(survey: Survey) -> EstimationData:
    """The number of out-of-home tours of each tour of an anchor purpose, 0 to `max_per_tour`

    Its places are those of `number` in `out_of_home.yml` by anchor purpose: `.constant`, `.stay_hours`,
    `.by_mode.<mode>` of the modes of the anchor tours, and the file's `.person_columns.<column>` and
    `.zone_columns.<column>`, each a list of one per number of tours, from 1.
    """
    ctx, tours = survey._context(), survey._tours
    raw, anchors, most = _file(survey)
    if not most:
        raise ValueError("out_of_home.yml: max_per_tour: 0 leaves no number of tours to estimate")
    settings, modes = ctx.settings, ctx.settings._mode_table.names
    made = np.bincount(out_of_home_tours(survey).tour, minlength=len(tours))
    clock = _anchor_tours(survey, ctx)
    rows = np.flatnonzero(np.isin(tours.purpose, anchors) & (tours.destination >= 0))
    arrive, leave = clock["arrive"][rows], clock["leave"][rows]
    keep, dropped = _keep({"no hours": (arrive < 0) | (leave < 0), "stay shorter than one hour": leave - arrive < 1})
    rows, stay = rows[keep], (leave - arrive)[keep].astype(np.float64)
    dropped["out-of-home tours above max_per_tour"] = int(np.maximum(made[rows] - most, 0).sum())

    person, zone = tours.person_index[rows], tours.destination[rows]
    measures.prepare(ctx, False)
    places, columns, entries, powered = _Places(), {}, [], {}

    def add(path: tuple, node: Any, x: np.ndarray, of_purpose: np.ndarray) -> None:
        term, names = places.term(path, node, most)
        for place, basis in zip(names, _forms.basis(term, x[of_purpose]), strict=True):
            columns[place] = np.zeros(len(rows))
            columns[place][of_purpose] = basis
            entries.extend((place, k, k + 1, place) for k in range(most))
        stem = ".".join(map(str, path))
        for place, (power_place, power, shifted) in power_columns(stem, term, x[of_purpose]).items():
            places.power(path, power_place, power)
            columns[f"shift.{place}"] = np.ones(len(rows))
            columns[f"shift.{place}"][of_purpose] = shifted
            powered[place] = (power_place, [f"shift.{place}"])

    for r in np.unique(tours.purpose[rows]).tolist():
        purpose = settings.purposes[r]
        entry = _merge_purpose(raw.get("number") or {}, purpose)
        of = tours.purpose[rows] == r
        stem = ("number", purpose)
        add((*stem, "constant"), entry.get("constant"), np.ones(len(rows)), of)
        add((*stem, "stay_hours"), entry.get("stay_hours"), stay, of)
        by_mode = entry.get("by_mode") or {}
        for m in np.unique(tours.mode[rows[of]]).tolist():
            if m >= 0:
                add((*stem, "by_mode", modes[m]), by_mode.get(modes[m]), (tours.mode[rows] == m).astype(float), of)
        for column, node in (entry.get("person_columns") or {}).items():
            add((*stem, "person_columns", column), node, ctx.population.column(column, person), of)
        for column, node in (entry.get("zone_columns") or {}).items():
            add((*stem, "zone_columns", column), node, measures.zone_column(ctx, column)[zone], of)

    available = np.ones((len(rows), most + 1), bool)
    weight = survey.weights["tours"][rows]
    return _logit(
        survey,
        "out_of_home_number",
        places,
        entries,
        columns,
        available,
        np.minimum(made[rows], most),
        weight,
        _ids(survey, rows),
        dropped,
        powered=powered,
    )


def out_of_home_purposes(survey: Survey) -> Result:
    """The weights of the purposes of out-of-home tours by anchor purpose, `purpose` of `out_of_home.yml`: the
    survey's shares

    They need no estimation: the result has the shares and their standard errors, and `write` writes them.
    """
    found, settings = out_of_home_tours(survey), survey.model.settings
    anchor = survey._tours.purpose[found.tour]
    weight = survey.weights["tours"][found.tour]
    places = _Places()
    rows, log_probability = [], np.zeros(len(found))
    for name, shares in _shares(survey, found).items():
        of = anchor == settings.purposes.index(name)
        for purpose, share in shares.items():
            chose = (found.purpose == settings.purposes.index(purpose)).to_numpy()
            error = np.sqrt(np.sum((weight[of] * (chose[of] - share)) ** 2)) / weight[of].sum()
            _, names = places.term(("purpose", name, purpose), share)
            rows.append((names[0], share, error, share / error if error else np.inf))
            log_probability[of & chose] = np.log(share)
    write = _writer(survey, places)

    def replace(raw: dict, values: dict) -> dict:  # without the weights that an anchor purpose had
        for name in {"all", *(place.split(".")[1] for place in values)}:
            (raw.get("purpose") or {}).pop(name, None)
        return write(raw, values)

    data = EstimationData(
        name="out_of_home_purposes",
        file="out_of_home",
        model=survey.model,
        table=pd.DataFrame(_ids(survey, found.tour.to_numpy()) | {"choice": found.purpose, "weight": weight}),
        log_probability=log_probability,
        dropped={},
        values=places.values,
        loglike=lambda spec: None,
        _write=replace,
    )
    estimates = pd.DataFrame(rows, columns=["name", "value", "robust_std_err", "robust_t_stat"]).set_index("name")
    values = {place: _six(float(value)) for place, value in estimates.value.items()}
    loglike = float(weight @ log_probability)
    return Result(estimates, values, loglike, loglike, len(found), True, None, data)


def out_of_home_destination(survey: Survey, *, alternatives: int | None = None) -> EstimationData:
    """The destinations of the out-of-home tours, chosen from the anchor

    Its places are those of `destination` in `out_of_home.yml` by out-of-home purpose: `.distance`, a place per
    coefficient of its form, of the road km from the anchor, `.same_zone` and `.size.<column>`, whose weights are those
    of `stops.yml` where the file gives none. As in the model, the anchor zone isn't available to a tour of its anchor
    tour's purpose.

    Parameters
    ----------
    survey : Survey
        With trips.
    alternatives : int, optional
        As in `tour_destination`.
    """
    ctx, tours, found = survey._context(), survey._tours, out_of_home_tours(survey)
    raw, settings, landuse = _file(survey)[0], ctx.settings, ctx.landuse
    road = ctx.skims._road[settings._reference_index, terms.ROAD_FIELDS.index("distance")].astype(np.float64)
    anchor = tours.destination[found.tour].astype(np.intp)
    chosen, purpose = found.destination.to_numpy(), found.purpose.to_numpy()

    present = np.unique(purpose[chosen >= 0]).tolist()
    entry, n_zones = {}, len(landuse.zone_ids)
    size, const = np.zeros((len(settings.purposes), n_zones)), np.zeros((len(settings.purposes), n_zones))
    for r in present:
        name = settings.purposes[r]
        entry[r] = _merge_purpose(raw.get("destination") or {}, name)
        entry[r]["size"] = entry[r].get("size") or ctx.coefficients.stops["location"]["size"].get(name)
        if not entry[r]["size"]:
            raise ValueError(f"out_of_home.yml: destination.{name}.size: stops.yml has none, so give it here")
        size[r] = landuse.size(entry[r]["size"])
        const[r] = zone_constants(landuse, ctx.coefficients.tour_destination.get(name))

    known = chosen >= 0
    open_chosen = np.zeros(len(found), bool)
    open_chosen[known] = (size[purpose[known], chosen[known]] > 0) & np.isfinite(road[anchor[known], chosen[known]])
    keep, dropped = _keep({"no destination": ~known, "zone unavailable": ~open_chosen})
    anchor, chosen, purpose = anchor[keep], chosen[keep], purpose[keep]
    rows = found.tour.to_numpy()[keep]
    n = len(rows)
    own = purpose == tours.purpose[rows]  # of the anchor's purpose, which can't go to the anchor zone

    if alternatives is None:
        zones = np.tile(np.arange(n_zones), (n, 1))
        choice, correction = chosen, np.zeros((n, n_zones))
        available = (size[purpose] > 0) & np.isfinite(road[anchor])
        available[own, anchor[own]] = False
    else:
        zones = np.repeat(chosen[:, None], alternatives + 1, axis=1)
        choice, correction = np.zeros(n, np.int64), np.zeros((n, alternatives + 1))
        available = np.zeros((n, alternatives + 1), bool)
        km = np.where(np.isfinite(road), road, 0)
        for i, (a, r) in enumerate(zip(anchor.tolist(), purpose.tolist(), strict=True)):
            is_open = (size[r] > 0) & np.isfinite(road[a])
            is_open[a] &= not own[i]
            v = np.log(np.where(is_open, size[r], 1)) + const[r]
            v += _forms.evaluate(_forms.Term().parse(entry[r].get("distance"), "distance"), km[a])
            v[a] += entry[r].get("same_zone", 0.0)
            v = np.where(is_open, v, -np.inf)
            probability = np.exp(v - v.max())
            probability /= probability.sum()
            generator = np.random.default_rng([settings.seed, i])
            counts = np.bincount(generator.choice(n_zones, alternatives, p=probability), minlength=n_zones)
            counts[chosen[i]] += 1
            others = np.flatnonzero(counts)
            here = np.concatenate([[chosen[i]], others[others != chosen[i]]])
            zones[i, : len(here)] = here
            available[i, : len(here)] = True
            correction[i, : len(here)] = np.log(counts[here]) - np.log(probability[here])

    width = zones.shape[1]
    km = road[anchor[:, None], zones]
    km = np.where(np.isfinite(km), km, 0)
    places, columns, entries, sizes = _Places(), {}, [], []
    powered = {}

    def add(place: str, values: np.ndarray, k: int | None = None) -> None:
        for j in range(width):
            column = f"{place}.{j}"
            columns[column] = values[:, j]
            entries.append((place, k, j, column))

    for r in np.unique(purpose).tolist():
        name = settings.purposes[r]
        of = (purpose == r)[:, None]
        path = ("destination", name, "distance")
        term, names = places.term(path, entry[r].get("distance"))
        for place, basis in zip(names, _forms.basis(term, km), strict=True):
            add(place, np.where(of, basis, 0))
        for place, (power_place, power, shifted) in power_columns(".".join(path), term, km).items():
            places.power(path, power_place, power)
            for j in range(width):
                columns[f"shift.{place}.{j}"] = np.where(of, shifted, 1)[:, j]
                powered[f"{place}.{j}"] = (power_place, [f"shift.{place}.{j}"])
        _, names = places.term(("destination", name, "same_zone"), entry[r].get("same_zone"))
        add(names[0], (of & (zones == anchor[:, None])).astype(np.float64))
        places.sizes[name] = entry[r]["size"]
        for column, weight in entry[r]["size"].items():
            _, names = places.term(("destination", name, "size", column), weight)
            values = np.where(of, landuse.column(column)[zones], 0)
            for j in range(width):
                columns[f"{names[0]}.{j}"] = values[:, j]
                sizes.append((names[0], j, f"{names[0]}.{j}"))

    return _logit(
        survey,
        "out_of_home_destination",
        places,
        entries,
        columns,
        available,
        choice,
        survey.weights["tours"][rows],
        _ids(survey, rows),
        dropped,
        sizes=sizes,
        offset=const[purpose[:, None], zones] + correction,
        powered=powered,
    )


def out_of_home_departure(survey: Survey) -> EstimationData:
    """The hour of leaving the anchor and the whole hours away of the out-of-home tours, chosen together among those
    that fit in the stay

    The stay is from the hour after the anchor tour arrives to its hour of return, and as in the model, each out-of-home
    tour of an anchor tour leaves once the one before it is back, at most 3 hours after it left. Its places are, by
    anchor purpose, `departure.<purpose>.<clock hour>` and `duration.<purpose>`, the list of constants of 0 to 3 or
    more hours.
    """
    ctx, tours, found = survey._context(), survey._tours, out_of_home_tours(survey)
    raw, settings = _file(survey)[0], ctx.settings
    clock = _anchor_tours(survey, ctx)
    anchor = found.tour.to_numpy()
    arrive, leave = clock["arrive"][anchor], clock["leave"][anchor]
    out, ret = found.out_hour.to_numpy(), found.ret_hour.to_numpy()
    hours = np.minimum(ret - out, DURATIONS - 1)
    keep, dropped = _keep(
        {
            "no hours": (out < 0) | (ret < out) | (arrive < 0) | (leave < 0),
            "outside the stay window": (out <= arrive) | (ret > leave),
        }
    )
    rows, arrive, leave, out, ret, hours = (v[keep] for v in (anchor, arrive, leave, out, ret, hours))

    hour, duration = (v.ravel() for v in np.meshgrid(np.arange(terms.HOURS), np.arange(DURATIONS), indexing="ij"))
    open_pairs = (hour > arrive[:, None]) & (hour + duration <= leave[:, None])
    again = np.flatnonzero(rows[1:] == rows[:-1]) + 1  # in travel order within an anchor tour
    back = np.minimum(ret, out + DURATIONS - 1)
    open_pairs[again] &= hour >= back[again - 1, None]
    chosen = out * DURATIONS + hours
    fits = open_pairs[np.arange(len(rows)), chosen]  # not where it leaves before the earlier one is back
    dropped["hours that an earlier out-of-home tour takes"] = int((~fits).sum())
    rows, open_pairs, chosen = rows[fits], open_pairs[fits], chosen[fits]
    used = np.flatnonzero(open_pairs.any(axis=0))
    hour, duration, available = hour[used], duration[used], open_pairs[:, used]
    choice = np.searchsorted(used, chosen)

    places, columns, entries = _Places(), {}, []
    for r in np.unique(tours.purpose[rows]).tolist():
        name = settings.purposes[r]
        column = f"is.{name}"
        columns[column] = (tours.purpose[rows] == r).astype(np.int8)
        departure = _merge_purpose(raw.get("departure") or {}, name)
        for h in np.unique(hour).tolist():
            at = (settings.day_start + h) % terms.HOURS
            _, names = places.term(("departure", name, at), departure.get(at))
            entries += [(names[0], None, j, column) for j in np.flatnonzero(hour == h).tolist()]
        section = raw.get("duration") or {}
        _, names = places.term(("duration", name), section.get(name, section.get("all")), DURATIONS)
        entries += [(names[0], d, j, column) for j, d in enumerate(duration.tolist())]

    return _logit(
        survey,
        "out_of_home_departure",
        places,
        entries,
        columns,
        available,
        choice,
        survey.weights["tours"][rows],
        _ids(survey, rows),
        dropped,
    )


def _listed(survey: Survey, raw: dict) -> dict[str, list[str]]:
    """`mode.allowed` of the file, or else: car and walk from a car driven, and walk, bike, transit and car passenger
    from the other modes"""
    if allowed := (raw.get("mode") or {}).get("allowed"):
        return allowed
    table = survey.model.settings._mode_table
    kinds = [terms.KINDS[kind] for kind in table.kind]

    def of(*wanted: str) -> list[str]:
        return [name for name, kind in zip(table.names, kinds, strict=True) if kind in wanted]

    drivers = {name: [name, *of("walk")] for name in of("car_driver")}
    return drivers | {"other": of("walk", "bike", "transit", "car_passenger")}


def _is_listed(survey: Survey, lists: dict, found: pd.DataFrame) -> np.ndarray:
    """Whether the list of its anchor tour's mode holds the mode of each out-of-home tour of `found`"""
    names = survey.model.settings._mode_table.names
    anchor = survey._tours.mode[found.tour]
    own = [lists.get(names[a] if a >= 0 else "other", lists.get("other", [])) for a in anchor]
    return np.array([m >= 0 and names[m] in of for m, of in zip(found["mode"], own, strict=True)], bool)


def _allowed(survey: Survey, raw: dict) -> dict[str, list[str]]:
    """`_listed` without the modes that no surveyed out-of-home tour takes and that have no constant in the file, which
    would be as attractive as the reference"""
    lists, found = _listed(survey, raw), out_of_home_tours(survey)
    names = survey.model.settings._mode_table.names
    taken = {names[m] for m in found["mode"][_is_listed(survey, lists, found)]}
    given = (raw.get("mode") or {}).get("constant") or {}
    left = set(names) - taken - set(given)  # unknown names stay, to be refused
    return {key: [name for name in own if name not in left] for key, own in lists.items()}


def _allowed_rows(survey: Survey, allowed: dict, anchor: np.ndarray) -> tuple[list[int], np.ndarray]:
    """The out-of-home modes, by row, and whether the anchor tour of mode `anchor[i]` allows each"""
    names = survey.model.settings._mode_table.names
    found = {name for of_anchor in allowed.values() for name in of_anchor}
    if unknown := found - set(names):
        raise ValueError(f"out_of_home.yml: mode.allowed: unknown mode {sorted(unknown)[0]!r}")
    modes = [m for m, name in enumerate(names) if name in found]
    of_anchor = [allowed.get(name, allowed.get("other", [])) for name in names] + [allowed.get("other", [])]
    by_row = np.array([[names[m] in own for m in modes] for own in of_anchor])
    return modes, by_row[anchor]  # -1, an unknown anchor mode, takes the last row, that of `other`


def out_of_home_mode(survey: Survey) -> EstimationData:
    """The mode of the out-of-home tours, among those that the anchor tour's mode allows

    A mode of `mode.allowed` with no surveyed out-of-home tour and no constant in the file is left out, and `write`
    leaves it out of the file's lists.

    Its places are `mode.constant.<mode>.<purpose>`, by out-of-home purpose, `mode.time`, per minute of the mode's time
    on both legs in the period of leaving (transit: in vehicle, waiting and walking), and `mode.cost`, per unit of money
    on both legs: operating cost and tolls (a passenger's `passenger_cost_share` of them), fares, and for a car driver,
    of driving age in a household with a car, the `parking_share` of the destination's parking.
    """
    ctx, tours, found = survey._context(), survey._tours, out_of_home_tours(survey)
    raw, settings, table = _file(survey)[0], ctx.settings, ctx.settings._mode_table
    anchor = found.tour.to_numpy()
    allowed = _allowed(survey, raw)
    modes, is_allowed = _allowed_rows(survey, allowed, tours.mode[anchor])
    for m in modes:
        if terms.KINDS[table.kind[m]] in ("park_and_ride", "kiss_and_ride", "bike_and_ride"):
            raise ValueError(f"out_of_home.yml: mode.allowed: {table.names[m]} has station access")

    chosen, destination = found["mode"].to_numpy(), found.destination.to_numpy()
    out, ret = found.out_hour.to_numpy(), found.ret_hour.to_numpy()
    known = (destination >= 0) & (out >= 0) & (ret >= out)
    period = settings._hour_period[np.where(known, out, 0)]
    purpose, person = found.purpose.to_numpy(), tours.person_index[anchor]
    origin, destination = tours.destination[anchor].astype(np.intp), np.where(known, destination, 0)
    household = tours.household_index[anchor]
    drives = (ctx.segment[household] > 0) & (ctx.population.age[person] >= settings.driving_age)

    minutes, money = np.zeros((len(found), len(modes))), np.zeros((len(found), len(modes)))
    available = is_allowed.copy()
    parked = ctx.landuse.column(settings.parking_cost_column)[destination]
    if (priced := parking.zones(ctx)) is not None:
        rate, cap = (values[destination] for values in priced)
        parked = parked + np.minimum(rate * np.clip(ret - out, 1, DURATIONS - 1), cap)
    mode_terms = ctx.coefficients.departure_mode.mode_terms[purpose]
    for j, m in enumerate(modes):
        for ends in ((origin, destination), (destination, origin)):
            time, paid = _leg(ctx, m, period, *ends, person)
            minutes[:, j] += time
            money[:, j] += paid
        kind = terms.KINDS[table.kind[m]]
        if kind == "car_passenger":
            money[:, j] *= mode_terms[:, terms.MODE_TERMS.index("passenger_cost_share")]
        elif kind == "car_driver":
            money[:, j] += mode_terms[:, terms.MODE_TERMS.index("parking_share")] * parked
            available[:, j] &= drives
    available &= np.isfinite(minutes) & np.isfinite(money)
    minutes, money = np.where(available, minutes, 0), np.where(available, money, 0)

    picked = np.where(np.isin(chosen, modes), np.searchsorted(modes, chosen), -1)
    is_open = (picked >= 0) & available[np.arange(len(found)), picked]
    keep, dropped = _keep(
        {
            "no mode": chosen < 0,
            "no destination or hours": ~known,
            "a mode that isn't available": ~is_open,
        }
    )
    rows, choice, purpose = anchor[keep], picked[keep], purpose[keep]
    available, minutes, money = available[keep], minutes[keep], money[keep]

    places, columns, entries = _Places(), {}, []
    section = raw.get("mode") or {}
    _, time_place = places.term(("mode", "time"), section.get("time"))
    _, cost_place = places.term(("mode", "cost"), section.get("cost"))
    for j, m in enumerate(modes):
        name = table.names[m]
        columns |= {f"time.{j}": minutes[:, j], f"cost.{j}": money[:, j]}
        entries += [(time_place[0], None, j, f"time.{j}"), (cost_place[0], None, j, f"cost.{j}")]
        constant = (section.get("constant") or {}).get(name, 0.0)
        for r in np.unique(purpose).tolist():
            of = settings.purposes[r]
            own = constant.get(of, constant.get("all", 0.0)) if isinstance(constant, dict) else constant
            _, names = places.term(("mode", "constant", name, of), own)
            columns[f"is.{of}"] = (purpose == r).astype(np.int8)
            entries.append((names[0], None, j, f"is.{of}"))

    return _logit(
        survey,
        "out_of_home_mode",
        places,
        entries,
        columns,
        available,
        choice,
        survey.weights["tours"][rows],
        _ids(survey, rows),
        dropped,
    )


def out_of_home_targets(survey: Survey) -> dict[str, dict]:
    """The survey's values of the calibration measures of out-of-home tours, as `calibration_targets.yml` gives them

    `out_of_home_rates`, the mean out-of-home tours, at most `max_per_tour`, of the tours of each anchor purpose with a
    destination; `out_of_home_purposes`, the shares of their purposes by anchor purpose; `out_of_home_mode_shares` of
    those of an allowed mode; `out_of_home_distances`, the mean road km from the anchor in the reference period; and
    `out_of_home_hours`, the shares of the clock hours of leaving by anchor purpose.
    """
    ctx, tours, found = survey._context(), survey._tours, out_of_home_tours(survey)
    raw, anchors, most = _file(survey)
    settings, modes = ctx.settings, ctx.settings._mode_table.names
    weight = survey.weights["tours"]
    made = np.minimum(np.bincount(found.tour, minlength=len(tours)), most)
    anchor = found.tour.to_numpy()

    def shares(values: np.ndarray, rows: np.ndarray, name: Callable[[int], Any]) -> dict:
        """The weighted share of each value of the out-of-home tours `rows`"""
        total = weight[anchor[rows]].sum()
        return {
            name(value): _six(float(weight[anchor[rows]][values[rows] == value].sum() / total))
            for value in np.unique(values[rows]).tolist()
        }

    rates, hours = {}, {}
    for r in anchors:
        name = settings.purposes[r]
        of = (tours.purpose == r) & (tours.destination >= 0)
        own = np.flatnonzero(tours.purpose[anchor] == r)
        if of.any() and made[of].any():
            rates[name] = _six(float(np.average(made[of], weights=weight[of])))
        if (timed := own[found.out_hour.to_numpy()[own] >= 0]).size:
            clock = (found.out_hour.to_numpy() + settings.day_start) % terms.HOURS
            hours[name] = shares(clock, timed, int)

    mode = found["mode"].to_numpy()
    allowed = _is_listed(survey, _allowed(survey, raw), found)
    mode_shares = shares(mode, np.flatnonzero(allowed), modes.__getitem__) if allowed.any() else {}

    road = ctx.skims._road[settings._reference_index, terms.ROAD_FIELDS.index("distance")]
    destination = found.destination.to_numpy()
    km = road[tours.destination[anchor], destination].astype(np.float64)
    near = (destination >= 0) & np.isfinite(km)
    distances = {"all": _six(float(np.average(km[near], weights=weight[anchor[near]])))} if near.any() else {}

    targets = {
        "out_of_home_rates": rates,
        "out_of_home_purposes": {
            anchor_name: {purpose: _six(share) for purpose, share in own.items()}
            for anchor_name, own in _shares(survey, found).items()
        },
        "out_of_home_mode_shares": {"all": mode_shares} if mode_shares else {},
        "out_of_home_distances": distances,
        "out_of_home_hours": hours,
    }
    return {measure: section for measure, section in targets.items() if section}
