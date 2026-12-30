"""Views of a demand model's parameters, of a model or read from its files: diagrams as Mermaid flowcharts, curves as
DataFrames."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from simpletour import _forms
from simpletour import _terms as terms
from simpletour._data.centroids import read_centroids
from simpletour._data.landuse import LandUse
from simpletour._data.settings import Coefficients, Settings, load_coefficients, load_settings
from simpletour._steps.common import money_slope

if TYPE_CHECKING:
    from simpletour._model import DemandModel

# The departure-time and mode terms that are per minute, which `values_of_time` puts over the cost term
TIME_TERMS = (
    "car_time",
    "car_passenger_time",
    "transit_ivt",
    "transit_wait",
    "transit_walk",
    "walk_time",
    "bike_time",
    "access_car_time",
)


class Mermaid(str):
    """Mermaid text, which Jupyter shows as the diagram"""

    __slots__ = ()

    def _repr_markdown_(self) -> str:
        return f"```mermaid\n{self}\n```"


def _read(model: DemandModel | str | Path, population: bool = False) -> tuple[Settings, LandUse, Coefficients]:
    """The settings, land use and coefficients of a model, or of its settings file; with `population`, the file's
    population columns are checked too"""
    if not isinstance(model, str | Path):
        ctx = model._context
        return ctx.settings, ctx.landuse, ctx.coefficients
    settings = load_settings(model)
    landuse = LandUse.read(settings.landuse_sources)
    return settings, landuse, load_coefficients(settings, landuse, population)


def _purpose(settings: Settings, purpose: str) -> int:
    if purpose not in settings.purposes:
        raise ValueError(f"unknown purpose {purpose!r}; the settings have {', '.join(settings.purposes)}")
    return settings.purposes.index(purpose)


def choice_tree(model: DemandModel | str | Path, purpose: str) -> Mermaid:
    """The nested logit tree of departure time and mode of one purpose, as a Mermaid flowchart

    Of a model's current coefficients, or of those of its files. The tree is the one that the
    settings declare, of any depth: under the root and under each nest are its modes, in the order of `modes`, then its
    nests with their scales (`nest_scale`), in the order of `nests`. Under each mode are its period pairs and hour pairs
    with the time scale (`time_scale`); a station-access mode ends in its candidate lots or drop-off points with the lot
    scale (`lot_scale`). A nest with scale 1 adds no correlation between its children.

    Parameters
    ----------
    model : DemandModel, str or Path
        A model, or its settings file, which this reads with the land use and coefficient files.
    purpose : str
        A tour purpose of the settings.

    Returns
    -------
    Mermaid
        The flowchart's text: a `str` that Jupyter draws, and that Quarto, GitHub and many editors draw in a `mermaid`
        code block.
    """
    settings, _, coefficients = _read(model)
    r = _purpose(settings, purpose)
    scales = coefficients.departure_mode
    table = settings._mode_table
    hours = len(settings._hour_period)
    time = f"{len(settings._pairs)} period pairs, {hours * (hours + 1) // 2} hour pairs"
    time += f"<br/>time scale {scales.time_scale[r]:g}"
    lines = ["flowchart TD", f'  root(("{purpose} tours"))']

    # Node ids m<mode> and n<nest>: a mode and a nest may share a name, which may be a word of Mermaid's
    def children(nest: int, node: str) -> None:
        for m in np.flatnonzero(table.nest == nest):
            lines.append(f'  {node} --> m{m}["{table.names[m]}"] --> m{m}_time["{time}"]')
            if table.candidates[m]:
                lots = "drop-off points a leg" if terms.KINDS[table.kind[m]] == "kiss_and_ride" else "candidate lots"
                label = f"{table.candidates[m]} {lots}<br/>lot scale {scales.lot_scale[r]:g}"
                lines.append(f'  m{m}_time --> m{m}_lots{{{{"{label}"}}}}')
        for n in np.flatnonzero(table.nest_parent == nest).tolist():
            scale = scales.nest_scale[r, n]
            lines.append(f'  {node} --> n{n}["{table.nests[n]} nest<br/>scale {scale:g}"]')
            children(n, f"n{n}")

    children(-1, "root")
    return Mermaid("\n".join(lines))


def model_diagram(model: DemandModel | str | Path, *, links: Mapping[str, str] | None = None) -> Mermaid:
    """The steps of a demand model, in the order they run, and the files that feed them, as a Mermaid flowchart

    Of a model's current coefficients, or of those of its files, without the population. Each node is named after the
    file or step it stands for: the inputs `settings`, `landuse`, `households`, `persons`, `centroids` (when the model
    has a centroids table) and `skims`; the steps `logsums`, `work_location`, `school_location`, `car_ownership`,
    `tour_frequency`, `tour_destination`, `departure_mode`, `stops`, `out_of_home` (where the model has it) and
    `trips`; and `assignment`, the assignment and skimming of the code around the model, whose congested skims feed the
    next iteration. The steps are grouped into the long-term and short-term decisions.

    Parameters
    ----------
    model : DemandModel, str or Path
        A model, or its settings file, which this reads with the land use and coefficient files.
    links : mapping of str to str, optional
        URLs by node name. Each of these nodes becomes a link, so a page can make the diagram a map of its pages; a link
        to `centroids` or `out_of_home` in a model without them is left out.

    Returns
    -------
    Mermaid
        The flowchart's text, as [](`~simpletour.choice_tree`) gives it.
    """
    settings, landuse, coefficients = _read(model)
    table = settings._mode_table

    def names(values: Sequence[str]) -> str:
        return ", ".join(value.replace("_", " ") for value in values)

    inputs = {
        "settings": f"Settings<br/>{len(settings.purposes)} purposes, {len(settings._mode_table.names)} modes, "
        f"{len(settings.periods)} periods",
        "landuse": f"Land use<br/>{len(landuse.zone_ids)} zones",
        "households": "Households",
        "persons": "Persons",
    }
    if settings.centroids_path is not None:
        centroid_ids, stations = read_centroids(settings.centroids_path, landuse.zone_ids, table, settings.file)
        others = len(centroid_ids) - len(landuse.zone_ids)
        served = ", ".join(f"{serves.sum()} {names([mode])}" for mode, serves in stations.serves.items())
        inputs["centroids"] = f"Centroids<br/>{others} besides the zones" + (f"<br/>{served}" if served else "")
    steps = {
        "logsums": "Destination logsums<br/>departure_mode.yml",
        "work_location": "Work from home and work zone<br/>work_location.yml",
        "school_location": f"School zone<br/>{names(settings.school_levels)}<br/>school_location.yml",
        "car_ownership": "Car ownership<br/>0, 1, 2, 3+ cars<br/>car_ownership.yml",
        "tour_frequency": f"Tour frequency<br/>up to {settings._max_tours.max()} tours a purpose"
        "<br/>tour_frequency.yml",
        "tour_destination": f"Tour destination<br/>{names(list(coefficients.tour_destination))}"
        "<br/>tour_destination.yml",
        "departure_mode": f"Departure time and mode<br/>{len(settings._mode_table.names)} modes, "
        f"{len(settings._pairs)} period pairs<br/>departure_mode.yml",
        "stops": "Stops<br/>number, purpose and zone<br/>stops.yml",
    }
    if coefficients.out_of_home:
        anchors = names(coefficients.out_of_home["anchors"])
        steps["out_of_home"] = f"Out-of-home tours<br/>from {anchors}<br/>out_of_home.yml"
    unknown = set(links or {}) - {*inputs, *steps, "skims", "trips", "assignment", "centroids", "out_of_home"}
    if unknown:
        raise ValueError(f"no nodes named {', '.join(sorted(unknown))}")

    groups = table.transit_groups
    transit = "transit" if len(groups) == 1 else f"transit ({names(groups)})"
    skims = f"road, {transit}, walk and bike" if (table.transit >= 0).any() else "road, walk and bike"
    lines = ["flowchart TD", '  subgraph inputs["Inputs"]', "    direction TB"]
    lines += [f'    {name}[("{label}")]' for name, label in inputs.items()]
    lines += ["  end", f'  skims[("Skims<br/>{skims}")]', f'  inputs --> logsums["{steps["logsums"]}"]']
    lines += ["  skims --> logsums", "  logsums --> long", '  subgraph long["Long term"]', "    direction LR"]
    lines += [f'    {name}["{steps[name]}"] --> car_ownership' for name in ("work_location", "school_location")]
    lines += [f'    car_ownership["{steps["car_ownership"]}"]', "  end", "  long --> daily"]
    lines += ['  subgraph daily["Short term: daily, per person"]', "    direction LR"]
    chain = ("tour_frequency", "tour_destination", "departure_mode", "stops", "out_of_home")
    chain = [name for name in chain if name in steps]
    lines += ["    " + " --> ".join(f'{name}["{steps[name]}"]' for name in chain), "  end"]
    lines += [f'  daily --> trips["Trips and demand matrices<br/>{len(settings.periods)} periods"]']
    lines += ['  trips -.-> assignment["Assignment and skimming<br/>around the model"]']
    lines += ['  skims -. "congested, next iteration" .- assignment']  # a line, not an arrow: no cycle in the layout
    drawn = {*inputs, *steps, "skims", "trips", "assignment"}
    lines += [f'  click {name} href "{url}"' for name, url in (links or {}).items() if name in drawn]
    return Mermaid("\n".join(lines))


def departure_terms(
    model: DemandModel | str | Path,
    purpose: str,
    person_type: str | None = None,
    *,
    mode: str | None = None,
    segment: int | None = None,
) -> pd.DataFrame:
    """The hourly departure terms of a purpose, combined for every pair of outbound and return hours

    Of a model's current coefficients, or of those of its files, without the population. For outbound hour $h_1$ and
    return hour $h_2 \\ge h_1$ the value is `out_hour[h1] + ret_hour[h2] + duration[h2 - h1]` of `departure_mode.yml`,
    with the shifts of a person type's departure table (`person_type_departure`), of a mode's
    (`mode_departure`) and of a segment's (`segment_departure`) when one is given; it is NaN where $h_2 < h_1$.

    Parameters
    ----------
    model : DemandModel, str or Path
        A model, or its settings file, which this reads with the land use and coefficient files.
    purpose : str
        A tour purpose of the settings.
    person_type : str, optional
        A person type of the settings, whose departure shifts are added.
    mode : str, optional
        A mode of the settings, whose departure shifts are added.
    segment : int, optional
        A segment with rows in the table of `segment_departure`, a value of its `by`, whose departure shifts are added.

    Returns
    -------
    pandas.DataFrame
        By outbound hour (index) and return hour (columns), both clock hours from the settings' `day_start`.
    """
    settings, surface, _ = _surface(model, purpose, person_type, mode, segment)
    return _by_hours(settings, surface)


def departure_shares(
    model: DemandModel | str | Path,
    purpose: str,
    person_type: str | None = None,
    *,
    mode: str | None = None,
    segment: int | None = None,
) -> pd.DataFrame:
    """The shares of tours by pair of outbound and return hours that the departure terms of a purpose alone give

    As though travel times and costs were the same all day: proportional to $\\exp(X_{h_1 h_2} / \\tau)$ of the terms
    $X$ of [](`~simpletour.departure_terms`) and the purpose's time scale $\\tau$, and summing to 1.

    Parameters
    ----------
    model : DemandModel, str or Path
        A model, or its settings file, which this reads with the land use and coefficient files.
    purpose : str
        A tour purpose of the settings.
    person_type : str, optional
        A person type of the settings, whose departure shifts are added.
    mode : str, optional
        A mode of the settings, whose departure shifts are added.
    segment : int, optional
        A segment with rows in the table of `segment_departure`, a value of its `by`, whose departure shifts are added.

    Returns
    -------
    pandas.DataFrame
        By outbound hour (index) and return hour (columns), both clock hours from the settings' `day_start`.
    """
    settings, surface, time_scale = _surface(model, purpose, person_type, mode, segment)
    weight = np.exp((surface - np.nanmax(surface)) / time_scale)
    return _by_hours(settings, weight / np.nansum(weight))


def _surface(
    model: DemandModel | str | Path, purpose: str, person_type: str | None, mode: str | None, segment: int | None
) -> tuple[Settings, np.ndarray, float]:
    """The departure terms of a purpose by outbound and return hour from day_start, and its time scale"""
    settings, _, coefficients = _read(model)
    r = _purpose(settings, purpose)
    d = coefficients.departure_mode
    if person_type is None:
        out, ret, duration = d.out_hour[r], d.ret_hour[r], d.duration[r]
    elif person_type in settings.person_types:
        t = settings.person_types.index(person_type)
        out, ret, duration = d.out_hour_pt[r, t], d.ret_hour_pt[r, t], d.duration_pt[r, t]
    else:
        raise ValueError(f"unknown person type {person_type!r}; the settings have {', '.join(settings.person_types)}")
    if mode is not None:
        modes = settings._mode_table.names
        if mode not in modes:
            raise ValueError(f"unknown mode {mode!r}; the settings have {', '.join(modes)}")
        m = modes.index(mode)
        out, ret, duration = out + d.out_hour_mode[r, m], ret + d.ret_hour_mode[r, m], duration + d.duration_mode[r, m]
    if segment is not None:
        if segment not in d.segment_values:
            raise ValueError(f"unknown segment {segment!r}; segment_departure has {list(d.segment_values)}")
        s = d.segment_values.index(segment) + 1  # row 0: no shift
        out, ret, duration = out + d.out_hour_seg[r, s], ret + d.ret_hour_seg[r, s], duration + d.duration_seg[r, s]
    hour = np.arange(terms.HOURS)
    away = hour[None, :] - hour[:, None]
    surface = np.where(away >= 0, out[:, None] + ret[None, :] + duration[np.maximum(away, 0)], np.nan)
    return settings, surface, d.time_scale[r]


def _by_hours(settings: Settings, surface: np.ndarray) -> pd.DataFrame:
    clock = [f"{(settings.day_start + h) % 24:02d}:00" for h in range(terms.HOURS)]
    return pd.DataFrame(surface, pd.Index(clock, name="outbound hour"), pd.Index(clock, name="return hour"))


def values_of_time(
    model: DemandModel | str | Path,
    *,
    cost: float | Sequence[float] | np.ndarray | None = None,
    distance: float | Sequence[float] | np.ndarray | None = None,
    income: float | Sequence[float] | np.ndarray | None = None,
) -> pd.DataFrame:
    """The values of time that the departure-time and mode coefficients imply, by purpose and income band

    Of a model's current coefficients, or of those of its files, without the population. Each per-minute term of
    `utility` in `departure_mode.yml`, over the marginal utility of money, in currency per hour: `car_time`,
    `car_passenger_time`, `transit_ivt`, `transit_wait`, `transit_walk`, `walk_time`, `bike_time` and
    `access_car_time`. Then `transit_boarding_minutes`: a boarding beyond the first, in minutes of transit in-vehicle
    time. The terms are by kind of mode, shared by the modes of a kind: `bike_time` is that of a bike, of an e-bike and
    of the bike leg of bike-and-ride.

    The marginal utility of money is that of one more unit of currency of a payment of `cost`, on a leg of `distance`,
    of a household of `income`: by default a payment of 0, so `cost + log_cost`, at `cost_distance_reference` and
    `income_reference`. Arrays give the values at points: they broadcast together.

    Parameters
    ----------
    model : DemandModel, str or Path
        A model, or its settings file, which this reads with the land use and coefficient files.
    cost : float or array of float, optional
        The payment in currency at which `log_cost` counts; by default 0.
    distance : float or array of float, optional
        The road distance in km of the leg, for `cost_distance_elasticity`; by default `cost_distance_reference`.
    income : float or array of float, optional
        The household's income in its unit, for `cost_income_elasticity`.

    Returns
    -------
    pandas.DataFrame
        By purpose (index) and term (columns). Where `cost` differs between the bands of `population.income_bands`, by
        purpose and `income_band` (from 1), each band over its own cost. For each of `cost`, `distance` and `income`
        given as an array, the index has a level of its name, and a row per point.
    """
    settings, _, coefficients = _read(model)
    d = coefficients.departure_mode
    bands = d.cost_by_band.shape[1]  # 1 where every band has the same cost
    index = pd.Index(settings.purposes, name="purpose")
    if bands > 1:
        index = pd.MultiIndex.from_product([settings.purposes, range(1, bands + 1)], names=["purpose", "income_band"])
    given = {"cost": cost, "distance": distance, "income": income}
    given = {name: value for name, value in given.items() if value is not None}
    broadcast = np.broadcast_arrays(*(np.atleast_1d(np.asarray(value, float)) for value in given.values()))
    points = dict(zip(given, (value.ravel() for value in broadcast), strict=True))
    n = len(next(iter(points.values()), [0]))
    reference = d.mode_terms[:, terms.MODE_TERMS.index("cost_distance_reference"), None, None]
    money = money_slope(  # by purpose, band and point
        d.mode_terms,
        d.cost_by_band[:, :, None],
        points.get("cost", np.zeros(())),
        points.get("distance", reference),
        points.get("income"),
    )
    utility = pd.DataFrame(np.repeat(d.mode_terms, bands * n, axis=0), columns=terms.MODE_TERMS)
    utility["cost"] = np.broadcast_to(money, (len(settings.purposes), bands, n)).ravel()
    values = utility[list(TIME_TERMS)].div(utility["cost"], axis=0) * 60
    values["transit_boarding_minutes"] = utility["transit_boarding"] / utility["transit_ivt"]
    if levels := {name: point for name, point in points.items() if np.ndim(given[name])}:
        keys = index.repeat(n).to_frame(index=False)
        keys = keys.assign(**{name: np.tile(point, len(index)) for name, point in levels.items()})
        index = pd.MultiIndex.from_frame(keys)
    return values.set_axis(index)


def distance_decay(
    model: DemandModel | str | Path, distances: Sequence[float] | np.ndarray | None = None
) -> pd.DataFrame:
    """How the pull of a destination falls with distance, for every destination choice of a model

    Of a model's current coefficients, or of those of its files, without the population. Each value is
    $\\exp(f(d) - f(0))$ of the choice's `distance` term $f$, of any form, at road distance $d$: 1 at 0 km, and below 1
    the factor by which distance multiplies a zone's odds of being chosen against an equal zone next door. The logsum,
    size, intrazonal, zone and road time terms of the choices, and their segments, are left out; of a term with `by`,
    the own term is drawn.

    Parameters
    ----------
    model : DemandModel, str or Path
        A model, or its settings file, which this reads with the land use and coefficient files.
    distances : sequence of float, optional
        Road distances in km; by default 0 to 50 km by 0.5 km.

    Returns
    -------
    pandas.DataFrame
        By distance (index) and choice (columns): `work` from `work_location.yml`, each school level from
        `school_location.yml` and each purpose of `tour_destination.yml`.
    """
    _, _, coefficients = _read(model)
    km = np.arange(0.0, 50.5, 0.5) if distances is None else np.asarray(distances, float)
    choices = {"work": coefficients.work_location["commute"]}
    choices |= coefficients.school_location["levels"]
    choices |= coefficients.tour_destination
    decay = {
        name: np.exp(
            _forms.evaluate(choice["distance"], km, check=False)
            - _forms.evaluate(choice["distance"], np.zeros(()), check=False)
        )
        for name, choice in choices.items()
    }
    return pd.DataFrame(decay, pd.Index(km, name="distance_km"))
