"""The Python of the Explore page, which runs in the browser under Pyodide: explore.js calls these functions.

It returns plain data: the tables of the coefficient files, the coefficients that the page's simulators read and the
figures of `_charts.py`. The arithmetic of the simulators is in engine.js.
"""

import html
import importlib
import io
import json
import os
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import _charts as charts
import matplotlib.pyplot as plt
import numpy as np
import pandas.compat
import yaml

from simpletour import _checks, _forms, _views
from simpletour import _terms as terms
from simpletour._data import settings as model_settings
from simpletour._data.centroids import read_centroids
from simpletour._data.landuse import read_table
from simpletour._data.settings import load_settings, wfh_tiers
from simpletour._views import model_diagram

model = {}  # the open model: its settings path
ignored = {}  # the values of the unknown keys of the model's files, by file and key

GROUPS = {
    "Inputs": ["settings", "landuse", "households", "persons", "centroids", "skims"],
    "Long term": ["work_location", "school_location", "car_ownership"],
    "Short term": ["tour_frequency", "tour_destination", "departure_mode", "stops", "out_of_home"],
    "Outputs": ["trips", "assignment"],
}
TITLES = {
    "landuse": "Land use",
    "work_location": "Work from home and work zone",
    "school_location": "School zone",
    "departure_mode": "Departure time and mode",
    "out_of_home": "Out-of-home tours",
}

NOT_READ = {
    "households": "The households of the synthetic population, which the page doesn't read.",
    "persons": "The persons of the synthetic population, which the page doesn't read.",
    "skims": "The road, transit, walk and bike times and distances between centroids, which the page doesn't read.",
    "trips": "The trips and demand matrices that a run produces, which the page doesn't read.",
    "assignment": "The assignment and skimming of the code around the model, which the page doesn't read.",
}

CHARTS = {
    "work_location": [
        ("Distance decay: the factor of distance alone on a zone's odds", charts.work_decay),
        ("Size terms: the weight of each land-use column by sector", charts.work_size_terms),
    ],
    "school_location": [("Distance decay: the factor of distance alone on a zone's odds", charts.school_decay)],
    "car_ownership": [("Coefficients by number of cars, coloured within each row", charts.car_ownership)],
    "tour_frequency": [("Person type shifts, and the constant of each tour of a purpose", charts.tour_frequency)],
    "tour_destination": [
        ("Distance decay: the factor of distance alone on a zone's odds", charts.destination_decay),
        ("Size terms: the share of each land-use column, over all zones", charts.destination_size_terms),
    ],
    "departure_mode": [
        ("Shares of tours by departure and return hour, from the departure terms alone", charts.departure_hours),
        ("Mode constants by purpose and car sufficiency", charts.mode_constants),
    ],
    "stops": [
        ("Purpose of the stop, by the purpose of the tour", charts.stop_purposes),
        ("Constant of each stop frequency alternative, against no stop", charts.stop_numbers),
    ],
    "out_of_home": [],  # its simulator draws them
}

SUFFICIENCY = ("no car", "fewer cars than adults", "a car per adult")
STOP_CHOICES = ("none", "outbound", "return", "both")
UNITS = {"distance": " km", "time": " min", "duration": " h"}  # of the variables of terms, by the term's name
IMPEDANCE_UNITS = {"car": " min", "transit": " min", "walk": " km", "bike": " km"}  # of stops' location.impedance
SIZE_KEYS = ("size_form", "size_scale")  # of location entries: a name and a scale, not utilities
UNUSED = ("time", "return_hour", "income")  # optional terms that the tables leave out where they are a plain 0
# The mode terms of the forms of cost, by the term that switches them on; the others' are fixed values, not utilities
COST_FORMS = {
    "log_cost": "log_cost",
    "cost_income_elasticity": "cost_income_elasticity",
    "income_reference": "cost_income_elasticity",
    "cost_distance_elasticity": "cost_distance_elasticity",
    "cost_distance_reference": "cost_distance_elasticity",
    "cost_distance_minimum": "cost_distance_elasticity",
}
# Where each kind of calibration target is shown
TARGET_NODES = {
    "tour_rates": "tour_frequency",
    "mode_shares": "departure_mode",
    "departure_hours": "departure_mode",
    "return_hours": "departure_mode",
    "tour_durations": "departure_mode",
    "tour_distances": "tour_destination",
    "stop_rates": "stops",
    "stops_per_leg": "stops",
    "car_ownership": "car_ownership",
    "work_from_home": "work_location",
    "zone_arrivals": "tour_destination",
    "trip_mode_shares": "departure_mode",
    "trip_distances": "tour_destination",
    "trip_departure_hours": "departure_mode",
    "mode_trip_distances": "departure_mode",
    "out_of_home_rates": "out_of_home",
    "out_of_home_purposes": "out_of_home",
    "out_of_home_mode_shares": "out_of_home",
    "out_of_home_distances": "out_of_home",
    "out_of_home_hours": "out_of_home",
}


check_mapping = model_settings.check_mapping


def _ignore_unknown(value, where, allowed=None, required=(), what="key") -> dict:
    """`check_mapping` that takes out the unknown keys, which a run refuses, and notes them in `ignored`"""
    if isinstance(value, dict) and allowed is not None:
        file, _, parent = where.partition(": ")
        for key in [key for key in value if key not in allowed]:
            values = ignored.setdefault((file, f"{parent}.{key}" if parent else str(key)), [])
            if (found := value.pop(key)) not in values:
                values.append(found)
    return check_mapping(value, where, allowed, required, what)


model_settings.check_mapping = _ignore_unknown  # ty: ignore[invalid-assignment]  # so that a model with keys of another version opens

_read_model = _views._read
_cache = {}


def _cached_read(path, population: bool = False):
    """`_views._read` once per model: every chart reads the settings, land use and coefficients anew otherwise"""
    key = (str(path), population)
    if key not in _cache:
        _cache[key] = _read_model(path, population)
    return _cache[key]


_views._read = charts._read = _checks._read = _cached_read  # ty: ignore[invalid-assignment]


def _unknown_keys() -> list[dict]:
    """The rows of `check_model` for the keys in `ignored`"""
    message = "unknown to this version of simpletour, and ignored here; a run stops at it"
    return [
        {"file": file, "key": key, "value": ", ".join(map(_short, values)), "message": message}
        for (file, key), values in ignored.items()
    ]


def _short(value) -> str:
    return "{…}" if isinstance(value, dict) else "[…]" if isinstance(value, list) else str(value)


def model_files(settings_path: str) -> str:
    """The tables, the databases and the coefficients folder that the views read, as JSON; null where the settings are
    wrong"""
    try:
        settings = load_settings(settings_path)
    except Exception:  # open_model reports it
        return "null"
    sources = settings.landuse_sources
    files = [source.path for source in sources if source.table is None]
    tables = [os.path.normpath(path) for path in (*files, settings.centroids_path) if path]
    databases = sorted({os.path.normpath(source.path) for source in sources if source.table is not None})
    folder = os.path.normpath(settings.coefficients_folder)
    return json.dumps({"tables": tables, "databases": databases, "folder": folder})


def fare_tables(settings_path: str) -> str:
    """The tables of fares between fare zones, which the settings can't load without, as JSON: of `skims.fare` and of
    the fare of each of the `transit_groups`, and of their person types"""
    try:
        data = yaml.safe_load(Path(settings_path).read_text(encoding="utf-8"))
        groups = (data.get("transit_groups") or {}).values()
        fares = [data["skims"].get("fare") or {}, *((group or {}).get("fare") or {} for group in groups)]
        entries = [entry for fare in fares for entry in (fare, *(fare.get("person_type") or {}).values())]
        names = [(entry or {}).get("zones") for entry in entries]
    except Exception:  # open_model reports it
        names = []
    folder = Path(settings_path).parent
    return json.dumps([os.path.normpath(folder / name.replace("\\", "/")) for name in names if isinstance(name, str)])


def find_pyarrow() -> None:
    """Make pandas look for pyarrow again: it looks when first imported, which is before the page loads pyarrow"""
    importlib.reload(pandas.compat.pyarrow)
    importlib.reload(pandas.compat)


def open_model(settings_path: str, targets_path: str = "") -> str:
    """Check a model and return all that the page shows but the figures, or the error, as JSON"""
    path = Path(settings_path)
    ignored.clear()
    _cache.clear()
    try:
        warnings = _checks.check_model(path, population=False).to_dict("records")
        settings, landuse, coefficients = _cached_read(path)
        absent = {"centroids"} if settings.centroids_path is None else set()
        absent |= set() if coefficients.out_of_home else {"out_of_home"}
        groups = {label: [node for node in nodes if node not in absent] for label, nodes in GROUPS.items()}
        nodes = [node for group in groups.values() for node in group]
        links = {node: f"#{node}" for node in nodes} | {"logsums": "#departure_mode"}
        diagram = model_diagram(path, links=links)
        tables = _tables(path, settings, landuse, coefficients)
        simulator = _simulator(settings, landuse, coefficients)
        columns = _columns(settings, landuse, coefficients)
    except Exception as error:  # any failure means a file needs fixing
        message = str(error) if isinstance(error, ValueError) else f"{type(error).__name__}: {error}"
        return json.dumps({"error": message.replace("/model/", "")})
    warnings = _unknown_keys() + warnings
    for row in warnings:
        row["node"] = _node(row["file"], settings)
        row["number"] = row["value"] if isinstance(row["value"], int | float) else None
        row["value"] = charts.text(row["value"])
    flagged = {row["node"] for row in warnings if row["node"]}
    if "departure_mode" in flagged:
        flagged.add("logsums")
    if flagged:
        diagram += "\n  classDef warning fill:#f4723040,stroke:#f47230,stroke-width:3px"
        diagram += f"\n  class {','.join(sorted(flagged))} warning"
    targets, hours = _targets(Path(targets_path)) if targets_path else ({}, {})
    model["path"] = path
    return json.dumps(
        {
            "diagram": diagram,
            "warnings": warnings,
            "groups": groups,
            "titles": {node: TITLES.get(node, node.replace("_", " ").capitalize()) for node in nodes},
            "about": {
                node: f"../files/{charts.PAGES[node]}.html" if node in charts.PAGES else "../files/outputs.html#trips"
                for node in nodes
            },
            "tables": tables,
            "columns": columns,
            "simulator": _listed(simulator),
            "targets": targets,
            "hourTargets": hours,
        }
    )


def _listed(node):
    """`node` with the values of its `by` terms as a list, in the order of their codes: JavaScript sorts number keys"""
    if isinstance(node, list):
        return [_listed(item) for item in node]
    if not isinstance(node, dict):
        return node
    out = {key: _listed(value) for key, value in node.items()}
    if node.get("form") == "by":
        out["values"] = list(out["values"].values())
    return out


def panel(node: str) -> str:
    """The text and the figures of a node's page, as HTML"""
    if node in NOT_READ:
        return f"<p>{NOT_READ[node]}</p>"
    if node == "settings":
        return _settings()
    if node == "centroids":
        return _centroids()
    if node == "landuse":
        return f"<p>{len(_cached_read(model['path'])[1].zone_ids)} zones.</p>"
    figures = "".join(_figure(title, chart(model["path"])) for title, chart in CHARTS[node])
    return f'<div class="explore-charts">{figures}</div>'


def _node(file: str, settings) -> str | None:
    """The diagram node of a file that a warning names"""
    name = Path(file).name
    nodes = {"settings.yml": "settings", **{source.path.name: "landuse" for source in settings.landuse_sources}}
    if settings.centroids_path is not None:
        nodes[settings.centroids_path.name] = "centroids"
    if name in nodes:
        return nodes[name]
    if Path(name).stem in charts.PAGES:
        return Path(name).stem
    return "departure_mode" if name.endswith(".csv") else None  # the departure shifts by person type or mode


def _figure(title: str, figure) -> str:
    buffer = io.StringIO()
    with plt.rc_context({"svg.fonttype": "none"}):
        figure.savefig(buffer, format="svg", bbox_inches="tight")
    plt.close(figure)
    svg = buffer.getvalue()
    return f"<figure><figcaption>{title}</figcaption>{svg[svg.index('<svg') :]}</figure>"


# The tables of the coefficient files. A cell's key is the path that `check_model` gives its warnings, and its kind says
# what the page may do with it: "utility" values turn into odds factors, and those with purposes into minutes and money


def _coefficients(term: dict, unit: str) -> Iterator[tuple[str, str, object]]:
    """The coefficients of a term: the ending of each one's key, what it is the coefficient of, and its value"""
    form = term["form"]
    if form == "by":  # the own term's, then those of each code
        endings = iter(_forms.suffixes(term))
        for code, (_, part) in zip([None, *term["values"]], _forms.parts(term), strict=True):
            of = None
            if code is not None:
                of = SUFFICIENCY[code] if term["by"] == "car_sufficiency" else f"{term['by']} {code}".replace("_", " ")
            for _, note, value in _coefficients(part, unit):
                yield f".{next(endings)}", ", ".join(filter(None, (of, note))), value
        return
    if form == "linear":
        yield "", "", term["value"]
        return
    if form == "log":
        notes = [f"ln(x + {term['shift']:g})"]
    elif form == "box_cox":
        notes = [f"Box-Cox, power {term['power']:g}, shift {term['shift']:g}"]
    elif form == "spline":
        knots = term["knots"]
        between = [f"slope from {a:g} to {b:g}{unit}" for a, b in zip(knots, knots[1:], strict=False)]
        notes = [f"slope below {knots[0]:g}{unit}", *between, f"slope beyond {knots[-1]:g}{unit}"]
        notes = [f"spline: {note}" for note in notes]
    elif form == "bands":
        edges = term["edges"]
        between = [f"band from {a:g} to {b:g}{unit}" for a, b in zip(edges, edges[1:], strict=False)]
        notes = [f"band below {edges[0]:g}{unit}", *between, f"band from {edges[-1]:g}{unit} up"]
    elif form == "categories":
        notes = [f"category {category:g}" for category in term["values"]]
    else:  # linear_log, whose keys say it
        notes = ["", ""]
    for name, note, value in zip(_forms.names(term), notes, _forms.coefficients(term), strict=True):
        yield f".{name}", note, value


def _terms_of(
    node: dict, unused=UNUSED, units=UNITS, path: str = "", of: str = ""
) -> Iterator[tuple[str, str, str, Any]]:
    """The values of nested mappings as (the key of a term, the ending of a coefficient's key, a note, the value): one
    per coefficient of a functional form, the others as they are. `of` is the segment that the notes start with"""
    for name, value in node.items():
        key = f"{path}{name}"
        if name == "segments" and isinstance(value, dict) and "by" in value:
            for segment, own in value["values"].items():
                label = f"{value['by']} {segment}".replace("_", " ")
                if value["by"] == "car_sufficiency":
                    label = SUFFICIENCY[segment]
                elif value["by"] == "person_type":
                    label = segment.replace("_", " ")
                yield from _terms_of(own, unused, units, f"{key}.values.{segment}.", label)
        elif isinstance(value, dict) and isinstance(value.get("form"), str):
            if name in unused and value["form"] == "linear" and _forms.is_zero(value):
                continue
            for ending, note, coefficient in _coefficients(value, units.get(name, "")):
                yield key, ending, ", ".join(filter(None, (of, note))), coefficient
        elif isinstance(value, dict):
            yield from _terms_of(value, unused, units, f"{key}.", of)
        else:
            yield key, "", of, value


def _items(value, ending: str) -> Iterator[tuple[str, object]]:
    """A list's values by the ending of their keys"""
    if isinstance(value, list | tuple | np.ndarray):
        for i, item in enumerate(value):
            yield from _items(item, f"{ending}.{i}")
    else:
        yield ending, value.item() if isinstance(value, np.generic) else value


def _table(title: str, columns: Mapping[str, tuple[str, dict]], kind="utility", plain=(), units=UNITS) -> dict:
    """One row per value and one column per nested mapping, each given as (the prefix of its keys, the mapping)"""
    found: dict = {}  # {term: {(ending, note): {column: value}}}, so that the rows of a term stay together
    for column, (_, mapping) in enumerate(columns.values()):
        for term, ending, note, value in _terms_of(mapping, units=units):
            for end, item in _items(value, ending):
                found.setdefault(term, {}).setdefault((end, note), {})[column] = item
    rows = [
        {
            "name": term + end,
            "note": note,
            "values": [values.get(c) for c in range(len(columns))],
            "keys": [f"{prefix}{term}{end}" if c in values else "" for c, (prefix, _) in enumerate(columns.values())],
            "plain": (term + end).split(".")[-1] in plain,
        }
        for term, of_term in found.items()
        for (end, note), values in of_term.items()
    ]
    return {"title": title, "kind": kind, "columns": list(columns), "rows": rows}


def _alternative_rows(prefix: str, mapping: dict, label: str = "", unused=UNUSED) -> list[dict]:
    """A row per coefficient of terms that have one per alternative, with the alternatives as columns"""
    return [
        {
            "name": f"{label}{term}{ending}",
            "note": note,
            "values": list(values),
            "keys": [f"{prefix}{term}{ending}.{i}" for i in range(len(values))],
        }
        for term, ending, note, values in _terms_of(mapping, unused)
    ]


def _sizes(title: str, sizes: dict[str, tuple[str, dict]], landuse, separate=()) -> dict:
    """The size weights of each segment (rows) by land-use column, with the columns' totals; the segments in
    `separate` have coefficients of `size_form: separate`, which have no shares"""
    columns = list(dict.fromkeys(column for _, weights in sizes.values() for column in weights))
    rows = [
        {
            "name": name,
            "values": [weights.get(c) for c in columns],
            "keys": [f"{prefix}{c}" for c in columns],
            "separate": name in separate,
        }
        for name, (prefix, weights) in sizes.items()
    ]
    totals = [float(landuse.column(c).sum()) for c in columns]
    return {"title": title, "kind": "size", "columns": columns, "rows": rows, "totals": totals}


def _without(mapping: dict, *keys: str) -> dict:
    return {key: value for key, value in mapping.items() if key not in keys}


def _separate(entries: dict[str, dict]) -> list[str]:
    return [name for name, entry in entries.items() if entry["size_form"] == "separate"]


def _pricing(entry: dict) -> dict:
    """Shadow pricing without the default method"""
    return {key: value for key, value in entry["shadow_pricing"].items() if (key, value) != ("method", "prices")}


def _tables(path: Path, settings, landuse, coefficients) -> dict[str, list[dict]]:
    purposes = settings.purposes
    work = coefficients.work_location
    commute = work["commute"]
    school = coefficients.school_location
    car = coefficients.car_ownership
    destination = coefficients.tour_destination
    stops = coefficients.stops
    wfh = wfh_tiers(work["work_from_home"])
    tables: dict[str, list[dict]] = {}

    tiers = {
        name: ("work_from_home." if name == "home" else f"work_from_home.hybrid.{name}.", _without(tier, "hybrid"))
        for name, tier in wfh.items()
    }
    tables["work_location"] = [
        _table("Work from home: full time, and each hybrid tier", tiers, plain=("commute_probability",)),
        _table("Commute", {"value": ("commute.", _without(commute, "sector_size"))}, plain=SIZE_KEYS),
        _sizes(
            "Size terms by sector",
            {s: (f"commute.sector_size.{s}.", commute["sector_size"][s]) for s in settings.sectors},
            landuse,
            settings.sectors if commute["size_form"] == "separate" else (),
        ),
        _table("Shadow pricing", {"value": ("shadow_pricing.", _pricing(work))}, "plain"),
    ]
    levels = {level: school["levels"][level] for level in settings.school_levels}
    tables["school_location"] = [
        _table("By level", {n: (f"levels.{n}.", _without(e, "size")) for n, e in levels.items()}, plain=SIZE_KEYS),
        _sizes(
            "Size terms by level",
            {n: (f"levels.{n}.size.", e["size"]) for n, e in levels.items()},
            landuse,
            _separate(levels),
        ),
        _table("Shadow pricing", {"value": ("shadow_pricing.", _pricing(school))}, "plain"),
    ]
    sections = ("terms", "household_columns", "zone_columns")
    car_rows = [row for section in sections for row in _alternative_rows(f"{section}.", car[section])]
    cars = ["0 cars", "1 car", "2 cars", "3+ cars"]
    tables["car_ownership"] = [{"title": "Terms", "kind": "utility", "columns": cars, "rows": car_rows}]
    frequency = coefficients.tour_frequency
    tables["tour_frequency"] = [_table("By purpose", {p: (f"{p}.", frequency[p]) for p in purposes})]
    tables["tour_destination"] = [
        _table(
            "By purpose",
            {p: (f"{p}.", _without(e, "size", "zone_constants")) for p, e in destination.items()},
            plain=SIZE_KEYS,
        ),
        _sizes(
            "Size terms",
            {p: (f"{p}.size.", e["size"]) for p, e in destination.items()},
            landuse,
            _separate(destination),
        ),
    ]
    if any(e["zone_constants"] for e in destination.values()):
        constants = {p: (f"{p}.zone_constants.", e["zone_constants"]) for p, e in destination.items()}
        tables["tour_destination"].append(_table("Zone constants, by zone_id", constants))
    tables["stops"] = [
        {
            "title": "Which legs have stops",
            "kind": "utility",
            "columns": list(STOP_CHOICES),
            "rows": [
                row
                for purpose, entry in stops["frequency"].items()
                for row in _alternative_rows(f"frequency.{purpose}.", entry, f"{purpose}: ", (*UNUSED, "distance"))
            ],
        },
        _table(
            "Purpose of the stop: weights by the tour's purpose and leg",
            {
                stop: (
                    "purpose.",
                    {p: {leg: w.get(stop, 0.0) for leg, w in stops["purpose"][p].items()} for p in purposes},
                )
                for stop in purposes
            },
            "plain",
        ),
        _table(
            "Stop location impedance",
            {"value": ("location.impedance.", stops["location"]["impedance"])},
            units=IMPEDANCE_UNITS,
        ),
        _sizes(
            "Stop location size terms",
            {p: (f"location.size.{p}.", size) for p, size in stops["location"]["size"].items()},
            landuse,
        ),
    ]
    for row in tables["stops"][1]["rows"]:  # one key per stop purpose
        row["keys"] = [f"purpose.{row['name']}.{stop}" for stop in purposes]
    if (most := stops["max_per_leg"]) > 1:
        rows = [
            row
            for purpose, entry in stops["number"].items()
            for row in _alternative_rows(f"number.{purpose}.", entry, f"{purpose}: ", (*UNUSED, "distance"))
        ]
        columns = [f"{k} stop{'s' * (k > 1)}" for k in range(1, most + 1)]
        title = "Number of stops on a leg with stops"
        tables["stops"].insert(1, {"title": title, "kind": "utility", "columns": columns, "rows": rows})
    tables["departure_mode"] = _departure_tables(path, settings, coefficients.departure_mode)
    if coefficients.out_of_home:
        tables["out_of_home"] = _out_of_home_tables(settings, landuse, coefficients.out_of_home)
    return tables


def _out_of_home_tables(settings, landuse, entry: dict) -> list[dict]:
    purposes, modes, anchors = settings.purposes, settings._mode_table.names, entry["anchors"]
    made = [p for p in purposes if p in entry["destination"]]
    numbers = [
        row
        for anchor, section in entry["number"].items()
        for row in _alternative_rows(f"number.{anchor}.", section, f"{anchor}: ", ())
    ]
    allowed = [
        {"name": mode, "values": [int(a) for a in entry["allowed"][m]], "keys": []} for m, mode in enumerate(modes)
    ]

    def by_anchor(title: str, section: str, mapping: Callable) -> dict:
        return _table(title, {a: (f"{section}.{a}.", mapping(a)) for a in anchors}, "plain")

    departure = by_anchor(
        "Departure terms by hour of leaving",
        "departure",
        lambda a: {f"{h:02d}:00": float(v) for h, v in enumerate(entry["departure"][a])},
    )
    return [
        {
            "title": "Number of tours during the stay, against none",
            "kind": "utility",
            "columns": [f"{k} tour{'s' * (k > 1)}" for k in range(1, entry["max_per_tour"] + 1)],
            "rows": numbers,
        },
        by_anchor("Purpose: weights by the anchor tour's purpose", "purpose", lambda a: entry["purpose"][a]),
        _table(
            "Destination by purpose",
            {p: (f"destination.{p}.", _without(entry["destination"][p], "size")) for p in made},
        ),
        _sizes(
            "Destination size terms",
            {p: (f"destination.{p}.size.", entry["destination"][p]["size"]) for p in made},
            landuse,
        ),
        departure | {"collapsed": True},
        by_anchor("Hours away", "duration", lambda a: {f"{h} hours": v for h, v in enumerate(entry["duration"][a])}),
        {"title": "Modes allowed by the anchor tour's mode", "kind": "plain", "columns": list(modes), "rows": allowed},
        _table(
            "Mode constants",
            {
                p: (f"mode.constant.{p}.", dict(zip(modes, entry["constant"][purposes.index(p)].tolist(), strict=True)))
                for p in made
            },
        ),
        _table("Time and cost", {"value": ("mode.", {"time": entry["time"], "cost": entry["cost"]})}, "plain"),
    ]


def _departure_tables(path: Path, settings, d) -> list[dict]:
    purposes, table = settings.purposes, settings._mode_table
    by_purpose = list(purposes)

    def rows(title: str, entries: list, kind: str = "utility", **extra) -> dict:
        """Rows of (name, key with {} for the purpose, value by purpose) and, of a functional form, a note"""
        return {
            "title": title,
            "kind": kind,
            "columns": by_purpose,
            "purposes": by_purpose,
            "rows": [
                {"name": name, "values": values, "keys": [key.format(p) for p in purposes], "note": "".join(note)}
                for name, key, values, *note in entries
            ],
        }

    nesting = [("time_scale", "nesting.{}.time_scale", d.time_scale.tolist())]
    nesting += [("lot_scale", "nesting.{}.lot_scale", d.lot_scale.tolist())]
    nesting += [
        (f"nest_scale.{nest}", f"nesting.{{}}.nest_scale.{nest}", d.nest_scale[:, n].tolist())
        for n, nest in enumerate(table.nests)
    ]
    bands = d.cost_by_band.shape[1]
    utility = []
    for t, term in enumerate(terms.MODE_TERMS):
        if term in COST_FORMS and not d.mode_terms[:, terms.MODE_TERMS.index(COST_FORMS[term])].any():
            continue
        if term == "cost" and bands > 1:
            utility += [(f"cost, band {b + 1}", "utility.{}.cost", d.cost_by_band[:, b].tolist()) for b in range(bands)]
        else:
            values = d.cost_by_band[:, 0] if term == "cost" else d.mode_terms[:, t]
            utility.append((term, f"utility.{{}}.{term}", values.tolist()))
    level = rows("Level of service", utility)
    for row in level["rows"]:
        # multipliers and the fixed values of the forms of cost, not utilities
        row["plain"] = row["name"].endswith("share") or (row["name"] in COST_FORMS and row["name"] != "log_cost")
    constants = [
        (f"{mode}, {households}", f"constants.{{}}.{mode}.{s}", d.asc[:, s, m].tolist())
        for m, mode in enumerate(table.names)
        for s, households in enumerate(SUFFICIENCY)
    ]

    def of_columns(section: str, named: dict) -> list:
        return [
            (f"{key.replace('.', ': ', 1)}{end}", f"{section}.{key}{end}", [value] * len(purposes), note)
            for key, end, note, value in _terms_of(named, unused=())
        ]

    columns = of_columns("person_columns", d.person_columns)
    zone_columns = of_columns("zone_columns", d.zone_columns)
    distance = [
        (f"{mode}{end}", f"distance.{mode}{end}", [value] * len(purposes), note)
        for mode, end, note, value in _terms_of(d.distance, unused=(), units=dict.fromkeys(d.distance, " km"))
    ]
    clock = [f"{(settings.day_start + h) % 24:02d}:00" for h in range(terms.HOURS)]
    by_hour = (
        ("Departure terms by hour of leaving", "out_hour", clock, "leaving {}"),
        ("Departure terms by hour of returning", "ret_hour", clock, "returning {}"),
        ("Departure terms by hours away", "duration", [str(h) for h in range(terms.HOURS)], "{} hours away"),
    )
    hourly = [
        rows(
            title,
            [(label, f"departure.{{}}.{term}.{h}", getattr(d, term)[:, h].tolist()) for h, label in enumerate(labels)],
            collapsed=True,
        )
        for title, term, labels, _ in by_hour
    ]
    shifts = [
        (f"{mode}, {at.format(label)}", f"mode_departure.{{}}.{mode}.{term}.{h}", values.tolist())
        for m, mode in enumerate(table.names)
        for _, term, labels, at in by_hour
        for h, label in enumerate(labels)
        if (values := getattr(d, f"{term}_mode")[:, m, h]).any()
    ]
    values = charts.time_values(path)
    by_term = zip(values.index, values.to_numpy().tolist(), strict=True)
    vot = [{"name": term, "values": row, "keys": []} for term, row in by_term]
    formed = any(d.mode_terms[:, terms.MODE_TERMS.index(term)].any() for term in COST_FORMS.values())
    values_title = "Values of time, of the linear cost alone" if formed else "Values of time"
    return [
        level,
        rows("Mode constants", constants),
        *([rows("Person and household columns", columns)] if columns else []),
        *([rows("Land-use columns of the destination", zone_columns)] if zone_columns else []),
        *([rows("Distance terms of each leg", distance)] if distance else []),
        rows("Nesting", nesting, "plain"),
        {"title": values_title, "kind": "plain", "columns": list(values.columns), "rows": vot},
        *hourly,
        *([rows("Departure time shifts by mode", shifts, collapsed=True)] if shifts else []),
    ]


def _columns(settings, landuse, coefficients) -> list[dict]:
    """Every land-use column, and every person and household column that the files name, with what uses each"""
    uses: dict[tuple[str, str], list] = {("land use", name): [] for name in landuse.columns}

    def use(kind: str, column: str, node: str, key: str) -> None:
        if kind == "land use" and column in settings.accessibility:
            kind = "accessibility measure"
        uses.setdefault((kind, column), []).append([node, key])

    for name, measure in settings.accessibility.items():
        uses["accessibility measure", name] = []
        if measure.purpose is None:
            use("land use", measure.column, "settings", f"accessibility.{name}")

    for key in ("parking_cost_column", *model_settings.PARKING_KEYS):
        if column := getattr(settings, key):
            use("land use", column, "settings", f"skims.{key}")
    for sector in settings.sectors:
        use("land use", f"emp_{sector}", "settings", "population.sectors")
    for level in settings.school_levels:
        use("land use", f"enrol_{level}", "settings", "population.school_levels")
    for node, tables in _tables_of_sizes(coefficients).items():
        for key, weights in tables.items():
            for column, weight in weights.items():
                if weight:
                    use("land use", column, node, key)
    for section, kind in (("zone_columns", "land use"), ("household_columns", "household")):
        for column in coefficients.car_ownership[section]:
            use(kind, column, "car_ownership", section)
    for purpose, entry in coefficients.tour_frequency.items():
        for section, kind in (("person_columns", "person"), ("household_columns", "household")):
            for column in entry[section]:
                if column != "car_sufficiency":  # which follows from the cars
                    use(kind, column, "tour_frequency", f"{purpose}.{section}")
        for column in entry["zone_columns"]:
            use("land use", column, "tour_frequency", f"{purpose}.zone_columns")
    for name, tier in wfh_tiers(coefficients.work_location["work_from_home"]).items():
        for section, kind in (("person_columns", "person or household"), ("zone_columns", "land use")):
            for column in tier[section]:
                use(kind, column, "work_location", f"work_from_home: {name}")
    for mode, named in coefficients.departure_mode.person_columns.items():
        for column in named:
            use("person or household", column, "departure_mode", f"person_columns.{mode}")
    for mode, named in coefficients.departure_mode.zone_columns.items():
        for column in named:
            use("land use", column, "departure_mode", f"zone_columns.{mode}")
    for part in ("frequency", "number") if coefficients.stops["max_per_leg"] > 1 else ("frequency",):
        for purpose, entry in coefficients.stops[part].items():
            for section, kind in (("person_columns", "person"), ("household_columns", "household")):
                for column in entry[section]:
                    use(kind, column, "stops", f"{part}.{purpose}.{section}")
            for column in entry["zone_columns"]:
                use("land use", column, "stops", f"{part}.{purpose}.zone_columns")
    if coefficients.out_of_home:
        for anchor, section in coefficients.out_of_home["number"].items():
            for column in section["person_columns"]:
                use("person or household", column, "out_of_home", f"number.{anchor}.person_columns")
            for column in section["zone_columns"]:
                use("land use", column, "out_of_home", f"number.{anchor}.zone_columns")
    _by_uses(coefficients, use)
    # A column that another file says is a person's, or a household's, is listed once
    for kind, column in [key for key in uses if key[0] == "person or household"]:
        for known in ("person", "household"):
            if (known, column) in uses:
                uses[known, column] += uses.pop((kind, column))
                break
    return [
        {
            "kind": kind,
            "name": name,
            "total": float(landuse.columns[name].sum()) if kind == "land use" and name in landuse.columns else None,
            "uses": found,
        }
        for (kind, name), found in uses.items()
    ]


def _by_uses(coefficients, use: Callable) -> None:
    """The population columns that `by` terms read"""
    nodes = {name: getattr(coefficients, name) for name in ("work_location", "school_location", "tour_frequency")}
    stops = coefficients.stops
    stops = {k: v for k, v in stops.items() if k != "number" or stops["max_per_leg"] > 1}  # `number` is read above 1
    nodes |= {"tour_destination": coefficients.tour_destination, "stops": stops}
    nodes["departure_mode"] = coefficients.departure_mode.person_columns
    nodes["car_ownership"] = coefficients.car_ownership
    if coefficients.out_of_home:
        nodes["out_of_home"] = coefficients.out_of_home["number"]
    for node, tree in nodes.items():
        for column in dict.fromkeys(model_settings._by_columns(tree)):
            use("household" if node == "car_ownership" else "person or household", column, node, "by")


def _tables_of_sizes(coefficients) -> dict[str, dict[str, dict]]:
    """The land-use weights of every size term and zone term of the location choices, by node and key"""
    commute = coefficients.work_location["commute"]
    work = {f"commute.sector_size.{s}": w for s, w in commute["sector_size"].items()}
    levels = coefficients.school_location["levels"]
    school = {f"levels.{n}.size": e["size"] for n, e in levels.items()}
    school |= {f"levels.{n}.zone_columns": e["zone_columns"] for n, e in levels.items()}
    destination = {f"{p}.size": e["size"] for p, e in coefficients.tour_destination.items()}
    destination |= {f"{p}.zone_columns": e["zone_columns"] for p, e in coefficients.tour_destination.items()}
    stops = {f"location.size.{p}": w for p, w in coefficients.stops["location"]["size"].items()}
    own = coefficients.out_of_home["destination"] if coefficients.out_of_home else {}
    return {
        "work_location": work | {"commute.zone_columns": commute["zone_columns"]},
        "school_location": school,
        "tour_destination": destination,
        "stops": stops,
        "out_of_home": {f"destination.{p}.size": e["size"] for p, e in own.items()},
    }


def _simulator(settings, landuse, coefficients) -> dict:
    """What the simulators of engine.js read"""
    table = settings._mode_table
    d = coefficients.departure_mode
    car = coefficients.car_ownership
    frequency = coefficients.tour_frequency
    stops = coefficients.stops["frequency"]
    most = coefficients.stops["max_per_leg"]
    numbers = coefficients.stops["number"] if most > 1 else {}
    wfh = wfh_tiers(coefficients.work_location["work_from_home"])
    own = coefficients.out_of_home
    entries = (*wfh.values(), *frequency.values(), *stops.values(), *numbers.values())
    entries += tuple(own["number"].values()) if own else ()
    named = [car["zone_columns"], *(entry["zone_columns"] for entry in entries), *d.zone_columns.values()]
    zone_columns = list(dict.fromkeys(c for each in named for c in each if c not in settings.accessibility))
    los = dict(zip(terms.LOS_PARAMS, settings._los_params.tolist(), strict=True))
    young = {
        rule.person_type
        for rule in settings._person_type_rules
        if rule.max_age is not None and rule.max_age < settings.driving_age
    }

    def largest(column: str | None) -> float:
        return float(landuse.column(column).max()) if column else 0.0

    return {
        "purposes": settings.purposes,
        "maxTours": settings._max_tours.tolist(),
        "modes": [
            {
                "name": name,
                "kind": terms.KINDS[table.kind[m]],
                "nest": int(table.nest[m]),
                "group": int(table.transit[m]),
                "speed": float(np.nan_to_num(table.speed_kmh[m])),  # 0 for the modes without a speed and range
                "maxKm": float(np.nan_to_num(table.max_km[m])),
            }
            for m, name in enumerate(table.names)
        ],
        "nests": [{"name": name, "parent": int(table.nest_parent[n])} for n, name in enumerate(table.nests)],
        "personTypes": settings.person_types,
        "drives": [
            i not in young and name not in ("school_child", "preschool") for i, name in enumerate(settings.person_types)
        ],
        "incomeBands": settings.income_bands,
        "transitGroups": settings.transit_groups,
        "fares": settings._fares.tolist(),
        "fareClass": settings._fare_class.tolist(),
        "zoneFares": any(t is not None for row in settings._fare_tables for t in row),
        "operatingCost": los["operating_cost_per_km"],
        "dayStart": settings.day_start,
        "parking": {
            "cost": largest(settings.parking_cost_column),
            "rate": largest(settings.parking_rate_column),
            "cap": largest(settings.parking_cap_column),
        },
        "departure": {
            "terms": [dict(zip(terms.MODE_TERMS, row, strict=True)) for row in d.mode_terms.tolist()],
            "cost": d.cost_by_band.tolist(),
            "asc": d.asc.tolist(),
            "nestScale": d.nest_scale.tolist(),
            "timeScale": d.time_scale.tolist(),
            "out": d.out_hour_pt.tolist(),
            "ret": d.ret_hour_pt.tolist(),
            "duration": d.duration_pt.tolist(),
            "outMode": d.out_hour_mode.tolist(),
            "retMode": d.ret_hour_mode.tolist(),
            "durationMode": d.duration_mode.tolist(),
            "segmentBy": d.segment_by,
            "segmentValues": list(d.segment_values),
            "outSeg": d.out_hour_seg.tolist(),
            "retSeg": d.ret_hour_seg.tolist(),
            "durationSeg": d.duration_seg.tolist(),
            "outAll": d.out_hour.tolist(),
            "retAll": d.ret_hour.tolist(),
            "durationAll": d.duration.tolist(),
            "columns": d.person_columns,
            "zoneColumns": d.zone_columns,
            "distance": d.distance,
        },
        "car": car,
        "measures": list(settings.accessibility),  # zone columns computed from the skims, which the page doesn't read
        "zones": {
            "ids": landuse.zone_ids.tolist() if zone_columns else [],
            "columns": {name: landuse.column(name).tolist() for name in zone_columns},
        },
        "workFromHome": {name: _without(tier, "hybrid") for name, tier in wfh.items()},
        "sectors": settings.sectors,
        "frequency": [frequency[p] for p in settings.purposes],
        "stops": [stops[p] for p in settings.purposes],
        "maxStops": most,
        "stopNumbers": [numbers[p] for p in settings.purposes] if numbers else [],
        "outOfHome": _out_of_home_data(settings, own),
    }


def _out_of_home_data(settings, entry: dict) -> dict | None:
    """The out-of-home tours' terms, those by purpose keyed by the purpose's position"""
    if not entry:
        return None
    at = settings.purposes.index
    return {
        "anchors": [at(a) for a in entry["anchors"]],
        "max": entry["max_per_tour"],
        "number": {at(a): section for a, section in entry["number"].items()},
        "purpose": {at(a): [w.get(p, 0.0) for p in settings.purposes] for a, w in entry["purpose"].items()},
        "destination": {at(p): _without(e, "size") for p, e in entry["destination"].items()},
        "departure": {at(a): v.tolist() for a, v in entry["departure"].items()},
        "duration": {at(a): v for a, v in entry["duration"].items()},
        "allowed": entry["allowed"].tolist(),
        "constant": entry["constant"].tolist(),
        "time": entry["time"],
        "cost": entry["cost"],
    }


def _targets(path: Path) -> tuple[dict, dict]:
    """The calibration targets as tables by node, and the departure and return hour targets by purpose"""
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        tables: dict[str, list] = {}
        for measure, section in raw.items():
            if measure not in TARGET_NODES:
                continue
            if measure in ("car_ownership", "work_from_home"):
                section = {"all": section}
            entries = {name: value if isinstance(value, dict) else {"all": value} for name, value in section.items()}
            columns = list(dict.fromkeys(key for value in entries.values() for key in value))
            rows = [
                {"name": str(name), "values": [value.get(c) for c in columns], "keys": []}
                for name, value in entries.items()
            ]
            table = {"title": measure.replace("_", " "), "kind": "plain", "columns": [str(c) for c in columns]}
            tables.setdefault(TARGET_NODES[measure], []).append(table | {"rows": rows})
        hours = {side: raw.get(f"{side}_hours", {}) for side in ("departure", "return")}
    except Exception as error:  # a wrong targets file must not stop the model from opening
        note = f"{path.name} could not be read: {error}"
        return {"departure_mode": [{"title": note, "kind": "plain", "columns": [], "rows": []}]}, {}
    return tables, hours


def _html_table(header: list, rows: list, labels: int = 1, code: bool = False) -> str:
    """An HTML table whose first `labels` columns are names and the others numbers; `code` for parameter names"""

    def cell(tag: str, i: int, value) -> str:
        content = html.escape(charts.text(value))
        if code and i == 0 and tag == "td":
            content = f"<code>{content}</code>"
        align = "" if i < labels else ' class="text-end"'
        return f"<{tag}{align}>{content}</{tag}>"

    head = "".join(cell("th", i, name) for i, name in enumerate(header))
    body = "".join("<tr>" + "".join(cell("td", i, value) for i, value in enumerate(row)) + "</tr>" for row in rows)
    return (
        '<div class="table-responsive"><table class="table table-sm w-auto">'
        f"<thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"
    )


def _settings() -> str:
    s = _cached_read(model["path"])[0]
    periods = [(p.name, f"{p.start:02d}:00", p.transit_period) for p in s.periods]
    purposes = list(zip(s.purposes, s.usual_location, s._purpose_codes.tolist(), s._max_tours.tolist(), strict=True))
    lines = [
        f"<p><strong>School levels:</strong> {html.escape(', '.join(map(str, s.school_levels)))}</p>",
        _modes(s._mode_table),
        "<h3>Purposes</h3>",
        _html_table(["purpose", "usual_location", "code", "max_tours"], purposes, labels=2),
        "<h3>Person types</h3>",
        _person_types(s),
        "<h3>Periods</h3>",
        _html_table(["period", "starts at", "transit_period"], periods, labels=2),
    ]
    return "".join(lines)


def _modes(table) -> str:
    """The modes and the nests, as the settings declare them"""

    def named(names: tuple[str, ...], i: int, none: str | None = None) -> str | None:
        return names[i] if i >= 0 else none

    modes = [
        (
            mode,
            terms.KINDS[table.kind[m]],
            named(table.nests, table.nest[m], "root"),
            named(table.transit_groups, table.transit[m]),
            named(table.classes, table.assignment[m] - 1),
            named(table.classes, table.access_assignment[m] - 1),
            int(table.code[m]),
            int(table.candidates[m]) or None,
            float(table.speed_kmh[m]),
            float(table.max_km[m]),
        )
        for m, mode in enumerate(table.names)
    ]
    nests = [
        (nest, named(table.nests, table.nest_parent[n], "root"), int(table.nest_code[n]))
        for n, nest in enumerate(table.nests)
    ]
    header = ["mode", "kind", "nest", "skims", "assignment", "access_assignment", "code", "candidates", "speed_kmh"]
    return (
        f"<h3>Modes</h3>{_html_table([*header, 'max_km'], modes, labels=6, code=True)}"
        f"<h3>Nests</h3>{_html_table(['nest', 'parent', 'code'], nests, labels=2, code=True)}"
    )


def _person_types(settings) -> str:
    """The person types, and the rules or the persons column that gives them"""
    names = f"<p>{html.escape(', '.join(settings.person_types))}</p>"
    if settings._person_type_column:
        column = html.escape(settings._person_type_column)
        return f"{names}<p>From the column <code>{column}</code> of the persons.</p>"
    levels = ("none", *settings.school_levels)
    rows = []
    for rule in settings._person_type_rules:
        student = None if rule.student is None else levels[rule.student]
        conditions = {"min_age": rule.min_age, "max_age": rule.max_age, "worker": rule.worker, "student": student}
        rule_text = ", ".join(f"{key} {value}" for key, value in conditions.items() if value is not None)
        rows.append((settings.person_types[rule.person_type], rule_text or "otherwise"))
    return names + _html_table(["type", "rule: the first that applies"], rows, labels=2)


def _centroids() -> str:
    settings, landuse, _ = _cached_read(model["path"])
    table = read_table(settings.centroids_path, ("centroid_id",), "inputs.centroids")
    if len(table) <= 20:
        return _html_table(list(table.columns), list(table.itertuples(index=False, name=None)))
    stations = read_centroids(settings.centroids_path, landuse.zone_ids, settings._mode_table, settings.file)[1]
    counts = ", ".join(f"{serves.sum()} {mode.replace('_', ' ')}" for mode, serves in stations.serves.items())
    return f"<p>{len(table)} centroids besides the zones{f': {counts}' if counts else ''}.</p>"
