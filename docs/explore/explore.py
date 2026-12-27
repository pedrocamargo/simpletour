"""The Python of the Explore page, which runs in the browser under Pyodide: explore.js calls these functions."""

import html
import importlib
import io
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import _charts as charts
import matplotlib.pyplot as plt
import pandas.compat
import yaml

from simpletour import _terms as terms
from simpletour._checks import check_model
from simpletour._data import settings as model_settings
from simpletour._data.centroids import read_centroids
from simpletour._data.landuse import LandUse, read_table
from simpletour._data.settings import _merge_purpose, load_settings
from simpletour._views import choice_tree, model_diagram

model = {}  # the open model: its settings path, settings and warnings
ignored = {}  # the values of the unknown keys of the model's files, by file and key

TITLES = {"landuse": "Land use", "departure_mode": "Departure time and mode"}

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


def open_model(settings_path: str) -> str:
    """Check a model and draw its map: the diagram, the warnings and the nodes, or the error, as JSON"""
    path = Path(settings_path)
    ignored.clear()
    try:
        warnings = check_model(path, population=False).to_dict("records")
        settings = load_settings(path)
        nodes = [*charts.PAGES, "trips"]
        if settings.centroids_path is None:
            nodes.remove("centroids")
        diagram = model_diagram(path, links={node: f"#{node}" for node in nodes})
    except Exception as error:  # any failure means a file needs fixing
        message = str(error) if isinstance(error, ValueError) else f"{type(error).__name__}: {error}"
        return json.dumps({"error": message.replace("/model/", "")})
    warnings = _unknown_keys() + warnings
    for row in warnings:
        row["node"] = _node(row["file"], settings)
    model.update(path=path, settings=settings, warnings=warnings)
    flagged = {row["node"] for row in warnings if row["node"]}
    if "departure_mode" in flagged:
        flagged.add("logsums")
    if flagged:
        diagram += "\n  classDef warning fill:#f4723040,stroke:#f47230,stroke-width:3px"
        diagram += f"\n  class {','.join(sorted(flagged))} warning"
    return json.dumps({"diagram": diagram, "warnings": _warnings(warnings, links=True), "nodes": nodes})


def tree(purpose: str) -> str:
    """The departure time and mode choice tree of a purpose, as Mermaid"""
    return str(choice_tree(model["path"], purpose))


def panel(node: str) -> str:
    """The HTML of a node's panel"""
    node = "departure_mode" if node == "logsums" else node
    about = f"../files/{charts.PAGES[node]}.html" if node in charts.PAGES else "../files/outputs.html#trips"
    body = [f"<h2>{TITLES.get(node, node.replace('_', ' ').capitalize())}</h2>"]
    body.append(f'<p><a href="{about}" target="_blank">About this file</a></p>')
    body.append(_warnings([row for row in model["warnings"] if row["node"] == node]))
    if node in NOT_READ:
        body.append(f"<p>{NOT_READ[node]}</p>")
    elif node == "settings":
        body.append(_settings())
    elif node == "landuse":
        body.append(_landuse())
    elif node == "centroids":
        body.append(_centroids())
    else:
        if node == "departure_mode":
            options = "".join(f'<option value="{p}">{p.replace("_", " ")}</option>' for p in model["settings"].purposes)
            body.append(
                '<h3>Choice tree</h3><label>Purpose <select class="form-select d-inline-block w-auto ms-1">'
                f'{options}</select></label><div class="explore-tree"></div>'
            )
        figures = "".join(_figure(title, chart(model["path"])) for title, chart in CHARTS[node])
        body.append(f'<div class="explore-charts">{figures}</div>')
        body.append(_coefficients(node))
    return "".join(body)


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
    return "departure_mode" if name.endswith(".csv") else None  # the departure shifts by person type


def _warnings(rows: list[dict], links: bool = False) -> str:
    items = []
    for row in rows:
        file, key, value, message = (html.escape(charts.text(row[k])) for k in ("file", "key", "value", "message"))
        item = f"<code>{file}</code> <code>{key}</code> = {value}: {message}"
        if links and row["node"]:
            item = f'<a class="alert-link fw-normal text-decoration-underline" href="#{row["node"]}">{item}</a>'
        items.append(f"<li>{item}</li>")
    if items:
        head = f"<strong>{len(items)} warning{'s' * (len(items) > 1)}</strong>"
        close = '<button type="button" class="btn-close" data-bs-dismiss="alert" aria-label="Close"></button>'
        style = "alert alert-warning alert-dismissible fade show"
        return f'<div class="{style}">{head}<ul class="mb-0">{"".join(items)}</ul>{close}</div>'
    return '<div class="alert alert-success">The checks found no warnings.</div>' if links else ""


def _figure(title: str, figure) -> str:
    buffer = io.StringIO()
    with plt.rc_context({"svg.fonttype": "none"}):
        figure.savefig(buffer, format="svg", bbox_inches="tight")
    plt.close(figure)
    svg = buffer.getvalue()
    return f"<figure><figcaption>{title}</figcaption>{svg[svg.index('<svg') :]}</figure>"


def _table(header: list, rows: list, labels: int = 1, code: bool = False) -> str:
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


def _parameters(columns: dict[str, dict], label: str = "parameter", missing=0.0) -> str:
    """One row per parameter and one column per nested mapping"""
    return _table([label, *columns], charts.by_column(columns, missing), code=True)


def _coefficients(node: str) -> str:
    """The values of a coefficient file, by purpose where the file has purposes"""
    settings = model["settings"]
    text = (settings.coefficients_folder / f"{node}.yml").read_text(encoding="utf-8")
    f = yaml.safe_load(text) or {}
    purposes = settings.purposes

    def merged(section: dict | None, names=purposes) -> dict:
        return {purpose: _merge_purpose(section or {}, purpose) for purpose in names}

    if node == "work_location":
        commute = dict(f["commute"])
        sizes = commute.pop("sector_size")
        home = dict(f.get("work_from_home") or {})
        hybrid = home.pop("hybrid", None) or {}
        tables = [
            ("Work from home: full time, and each hybrid tier", _parameters({"home": home, **hybrid}, "term")),
            ("Commute", _parameters({"value": commute}, missing=None)),
            ("Size terms by sector", _parameters(sizes, "column")),
            ("Shadow pricing", _parameters({"value": f["shadow_pricing"]}, missing=None)),
        ]
    elif node == "school_location":
        tables = [("By level", _parameters(f["levels"]))]
        tables.append(("Shadow pricing", _parameters({"value": f["shadow_pricing"]})))
    elif node == "car_ownership":
        sections = ("terms", "household_columns", "zone_columns")
        rows = [(name, *values) for section in sections for name, values in (f.get(section) or {}).items()]
        tables = [("", _table(["term", "0 cars", "1 car", "2 cars", "3+ cars"], rows, code=True))]
    elif node == "tour_frequency":
        tables = [("By purpose", _parameters(merged(f)))]
    elif node == "tour_destination":
        others = [p for p, usual in zip(purposes, settings.usual_location, strict=True) if usual is None]
        tables = [("By purpose", _parameters(merged(f, others)))]
    elif node == "departure_mode":
        values = charts.time_values(model["path"])
        rows = [(term, *row) for term, row in zip(values.index, values.to_numpy().tolist(), strict=True)]
        tables = [
            ("Values of time", _table(["term", *values.columns], rows, code=True)),
            ("Nesting", _parameters(merged(f.get("nesting")))),
            ("Utility", _parameters(merged(f.get("utility")), "term")),
            (
                "Constants: no car, fewer cars than adults, a car per adult",
                _parameters(merged(f.get("constants")), "mode", [0.0] * 3),
            ),
            ("Person and household columns", _parameters(f.get("person_columns") or {}, "column")),
        ]
    else:
        location = f.get("location") or {}
        tables = [
            ("Frequency: no stop, outbound, return, both", _parameters(merged(f.get("frequency")), "term", [0.0] * 4)),
            ("Stop location impedance", _parameters({"value": location.get("impedance") or {}})),
            ("Stop location size terms", _parameters(location.get("size") or {}, "column")),
        ]
    return "".join(f"<h3>{title}</h3>{table}" if title else table for title, table in tables)


def _settings() -> str:
    s = model["settings"]
    periods = [(p.name, f"{p.start:02d}:00", p.transit_period) for p in s.periods]
    purposes = list(zip(s.purposes, s.usual_location, s._purpose_codes.tolist(), s._max_tours.tolist(), strict=True))
    lines = [
        f"<p><strong>School levels:</strong> {html.escape(', '.join(map(str, s.school_levels)))}</p>",
        _modes(s._mode_table),
        "<h3>Purposes</h3>",
        _table(["purpose", "usual_location", "code", "max_tours"], purposes, labels=2),
        "<h3>Person types</h3>",
        _person_types(s),
        "<h3>Periods</h3>",
        _table(["period", "starts at", "transit_period"], periods, labels=2),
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
        f"<h3>Modes</h3>{_table([*header, 'max_km'], modes, labels=6, code=True)}"
        f"<h3>Nests</h3>{_table(['nest', 'parent', 'code'], nests, labels=2, code=True)}"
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
    return names + _table(["type", "rule: the first that applies"], rows, labels=2)


def _landuse() -> str:
    landuse = LandUse.read(model["settings"].landuse_sources)
    totals = [(name, float(values.sum())) for name, values in landuse.columns.items()]
    return f"<p>{len(landuse.zone_ids)} zones.</p>" + _table(["column", "total"], totals, code=True)


def _centroids() -> str:
    settings = model["settings"]
    table = read_table(settings.centroids_path, ("centroid_id",), "inputs.centroids")
    if len(table) <= 20:
        return _table(list(table.columns), list(table.itertuples(index=False, name=None)))
    zones = LandUse.read(settings.landuse_sources).zone_ids
    stations = read_centroids(settings.centroids_path, zones, settings._mode_table, settings.file)[1]
    counts = ", ".join(f"{serves.sum()} {mode.replace('_', ' ')}" for mode, serves in stations.serves.items())
    return f"<p>{len(table)} centroids besides the zones{f': {counts}' if counts else ''}.</p>"
