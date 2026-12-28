"""The charts of a model's parameters, drawn by the Model files pages and by the Explore page in the browser.

Each view takes a settings file and returns a matplotlib figure, or a DataFrame for a table. The module imports only
what the browser has: matplotlib, numpy, pandas and simpletour's file-reading modules.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from simpletour import _forms
from simpletour import _terms as terms
from simpletour._checks import DRIVER_KINDS
from simpletour._views import _read, departure_shares, distance_decay, values_of_time

# The Model files page of each node of `model_diagram`; the trips have none
PAGES = {
    "settings": "settings",
    "landuse": "landuse",
    "households": "households",
    "persons": "persons",
    "centroids": "centroids",
    "skims": "skims",
    "logsums": "departure-mode",
    "work_location": "work-location",
    "school_location": "school-location",
    "car_ownership": "car-ownership",
    "tour_frequency": "tour-frequency",
    "tour_destination": "tour-destination",
    "departure_mode": "departure-mode",
    "stops": "stops",
    "out_of_home": "out-of-home",
    "assignment": "../setup",  # the example's run module
}


# Tables


def text(value) -> str:
    if value is None:
        return "–"
    if isinstance(value, list):
        return ", ".join(text(v) for v in value)
    if isinstance(value, dict):
        return ", ".join(f"{k}: {text(v)}" for k, v in value.items())
    if isinstance(value, float | np.floating):
        if np.isnan(value):
            return "–"
        return f"{value:.0f}" if value.is_integer() or abs(value) >= 10_000 else f"{value:.4g}"
    return str(value)


def flatten(node: dict, prefix: str = ""):
    for key, value in node.items():
        if isinstance(value, dict):
            yield from flatten(value, f"{prefix}{key}.")
        else:
            yield f"{prefix}{key}", value


def by_column(columns: dict[str, dict], missing=None) -> list[tuple]:
    """Rows of one parameter and its value in each nested mapping; `missing` for a parameter a mapping lacks"""
    flat = {name: dict(flatten(node)) for name, node in columns.items()}
    keys = list(dict.fromkeys(key for values in flat.values() for key in values))
    return [(key, *(values.get(key, missing) for values in flat.values())) for key in keys]


# Figures, in the style of the benchmarks page

SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17")  # categorical colours, in order
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SEQUENTIAL = LinearSegmentedColormap.from_list("blues", ["#eaf2fc", "#84b9f3", "#257de0", "#0e3d7e"])
DIVERGING = LinearSegmentedColormap.from_list("orange_blue", ["#a94a14", "#f47230", "#efefef", "#257de0", "#0e3d7e"])


def subplots(*args, **kwargs):
    """`plt.subplots` in the style of the benchmarks page"""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Segoe UI", "DejaVu Sans"],
            "font.size": 8.5,
            "text.color": INK,
            "axes.labelcolor": MUTED,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.edgecolor": AXIS,
            "axes.titlesize": 9,
            "axes.titlelocation": "left",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "lines.linewidth": 2,
            "legend.frameon": False,
            "figure.constrained_layout.use": True,
        }
    )
    return plt.subplots(*args, **kwargs)


def _ink(colour: tuple) -> str:
    """The text colour that reads on a fill"""
    return INK if np.dot(colour[:3], (0.299, 0.587, 0.114)) > 0.47 else "white"


def heatmap(ax, values: pd.DataFrame, colours: pd.DataFrame | None = None, limit=None, cmap=DIVERGING, fmt="{:.2f}"):
    """A table as coloured cells with their values, and a dash for NaN

    The colours follow `colours`, the values by default, from -`limit` to `limit`, or from 0 with `SEQUENTIAL`.
    """
    colours = values if colours is None else colours
    limit = limit or np.nanmax(np.abs(colours.to_numpy(float))) or 1
    norm = Normalize(-limit if cmap is DIVERGING else 0, limit)
    ax.pcolormesh(np.ma.masked_invalid(colours.to_numpy(float)), cmap=cmap, norm=norm, edgecolors="white", lw=2)
    for (i, j), value in np.ndenumerate(values.to_numpy(float)):
        label, colour = ("–", MUTED) if np.isnan(value) else (fmt.format(value), _ink(cmap(norm(colours.iat[i, j]))))
        ax.text(j + 0.5, i + 0.5, label, ha="center", va="center", color=colour, fontsize=8)
    ax.set_xticks(np.arange(values.shape[1]) + 0.5, values.columns)
    ax.set_yticks(np.arange(values.shape[0]) + 0.5, values.index)
    ax.set_ylim(values.shape[0], 0)
    ax.tick_params(length=0)
    ax.grid(False)
    ax.spines[:].set_visible(False)


def stacked_bars(ax, shares: pd.DataFrame):
    """A bar per row, split into the shares of its columns"""
    rows, left = np.arange(len(shares)), np.zeros(len(shares))
    for i, (name, values) in enumerate(shares.items()):
        colour = SERIES[i % len(SERIES)]
        bars = ax.barh(rows, values, left=left, height=0.7, color=colour, label=name, edgecolor="white", lw=1.5)
        labels = [f"{value:.0%}" if value >= 0.095 else "" for value in values]
        ax.bar_label(bars, labels, label_type="center", color=_ink(bars[0].get_facecolor()), fontsize=8)
        left += values
    ax.set_yticks(rows, shares.index)
    ax.set_ylim(len(shares) - 0.5, -0.5)
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.tick_params(axis="y", length=0)
    ax.grid(False)


def decay_plot(decay: pd.DataFrame) -> Figure:
    """A line for each column of `distance_decay`"""
    fig, ax = subplots(figsize=(8, 3))
    for i, (name, values) in enumerate(decay.items()):
        style = ("-", "--", "-", "-")[i % 4]
        ax.plot(decay.index, values, color=SERIES[i % len(SERIES)], linestyle=style, label=name)
    top = 1.02 * max(1.0, np.nanmax(decay.where(np.isfinite(decay)).to_numpy()))  # above 1 where a form rises
    ax.set(xlabel="road distance (km)", ylabel="factor on a zone's odds", xlim=(0, decay.index[-1]), ylim=(0, top))
    if decay.shape[1] > 1:
        ax.legend()
    return fig


# The views of each coefficient file


def _spaced(names) -> list[str]:
    return [name.replace("_", " ") for name in names]


def work_decay(settings_path: str | Path) -> Figure:
    return decay_plot(distance_decay(settings_path, np.linspace(0, 20, 201))[["work"]])


def work_size_terms(settings_path: str | Path) -> Figure:
    _, _, coefficients = _read(settings_path)
    sizes = pd.DataFrame(coefficients.work_location["commute"]["sector_size"]).T
    fig, ax = subplots(figsize=(6.5, 2.4))
    heatmap(ax, sizes, cmap=SEQUENTIAL, fmt="{:.3g}")
    return fig


def school_decay(settings_path: str | Path) -> Figure:
    _, _, coefficients = _read(settings_path)
    levels = coefficients.school_location["levels"]
    decay = distance_decay(settings_path, np.linspace(0, 20, 201))[list(levels)]
    names = {level: f"{level} (logsum {levels[level]['logsum']:g})" for level in levels}
    return decay_plot(decay.rename(columns=names))


def car_ownership(settings_path: str | Path) -> Figure:
    """The coefficients by number of cars, without the terms that are zero for every number"""
    _, _, coefficients = _read(settings_path)
    f = coefficients.car_ownership
    values = {}
    for name, term in {**f["terms"], **f["household_columns"], **f["zone_columns"]}.items():
        if name == "constant":
            values[name] = term
        else:  # a row per coefficient of a term that isn't linear
            for key, coefficient in zip(_forms.suffixes(term), _forms.coefficients(term), strict=True):
                values[f"{name}.{key}" if key else name] = coefficient
    table = pd.DataFrame(values, index=["0 cars", "1 car", "2 cars", "3+ cars"]).T
    table = table[(table != 0).any(axis=1)]
    fig, ax = subplots(figsize=(6, 0.4 * len(table) + 0.5))
    heatmap(ax, table, colours=table.div(table.abs().max(axis=1), axis=0), limit=1, fmt="{:.3g}")
    return fig


def tour_frequency(settings_path: str | Path) -> Figure:
    """The person type shifts and the constants of each purpose's chain"""
    settings, _, coefficients = _read(settings_path)
    entries = coefficients.tour_frequency
    rows = _spaced(entries)
    shifts = pd.DataFrame(
        [[entry["person_type"][t] for t in settings.person_types] for entry in entries.values()],
        index=rows,
        columns=_spaced(settings.person_types),
    )
    chains = [entry["constant"] for entry in entries.values()]
    max_tours = settings._max_tours.tolist()
    constants = pd.DataFrame(
        [
            [chain[min(k, len(chain) - 1)] if k < most else np.nan for k in range(max(max_tours))]
            for chain, most in zip(chains, max_tours, strict=True)
        ],
        index=rows,
        columns=[f"tour {k + 1}" for k in range(max(max_tours))],
    )
    widths = [len(settings.person_types), len(constants.columns)]
    fig, axes = subplots(1, 2, figsize=(8, 3.3), sharey=True, width_ratios=widths)
    for ax, values, title in zip(axes, (shifts, constants), ("person type shifts", "constants"), strict=True):
        heatmap(ax, values)
        ax.set_title(title)
        ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    return fig


def destination_decay(settings_path: str | Path) -> Figure:
    _, _, coefficients = _read(settings_path)
    decay = distance_decay(settings_path, np.linspace(0, 20, 201))[list(coefficients.tour_destination)]
    return decay_plot(decay.rename(columns=lambda purpose: purpose.replace("_", " ")))


def destination_size_terms(settings_path: str | Path) -> Figure:
    """The share of each land-use column in the size term of each purpose, over all zones"""
    _, landuse, coefficients = _read(settings_path)
    totals = {name: values.sum() for name, values in landuse.columns.items()}
    # the coefficients of size_form: separate have no shares
    entries = {p: e for p, e in coefficients.tour_destination.items() if e["size_form"] != "separate"}
    parts = pd.DataFrame({p: {c: w * totals[c] for c, w in e["size"].items()} for p, e in entries.items()}).T
    parts = parts.fillna(0.0)
    parts.index = _spaced(entries)
    fig, ax = subplots(figsize=(8, 2.6))
    stacked_bars(ax, parts.div(parts.sum(axis=1), axis=0))
    fig.legend(loc="outside upper left", ncols=min(len(parts.columns), len(SERIES)))
    return fig


def departure_hours(settings_path: str | Path) -> Figure:
    """The share of each purpose's tours by outbound and return hour, from the departure terms alone"""
    purposes = _read(settings_path)[0].purposes
    nrows = -(-len(purposes) // 3)
    fig, axes = subplots(nrows, 3, figsize=(8, 2.8 * nrows), sharex=True, sharey=True, squeeze=False)
    for ax, purpose in zip(axes.flat, purposes, strict=False):
        shares = departure_shares(settings_path, purpose)
        ax.imshow(shares, origin="lower", cmap=SEQUENTIAL, vmin=0)
        ax.set_title(f"{purpose.replace('_', ' ')}, up to {np.nanmax(shares):.0%}")
        ax.grid(False)
    hours = [int(hour[:2]) for hour in shares.columns]
    axes[0, 0].set_xticks(range(0, 24, 3), hours[::3])
    axes[0, 0].set_yticks(range(0, 24, 3), hours[::3])
    for ax in axes.flat[len(purposes) :]:
        ax.set_axis_off()
    for column in axes.T:
        drawn = [ax for ax in column if ax.axison]
        if drawn:
            drawn[-1].set_xlabel("return hour")
            drawn[-1].tick_params(labelbottom=True)
    for ax in axes[:, 0]:
        ax.set_ylabel("outbound hour")
    return fig


def time_values(settings_path: str | Path) -> pd.DataFrame:
    """The values of time and the boarding penalty, by term (rows) and purpose (columns), with their units; by purpose
    and income band where the bands' costs differ"""
    values = values_of_time(settings_path)
    if values.index.nlevels > 1:
        values.index = [f"{purpose}, band {band}" for purpose, band in values.index]
    values = values.T
    units = ["minutes" if term.endswith("minutes") else "per hour" for term in values.index]
    return pd.DataFrame(
        {  # no value where the cost has no linear term
            p: [f"{v:.1f} {unit}" if np.isfinite(v) else "–" for v, unit in zip(column, units, strict=True)]
            for p, column in values.items()
        },
        index=values.index,
    )


def mode_constants(settings_path: str | Path) -> Figure:
    """The constant of each mode by purpose, a panel for each car sufficiency"""
    settings, _, coefficients = _read(settings_path)
    table = settings._mode_table
    asc = coefficients.departure_mode.asc  # purpose, sufficiency, mode
    names = _spaced(table.names)
    driven = [name for name, kind in zip(names, table.kind, strict=True) if terms.KINDS[kind] in DRIVER_KINDS]
    fig, axes = subplots(1, 3, figsize=(max(8.0, 1.15 * len(names)), 3), sharey=True)
    titles = ["no car", "fewer cars than adults", "a car per adult"]
    for sufficiency, (ax, title) in enumerate(zip(axes, titles, strict=True)):
        constants = pd.DataFrame(asc[:, sufficiency], index=_spaced(settings.purposes), columns=names)
        if sufficiency == 0:  # not available without a car
            constants[driven] = np.nan
        heatmap(ax, constants, limit=np.abs(asc).max())
        ax.set_title(title)
        ax.set_xticklabels(ax.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")
    return fig


def stop_purposes(settings_path: str | Path) -> Figure:
    """The share of each stop purpose by tour purpose, on the way out and back"""
    settings, _, coefficients = _read(settings_path)
    names = list(settings.purposes)
    fig, axes = subplots(1, 2, figsize=(8, 3.2), sharey=True)
    for ax, leg in zip(axes, ("outbound", "return"), strict=True):
        shares = [coefficients.stops["purpose"][purpose][leg] for purpose in names]
        shares = pd.DataFrame(shares, index=_spaced(names), columns=names).fillna(0.0)
        stacked_bars(ax, shares.rename(columns=lambda p: p.replace("_", " ")))
        ax.set_title(leg)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper left", ncols=len(names))
    return fig


def stop_numbers(settings_path: str | Path) -> Figure:
    """The constant of each stop frequency alternative by tour purpose"""
    _, _, coefficients = _read(settings_path)
    entries = coefficients.stops["frequency"]
    constants = pd.DataFrame(
        [entry["constant"] for entry in entries.values()],
        index=_spaced(entries),
        columns=["none", "outbound", "return", "both"],
    )
    fig, ax = subplots(figsize=(6, 2.6))
    heatmap(ax, constants)
    return fig
