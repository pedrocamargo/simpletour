"""The data of a likelihood, which of its keys are free, its estimation and the files that come back."""

from __future__ import annotations

import copy
import dataclasses
import gc
import re
import shutil
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pandas as pd
import yaml

from simpletour import _calibration, _forms
from simpletour import _terms as terms
from simpletour._data.settings import (
    DEPARTURE_TERMS,
    Coefficients,
    DepartureModeCoefficients,
    Settings,
    load_coefficients,
)
from simpletour.estimation import _by_rows

if TYPE_CHECKING:
    from simpletour._model import DemandModel

TOLERANCE = 1e-4  # of `check_likelihood`, in a log-probability


@dataclass
class EstimationData:
    """What every data function returns.

    A key is a dotted key of the coefficient file, such as `utility.all.walk_time`. The power of a `box_cox` term is a
    key too, that of the term followed by `.power`, such as `distance.walk.power`.

    Attributes
    ----------
    name : str
        The data function, such as `mode_choice`.
    file : str
        The coefficient file, such as `departure_mode`.
    model : DemandModel
        The model of the survey.
    table : pandas.DataFrame
        One row per observation: its `household_id`, and `person_id` and `tour_id` where it is of one, then `choice`,
        `weight` and the columns that the expression reads.
    log_probability : numpy.ndarray
        float64 (n): the engine's ln P of each row's choice at the model's coefficients.
    dropped : dict
        The observations left out, by reason.
    values : dict
        The file's value at every key that the likelihood reads; keys by purpose for every purpose of the data.
    loglike : callable
        The row's log-likelihood as a Biogeme expression of a `Spec`, which reads values only through `spec[key]`.
    finish : callable or None
        More keys to write, from the estimated values, such as the hour terms when `time_scale` moves.
    floors : dict
        The lowest value of a key that the loader accepts, which `Spec.free` gives its betas as a bound.
    """

    name: str
    file: str
    model: DemandModel
    table: pd.DataFrame
    log_probability: np.ndarray
    dropped: dict[str, int]
    values: dict[str, float | list[float]]
    loglike: Callable[[Spec], Any]
    finish: Callable[[dict], dict] | None = None
    floors: dict[str, float] = field(default_factory=dict)
    # Why a place can't leave the file's value
    _needs: dict[str, str] = field(default_factory=dict, repr=False)
    # Puts values into the data of a file that isn't one of purposes' entries, in place: `out_of_home`
    _write: Callable[[dict, dict], dict] | None = field(default=None, repr=False)
    # Of `work_location` and `school_location`: the survey and "work" or the school level, for estimate_usual_location
    _usual: tuple[Any, str] | None = field(default=None, repr=False)
    # The places that are coefficients of the distance and time terms of a location entry: the entry's section, the
    # segment (None: the entry's own), "distance" or "time", and the coefficient's position in the term
    _terms: dict[str, tuple[str, Any, str, int | str]] = field(default_factory=dict, repr=False)
    # Of the table's columns that are box_cox basis functions: the place of the power, and the columns of x + shift (1
    # where the term doesn't enter) whose Box-Cox transforms add up to the column
    _powers: dict[str, tuple[str, list[str]]] = field(default_factory=dict, repr=False)
    # What a survey term of a column and some alternatives multiplies, by the utility that the likelihood adds it to
    _survey: Callable[[str, list[str]], dict[Any, np.ndarray]] | None = field(default=None, repr=False)


def by_alternative(
    values: Callable[[str], np.ndarray], alternatives: dict[str, Any]
) -> Callable[[str, list[str]], dict[Any, np.ndarray]]:
    """`EstimationData._survey` of a likelihood whose alternative `name` has the utility `alternatives[name]`, where
    `values(column)` is the column's value of each row"""

    def of(column: str, names: list[str]) -> dict[Any, np.ndarray]:
        if unknown := [name for name in names if name not in alternatives]:
            raise ValueError(f"unknown alternative {unknown[0]!r}; expected one of {', '.join(alternatives)}")
        x = values(column)
        return {alternatives[name]: x for name in names}

    return of


def _box_cox(x: Any, power: Any) -> Any:
    """(x ** power - 1) / power of x > 0, and ln x at power 0: by its series near 0, where the quotient loses its
    digits. Biogeme's BoxCox has a wrong series there."""
    from biogeme.expressions import Elem, exp, log

    ln = log(x)
    if isinstance(power, (int, float)):
        return ln if power == 0 else (exp(power * ln) - 1) / power
    series = ln * (1 + power * ln / 2 * (1 + power * ln / 3 * (1 + power * ln / 4)))
    return Elem({0: (exp(power * ln) - 1) / power, 1: series}, power * power < 1e-6)


def _element(place: str) -> tuple[str, int | None]:
    """`place[i]` as (place, i), and any other place as (place, None)"""
    match = re.fullmatch(r"(.*)\[(\d+)\]", place)
    return (match[1], int(match[2])) if match else (place, None)


def _purpose_key(file: str, place: str) -> int | None:
    """The position of the purpose among the keys of a place, None for a place that is not by purpose"""
    if file in ("tour_frequency", "tour_destination"):
        return 0
    if file == "out_of_home":  # by purpose at the second key; of `mode`, only its constants, at the fourth
        if place.startswith("mode."):
            return 3 if place.startswith("mode.constant.") else None
        return 1
    of_modes = ("person_columns.", "zone_columns.", "distance.")  # by mode, not by purpose
    return 1 if file == "departure_mode" and not place.startswith(of_modes) else None


def _with_purpose(file: str, place: str, purpose: str) -> str | None:
    """The same place of another purpose or of `all`, None for a place that is not by purpose"""
    at = _purpose_key(file, place)
    if at is None:
        return None
    stem, i = _element(place)  # the purpose may be the last key, before the index
    keys = stem.split(".")
    keys[at] = purpose
    return ".".join(keys) + ("" if i is None else f"[{i}]")


class Spec:
    """What each key of a likelihood holds: the file's number until it is freed or set.

    `spec[key]` is what the key holds now. A key under `all` sets every purpose, and a later call for one purpose
    overrides it for that purpose. The keys are those of the data: a purpose that it doesn't hold raises a ValueError,
    and so does `all` in data of one purpose.

    Parameters
    ----------
    data : EstimationData
        The data whose places the specification fills.
    """

    def __init__(self, data: EstimationData) -> None:
        self._name = data.file
        self._data_name = data.name
        self._day_start = data.model.settings.day_start
        self._floors, self._needs = data.floors, data._needs
        self._powered, self._table, self._survey = data._powers, data.table, data._survey
        self._columns: dict[str, np.ndarray] = {}  # that the survey terms add to the data's table
        self._extras: dict[Any, list[tuple[Any, str]]] = {}  # the beta and column of each, by utility
        self._survey_terms: dict[str, tuple[tuple, Any]] = {}  # the column and alternatives, and the beta, by name
        # Both by element, so that a list and its elements `place[i]` are the same places
        self._file: dict[str, float] = {}
        self._set: dict[str, Any] = {}
        self._size: dict[str, int] = {}  # of the places that hold a list
        self._places: dict[str, None] = {}  # those that were set, in order: the order in which they are written
        for place, value in data.values.items():
            name, i = _element(place)
            if isinstance(value, list):
                self._size[place] = len(value)
                self._file.update({f"{place}[{j}]": v for j, v in enumerate(value)})
            else:
                self._file[place] = value
                if i is not None:
                    self._size[name] = max(i + 1, self._size.get(name, 0))
        # The places that may be named: another purpose's would be written without having been in the likelihood, as
        # would those of the other purposes by `all` in data of one
        stems = {_element(place)[0] for place in data.values}
        purposes = {s.split(".")[at] for s in stems if (at := _purpose_key(self._name, s)) is not None}
        shared = [_with_purpose(self._name, s, "all") for s in stems] if len(purposes) > 1 else []
        self._known = stems.union(s for s in shared if s)
        # A place under `all` that the data lists by purpose only starts at the first purpose's
        self._add_shared(self._file)
        self._add_shared(self._size)

    def _add_shared(self, known: dict[str, Any]) -> None:
        for place, value in list(known.items()):
            shared = _with_purpose(self._name, place, "all")
            if shared and shared not in known:
                known[shared] = value

    def free(
        self, *keys: str, start: float | None = None, lower: float | None = None, upper: float | None = None
    ) -> None:
        """A Beta of its own for each key, named after it, starting at `start` or else at the file's value

        A key that holds a list gets one per element, named `key[i]`. A `time_scale` is also bounded below by the
        file's `lot_scale`. The `.power` of a `box_cox` term is estimated with the other betas, and needs x + shift > 0
        wherever the term enters.
        """
        for key in keys:
            elements = self._elements(key)
            floor = self._floors.get(key)
            low = lower if floor is None else max(floor, lower or floor)
            starts = [self._lookup(self._file, e) if start is None else start for e in elements]
            betas = [self.beta(e, value, low, upper) for e, value in zip(elements, starts, strict=True)]
            self.set(key, betas if key in self._size else betas[0])

    def beta(self, name: str, start: float = 0.0, lower: float | None = None, upper: float | None = None) -> Any:
        """A Biogeme Beta to build expressions with"""
        from biogeme.expressions import Beta

        return Beta(name, float(start), lower, upper, 0)

    def set(self, key: str, value: Any) -> None:
        """Make a key hold a number, an expression of betas, or a list of them"""
        place = key
        elements = self._elements(place)  # a ValueError for a key that the data doesn't have
        values = value if isinstance(value, list | tuple | np.ndarray) else [value] * len(elements)
        for power, shifted in self._powered.values():
            if place in (power, _with_purpose(self._name, power, "all")) and (self._table[shifted] <= 0).any(axis=None):
                x = self._table[shifted]
                raise ValueError(
                    f"{place}: a set or estimated power needs x + shift > 0 wherever its term enters, but it goes down "
                    f"to {x.min(axis=None):g}, in {(x <= 0).any(axis=1).sum()} rows"
                )
        for needs, why in self._needs.items():
            moved = not (isinstance(value, (int, float)) and value == self._file[needs])
            if moved and place in (needs, _with_purpose(self._name, needs, "all")):
                raise ValueError(why)
        replaced = {place, *elements}
        shared = place.split(".")
        if (at := _purpose_key(self._name, place)) is not None and shared[at] == "all":
            for other in [*self._set, *self._places]:
                if _with_purpose(self._name, other, "all") in replaced:
                    self._set.pop(other, None)
                    self._places.pop(other, None)
        for other in replaced:
            self._places.pop(other, None)
        self._set.update(zip(elements, values, strict=True))
        self._places[place] = None

    def survey_term(
        self,
        column: str,
        *alternatives: str | int,
        name: str | None = None,
        start: float = 0.0,
        lower: float | None = None,
        upper: float | None = None,
    ) -> Any:
        """A term of the estimation alone: a beta times a column of the survey, added to the utility of alternatives

        Such as a constant by survey where surveys are pooled. `estimate` reports the beta with the others, `write`
        writes nothing of it and the model has no such term, which is as if the column were 0.

        Parameters
        ----------
        column : str
            A numeric column of the survey's tables: of the tours, for data of tours, of the persons, for data of
            tours or persons, or of the households; the first of these that has it.
        *alternatives : str or int
            Those whose utility the beta enters, once each. `mode_choice`: modes. `departure_time`:
            `out_hour.<clock hour>`, `ret_hour.<clock hour>` and `duration.<hours>`, which enter every hour pair that
            matches one, in the units of the hour terms. `car_ownership`: 0 to 3 cars. `tour_frequency`: the number of
            the tour made, 1 the first. `work_from_home`: `commute`, `home` and the hybrid tiers.
            `tour_destination`, `work_location` and `school_location`: zone ids.
        name : str, optional
            The beta's, by default `survey.<column>.<alternatives>`: no key of the data, and of one term only. The same
            call again, its alternatives in any order, returns the same beta and adds nothing.
        start, lower, upper : float, optional
            As `beta` takes them.

        Returns
        -------
        Expression
            The beta.
        """
        if self._survey is None:
            raise ValueError(f"{self._data_name}: these data take no survey terms")
        if not alternatives:
            raise ValueError(f"survey term of {column!r}: name the alternatives whose utility it enters")
        numbers = (int(a) if isinstance(a, float) and a.is_integer() else a for a in alternatives)
        names = list(dict.fromkeys(map(str, numbers)))
        term = (column, *sorted(names))
        named = (given for given, (had, _) in self._survey_terms.items() if had == term)
        name = name or next(named, f"survey.{column}.{'.'.join(names)}")
        if _element(name)[0] in self._known:
            raise ValueError(f"survey term of {column!r}: {name!r} is a key of the data, whose beta it would share")
        if name in self._survey_terms:
            had, beta = self._survey_terms[name]
            if had != term:
                raise ValueError(f"survey term of {column!r}: the name {name!r} is of another survey term")
            return beta
        added = self._survey(column, names)
        beta = self.beta(name, start, lower, upper)
        self._survey_terms[name] = term, beta
        stored: dict[int, str] = {}  # one column of the table for the utilities that share their values
        for utility, values in added.items():
            if id(values) not in stored:
                stored[id(values)] = f"survey.{len(self._columns)}"
                self._columns[stored[id(values)]] = values
            self._extras.setdefault(utility, []).append((beta, stored[id(values)]))
        return beta

    # What the survey terms add to a utility of the likelihood
    def _extra(self, utility: Any) -> list[Any]:
        from biogeme.expressions import Variable

        return [beta * Variable(column) for beta, column in self._extras.get(utility, ())]

    # What a coefficient multiplies for a column of the table: the Box-Cox at the power, where that is set
    def _variable(self, column: str) -> Any:
        from biogeme.expressions import MultipleSum, Variable

        if column not in self._powered or not self._is_set(self._powered[column][0]):
            return Variable(column)
        place, shifted = self._powered[column]
        power = self._at(place)
        return MultipleSum([_box_cox(Variable(x), power) for x in shifted])

    def __getitem__(self, key: str) -> Any:
        """What the key holds now, a number, an expression or a list of them

        For a key by purpose, the purpose's own if the specification or the file has one, and that of `all` otherwise,
        as the loader merges them.
        """
        return self._at(key)

    def _at(self, place: str) -> Any:
        elements = self._elements(place)
        values = [self._lookup(self._set if self._is_set(e) else self._file, e) for e in elements]
        return values if elements != [place] else values[0]

    def hours(self, purpose: str, out_hour: HourBasis, ret_hour: HourBasis, duration: HourBasis) -> None:
        """Put the 72 hour terms of a purpose on bases

        One beta per column, in units of `time_scale`; the columns that the 300 hour pairs don't identify are fixed at
        0, and each key is `time_scale` times its basis times the betas.

        Parameters
        ----------
        purpose : str
            The purpose of the data; `all` only where the data holds more than one.
        out_hour, ret_hour : HourBasis
            From `piecewise_linear` or `piecewise_constant`, with clock hours, which wrap at the model's `day_start`:
            with `day_start` 3, the knots `[6, 12, 20, 1]` go on to 1 after midnight.
        duration : HourBasis
            The same, of the hours away, from 0.
        """
        self._hours(f"departure.{purpose}", purpose, out_hour, ret_hour, duration)

    def mode_hours(
        self, purpose: str, mode: str, out_hour: HourBasis, ret_hour: HourBasis, duration: HourBasis
    ) -> None:
        """Put the 72 shifts of the hour terms of one of a purpose's modes, `mode_departure.<purpose>.<mode>`, on bases

        As `hours` does the purpose's terms. Leave at least one mode of the data without shifts, or they aren't
        identified.

        Parameters
        ----------
        purpose : str
            The purpose of the data.
        mode : str
            A mode of the data.
        out_hour, ret_hour, duration : HourBasis
            As `hours` takes them.
        """
        self._hours(f"mode_departure.{purpose}.{mode}", purpose, out_hour, ret_hour, duration)

    def _hours(self, stem: str, purpose: str, out_hour: HourBasis, ret_hour: HourBasis, duration: HourBasis) -> None:
        out, ret = np.triu_indices(terms.HOURS)
        bases = {
            "out_hour": (out_hour.values(self._day_start), out),
            "ret_hour": (ret_hour.values(self._day_start), ret),
            "duration": (duration.values(), ret - out),
        }
        used = np.ones((len(out), 1))  # the constant, which no column may repeat
        time_scale = self._at(f"nesting.{purpose}.time_scale")
        for term, (basis, hour) in bases.items():
            betas = {}
            for k in range(basis.shape[1]):
                candidate = np.column_stack([used, basis[hour, k]])
                if np.linalg.matrix_rank(candidate) > used.shape[1]:
                    used = candidate
                    betas[k] = self.beta(f"{stem}.{term}.{k}")
            values = []
            for row in basis:
                parts = [float(row[k]) * beta for k, beta in betas.items() if row[k] != 0]
                values.append(time_scale * sum(parts[1:], parts[0]) if parts else 0.0)
            self.set(f"{stem}.{term}", values)

    def _elements(self, place: str) -> list[str]:
        if _element(place)[0] not in self._known:
            known = ", ".join(sorted(self._known))
            raise ValueError(f"{place!r} is not a key of the {self._data_name} data, whose keys are: {known}")
        size = self._size.get(place) or self._size.get(_with_purpose(self._name, place, "all") or "")
        return [f"{place}[{i}]" for i in range(size)] if size else [place]

    def _is_set(self, element: str) -> bool:
        return element in self._set or _with_purpose(self._name, element, "all") in self._set

    def _lookup(self, known: dict, element: str) -> Any:
        if element in known:
            return known[element]
        return known[_with_purpose(self._name, element, "all") or element]


@dataclass
class Result:
    """An estimated specification

    Attributes
    ----------
    estimates : pandas.DataFrame
        The free betas, by name: `value`, `robust_std_err` and `robust_t_stat`.
    values : dict
        Every key that the spec set, at the estimates, and those of the data's `finish`.
    loglike, initial_loglike : float
        The log-likelihood at the estimates and at the starting values.
    observations : int
        The rows of the data.
    converged : bool
        Whether the optimiser converged.
    raw : object
        Biogeme's own results object, or SciPy's `OptimizeResult` of `estimate_usual_location` and of `estimate` with
        `rows_at_a_time`.
    data : EstimationData
        The data, whose model and file `write` takes.
    """

    estimates: pd.DataFrame
    values: dict[str, float | list[float]]
    loglike: float
    initial_loglike: float
    observations: int
    converged: bool
    raw: Any
    data: EstimationData

    def write(self, folder: str | Path) -> None:
        """Write the estimates into the coefficient files of `folder`, and give the model that folder

        Copies the model's coefficient files into `folder` if it has none, then sets each key of `values` in the file
        of the data, with six significant digits; a key under `all` also removes that key from the purposes' own
        entries. A distance or time term of a location choice is written as a whole, and `segments` with all of its
        segments, into the entry of the purpose or level. The files it edits lose their comments. It then loads the
        folder and compares every written key with the loaded coefficients: a difference raises. A write that raises
        leaves the file as it was. A write that succeeds loads the folder into the model (`load_coefficients`), so
        that the next data function reads the estimates.

        The likelihood held the model's coefficients, and the files must hold the same. It raises before writing where
        the two differ in what `calibrate` moves.
        """
        ctx, name, folder = self.data.model._context, self.data.file, Path(folder)
        _, changed, tables = _calibration._current_files(ctx)
        changed |= {Path(table).stem for table in tables}
        if changed:
            raise ValueError(
                f"calibrated coefficients differ between the model and its files in {', '.join(sorted(changed))}: "
                "after `calibrate`, `write_coefficients` to a folder and `load_coefficients` it"
            )
        path = folder / f"{name}.yml"
        settings = dataclasses.replace(ctx.settings, coefficients_folder=folder)
        if self.data._write:
            self._write_sections(folder, settings)
            return
        if not path.is_file():
            shutil.copytree(ctx.settings.coefficients_folder, folder, dirs_exist_ok=True)
        before = load_coefficients(settings, ctx.landuse, population=False)
        purposes = list(before.tour_destination) if name == "tour_destination" else settings.purposes
        raw = _unshared(yaml.safe_load(path.read_text(encoding="utf-8")) or {})
        sizes: dict[str, int] = {}  # the elements of each list that the data reads one by one
        for stem, i in map(_element, self.data.values):
            if i is not None:
                sizes[stem] = max(i + 1, sizes.get(stem, 0))
        written: dict[str, dict] = {}  # the values that must load, by place and element (None: the place itself)
        forms: dict[str, dict] = {}  # the functional forms with estimates, by the place of their term, written whole
        sections: dict[str, dict] = {}  # the location entries with estimated terms
        moved: dict[tuple[str, Any, str], None] = {}  # those terms: section, segment and distance or time
        by_mode: dict[str, Any] = {}  # the modes' shifts of hour terms, which go to their CSV table
        for place, value in self.values.items():
            if place.startswith("mode_departure."):
                by_mode[place] = _six(value)
                continue
            if place in self.data._terms:
                of_section, segment, part, k = self.data._terms[place]
                if of_section not in sections:
                    sections[of_section] = copy.deepcopy(_loaded(before, settings, name, of_section))
                _set_term(sections[of_section], segment, part, k, _six(value))
                moved[of_section, segment, part] = None
                continue
            stem, i = _element(place)
            number = _six(value)
            if found := _form_coefficient(_term_root(before, name), stem):
                term_place, k = found
                if term_place not in forms:
                    forms[term_place] = copy.deepcopy(_loaded(before, settings, name, term_place))
                term = forms[term_place]
                if isinstance(k, str):
                    _forms.set_power(term, k, number)
                    continue
                if i is not None:
                    number, element = list(_forms.coefficients(term)[k]), number
                    number[i] = element
                _forms.set_coefficient(term, k, number)
                continue
            at = _purpose_key(name, stem)
            shared = at is not None and stem.split(".")[at] == "all"
            expanded = [_with_purpose(name, stem, p) or stem for p in purposes] if shared else [stem]
            loaded: Any = None if i is None else _loaded(before, settings, name, expanded[0])  # to start a list from
            size = max((sizes.get(p, 0) for p in expanded), default=0)
            if at is None:
                _put(raw, stem.split("."), number, i, loaded, size)
            else:
                keys = stem.split(".")
                section = _child(raw, keys[0]) if at else raw
                if not section:  # without `all`, a section with entries needs one for every purpose
                    section["all"] = {}
                path_keys = keys[at + 1 :]
                in_all = _get(section.get("all"), path_keys)
                if shared and i is not None:
                    # into each purpose's own list: those without one may not start from the same
                    for purpose, concrete in zip(purposes, expanded, strict=True):
                        start = _loaded(before, settings, name, concrete)
                        _put(_child(section, purpose), path_keys, number, i, start, size, in_all)
                else:
                    _put(_child(section, keys[at]), path_keys, number, i, loaded, size, in_all)
                if shared and i is None:
                    for purpose, own in section.items():
                        if purpose != "all" and _get(own, path_keys) is not None:
                            del _get(own, path_keys[:-1])[_key(path_keys[-1])]
            for concrete in expanded:
                expected = written.setdefault(concrete, {})
                if i is None:  # the place as a whole, in place of what was written before
                    expected.clear()
                    expected.update(enumerate(number) if isinstance(number, list) else [(None, number)])
                else:
                    if None in expected:  # one number for a list, such as the cost of every income band
                        expected.update(dict.fromkeys(range(len(loaded)), expected.pop(None)))
                    expected[i] = number
        for place, term in forms.items():  # as a whole, with its form
            if name == "tour_frequency" and not raw:
                raw["all"] = {}
            _put(raw, place.split("."), _forms.plain(term), None, None, 0)
        for of_section, segment, part in moved:
            node = raw
            for key in of_section.split("."):
                node = _child(node, key)
            entry = sections[of_section]
            if segment is None:
                node[part] = _forms.plain(entry[part]) if isinstance(entry[part], dict) else entry[part]
            else:
                node["segments"] = _calibration._plain_segments(entry["segments"])
        originals = {path: path.read_bytes()}
        if by_mode:
            table_name = raw.get("mode_departure")
            _set_shifts(before.departure_mode, settings, by_mode)
            shifts = _calibration.mode_shift_table(settings, before.departure_mode, table_name)
            raw["mode_departure"] = table_name = table_name or "mode_departure.csv"
            table = folder / table_name.replace("\\", "/")
            originals[table] = table.read_bytes() if table.is_file() else None
            shifts.to_csv(table, index=False)
        path.write_text(yaml.safe_dump(raw, sort_keys=False, default_flow_style=None, width=120), encoding="utf-8")
        try:
            after = load_coefficients(settings, ctx.landuse)
            if by_mode:
                for term in DEPARTURE_TERMS:
                    loaded, expected = (getattr(c.departure_mode, f"{term}_mode") for c in (after, before))
                    if not np.allclose(loaded, expected, rtol=1e-12, atol=0):
                        raise ValueError(f"{table.name}: the {term} shifts don't load as written")
            for place, expected in written.items():
                loaded = np.asarray(_loaded(after, settings, name, place))
                for i, number in expected.items():
                    if not np.all((loaded if i is None else loaded[i]) == number):
                        raise ValueError(f"{path.name}: {place} loads as {loaded}, not as written: {expected}")
            for place, term in forms.items():
                loaded = _loaded(after, settings, name, place)
                if _forms.plain(loaded) != _forms.plain(term):
                    raise ValueError(f"{path.name}: {place} loads as {loaded}, not as written: {term}")
            for of_section, segment, part in moved:
                expected = _term(sections[of_section], segment, part)
                if (loaded := _term(_loaded(after, settings, name, of_section), segment, part)) != expected:
                    raise ValueError(f"{path.name}: {of_section}.{part} loads as {loaded}, not as written: {expected}")
        except Exception:
            for file, original in originals.items():  # the folder loads again
                if original is None:
                    file.unlink()
                else:
                    file.write_bytes(original)
            raise
        self.data.model.load_coefficients(folder)

    # `write` of a file that may be missing, and whose values its data puts
    def _write_sections(self, folder: Path, settings: Settings) -> None:
        ctx, name = self.data.model._context, self.data.file
        path, own = folder / f"{name}.yml", ctx.settings.coefficients_folder / f"{name}.yml"
        if not (folder.is_dir() and any(folder.iterdir())):
            shutil.copytree(ctx.settings.coefficients_folder, folder, dirs_exist_ok=True)
        elif not path.is_file() and own.is_file():
            shutil.copy(own, path)
        original = path.read_bytes() if path.is_file() else None
        raw = _unshared(yaml.safe_load(original) or {}) if original else {}
        assert self.data._write is not None
        written = self.data._write(raw, {place: _six(value) for place, value in self.values.items()})
        text = yaml.safe_dump(_unshared(raw), sort_keys=False, default_flow_style=None, width=120)  # no aliases
        path.write_text(text, encoding="utf-8")
        try:
            loaded = getattr(load_coefficients(settings, ctx.landuse), name)
            for keys, term in written.items():
                if keys[0] not in ("number", "destination"):  # the others aren't loaded as the file holds them
                    continue
                node = loaded
                for key in keys:
                    node = node[key]
                if (_forms.plain(node) if isinstance(node, dict) else node) != _forms.plain(term):
                    raise ValueError(f"{path.name}: {'.'.join(keys)} loads as {node}, not as written: {term}")
        except Exception:  # the folder loads again
            if original is None:
                path.unlink()
            else:
                path.write_bytes(original)
            raise
        self.data.model.load_coefficients(folder)


def _set_shifts(coefficients: DepartureModeCoefficients, settings: Settings, values: dict[str, Any]) -> None:
    """Put the values of the keys `mode_departure.<purpose>.<mode>.<term>[k]` in the arrays"""
    for place, value in values.items():
        _, purpose, mode, term = place.split(".")
        term, i = _element(term)
        at = (settings.purposes.index(purpose), settings._mode_table.names.index(mode), slice(None) if i is None else i)
        getattr(coefficients, f"{term}_mode")[at] = value


def _six(value: Any) -> Any:
    """A number or a list of numbers with six significant digits"""
    return [_six(v) for v in value] if isinstance(value, list) else float(f"{value:.6g}")


def _unshared(node: Any) -> Any:
    """A copy in which no two places share a dict or list, as YAML aliases make them: writing one changes no other"""
    if isinstance(node, dict):
        return {key: _unshared(value) for key, value in node.items()}
    return [_unshared(value) for value in node] if isinstance(node, list) else node


def _key(key: str) -> str | int:
    return int(key) if key.isdigit() else key  # the zone ids of `zone_constants`


def _child(node: dict, key: str) -> dict:
    if node.get(_key(key)) is None:
        node[_key(key)] = {}
    return node[_key(key)]


def _get(node: Any, keys: list[str]) -> Any:
    for key in keys:
        node = node.get(_key(key)) if node else None
    return node


def _put(entry: dict, keys: list[str], number: Any, i: int | None, loaded: Any, size: int, shared: Any = None) -> None:
    """Set a value, or element `i` of its list, which starts as the entry's own, that of `all` or the loaded one"""
    for key in keys[:-1]:
        entry = _child(entry, key)
    key = _key(keys[-1])
    if i is None:
        entry[key] = number
        return
    values = entry.get(key, shared)
    values = loaded if values is None else values
    values = values["value"] if isinstance(values, dict) else values  # {form: linear, value: ...}
    values = list(values) if isinstance(values, list) else [values] * len(loaded)
    # a last value that repeats, as of the tour frequency constants, is spelled out as far as the data reads
    values += values[-1:] * (max(size, i + 1) - len(values))
    values[i] = number
    entry[key] = values


def _form(node: Any) -> str | None:
    """The form of a node of the loaded coefficients that is a term, None of any other"""
    form = node.get("form") if isinstance(node, dict) else None
    return form if isinstance(form, str) else None


def _term_root(coefficients: Coefficients, file: str) -> Any:
    """The loaded coefficients of a file that the places of its terms start from"""
    if file == "departure_mode":
        departure = coefficients.departure_mode
        of_modes = {"person_columns": departure.person_columns, "zone_columns": departure.zone_columns}
        return of_modes | {"distance": departure.distance}
    return getattr(coefficients, file)


def _form_coefficient(node: Any, place: str) -> tuple[str, int | str] | None:
    """For a coefficient of a functional form, the place of its term and its position among the term's coefficients, or
    for a power its suffix (`_forms.powers`); None for other places, among them the linear terms"""
    keys = place.split(".")
    for j, key in enumerate(keys):
        if isinstance(node, dict) and _form(node) not in (None, "linear"):
            suffix = ".".join(keys[j:])
            of_term = suffix if suffix in _forms.powers(node) else _forms.suffixes(node).index(suffix)
            return ".".join(keys[:j]), of_term
        node = node.get(key, node.get(_key(key))) if isinstance(node, dict) else None
    return None


def _term(entry: dict, segment: Any, part: str) -> Any:
    """The distance or time term (`part`) of a location entry, or of one of its segments; same_district is a number"""
    return entry[part] if segment is None else entry["segments"]["values"][segment][part]


def _set_term(entry: dict, segment: Any, part: str, k: int | str, value: Any) -> None:
    """Set coefficient `k` of a term of a location entry, or of one of its segments, as `_term` gives it; a str `k` is
    the suffix of a power"""
    own = entry if segment is None else entry["segments"]["values"][segment]
    if isinstance(k, str):
        _forms.set_power(own[part], k, value)
    elif isinstance(own[part], dict):
        _forms.set_coefficient(own[part], k, value)
    else:
        own[part] = value


def _loaded(coefficients: Coefficients, settings: Settings, file: str, place: str) -> Any:
    """The loaded value of a place that is not under `all`: a number, a list or the term of a functional form"""
    keys = place.split(".")
    if found := _form_coefficient(_term_root(coefficients, file), place):
        term, k = found
        return _forms.coefficients(_loaded(coefficients, settings, file, term))[cast("int", k)]
    if file != "departure_mode" or keys[0] in ("person_columns", "zone_columns", "distance"):
        node: Any = _term_root(coefficients, file)
        for key in keys:
            node = node[key] if key in node else node[_key(key)]
        return node["value"] if _form(node) == "linear" else node  # a linear term is at the place of its coefficient
    departure = coefficients.departure_mode
    section, first, *rest = keys
    r = settings.purposes.index(first)
    if section == "utility" and rest[0] == "cost":
        return np.broadcast_to(departure.cost_by_band[r], len(settings.income_bands) + 1).tolist()
    if section == "utility":
        value = departure.mode_terms[r, terms.MODE_TERMS.index(rest[0])]
    elif section == "constants":
        value = departure.asc[r, :, settings._mode_table.names.index(rest[0])]
    elif rest[0] == "nest_scale":
        value = departure.nest_scale[r, settings._mode_table.nests.index(rest[1])]
    else:  # time_scale, lot_scale and the hour terms
        value = getattr(departure, rest[0])[r]
    return value.tolist()


@dataclass(frozen=True)
class HourBasis:
    """A basis of 24 hour terms, from `piecewise_linear` or `piecewise_constant`"""

    hours: tuple[int, ...]  # the knots or the starts of the blocks
    linear: bool

    def values(self, start: int = 0) -> np.ndarray:
        """float64 (24, columns): row i is hour `(start + i) % 24`; the hours wrap at `start`, and must increase"""
        hours = (np.asarray(self.hours) - start) % terms.HOURS
        if not (len(hours) and np.all(np.diff(hours) > 0)):
            raise ValueError(f"the hours of a basis must increase from {start}, wrapping at 24, got {list(self.hours)}")
        if self.linear:
            return np.column_stack([np.interp(np.arange(terms.HOURS), hours, row) for row in np.eye(len(hours))])
        # hours before the first start are of the last block, which goes around the day
        return np.eye(len(hours))[np.searchsorted(hours, np.arange(terms.HOURS), side="right") - 1]


def piecewise_linear(knots: Sequence[int]) -> HourBasis:
    """A piecewise linear basis of the hour terms with these knots, for `Spec.hours`

    Flat before the first knot and after the last. The knots of departure and return are clock hours.
    """
    return HourBasis(tuple(int(k) for k in knots), linear=True)


def piecewise_constant(starts: Sequence[int]) -> HourBasis:
    """A basis of the hour terms by blocks of hours that begin at `starts`, for `Spec.hours`

    The last block goes on to the first start. The starts of departure and return are clock hours.
    """
    return HourBasis(tuple(int(k) for k in starts), linear=False)


def _biogeme_object(data: EstimationData, formulas: dict[str, Any], table: pd.DataFrame) -> Any:
    from biogeme.biogeme import BIOGEME
    from biogeme.database import Database
    from biogeme.parameters import Parameters

    constructor: Any = BIOGEME  # its stub declares only the parameters
    estimator = constructor(
        Database(data.name, table),
        formulas,
        parameters=Parameters(),  # in memory: Biogeme writes no files
        generate_html=False,
        generate_yaml=False,
        save_iterations=False,
        second_derivatives=0.0,  # quasi-Newton iterations; the Hessian only for the standard errors
    )
    estimator.model_name = data.name
    return estimator


def check_likelihood(data: EstimationData, *, rows_at_a_time: int | None = None) -> float:
    """The largest difference between the log-likelihood at the file's values and the engine's `log_probability`

    The legs are single precision in the kernel, so the tolerance of `estimate` is 1e-4. `rows_at_a_time` evaluates
    that many rows at a time rather than all at once, as in `estimate`.
    """
    table = data.table if rows_at_a_time is None else data.table.iloc[:1]
    estimator = _biogeme_object(data, {"log_like": data.loglike(Spec(data))}, table)
    # a likelihood's own betas, such as the district constants, are at their starting values
    if rows_at_a_time is None:
        simulated = estimator.simulate(estimator.expressions_registry.free_betas_init_values)["log_like"].to_numpy()
        del estimator
        gc.collect()  # it holds a float64 copy of the table, in a reference cycle
    else:
        simulated = _by_rows.log_likelihoods(estimator, data.table, rows_at_a_time)
    return float(np.max(np.abs(simulated - data.log_probability)))


def to_biogeme(data: EstimationData, spec: Spec) -> Any:
    """The `BIOGEME` object of a specification, without running it, for Biogeme's own options"""
    from biogeme.expressions import Variable

    formulas = {"log_like": data.loglike(spec), "weight": Variable("weight")}
    return _biogeme_object(data, formulas, _with_columns(spec, data.table.assign(weight=_weights(data))))


def _with_columns(spec: Spec, table: pd.DataFrame) -> pd.DataFrame:
    """`table` and the columns that the survey terms and the likelihood added to the spec"""
    if not spec._columns:
        return table
    return pd.concat([table, pd.DataFrame(spec._columns, index=table.index)], axis=1)


def _weights(data: EstimationData) -> pd.Series:
    """Of mean 1: the standard errors are those of the observations, whatever the weights add up to"""
    return data.table["weight"] / data.table["weight"].mean()


def _values(spec: Spec, betas: dict[str, float]) -> dict[str, float | list[float]]:
    """What every place that the spec set holds at these values of the betas"""
    from biogeme.expressions import Expression

    def number(value: Any) -> float:
        if isinstance(value, Expression):
            value.change_init_values(betas)
            value = value.get_value()
        return float(value)

    values: dict[str, float | list[float]] = {}
    for place in spec._places:
        held = spec._at(place)
        values[place] = [number(v) for v in held] if isinstance(held, list) else number(held)
    return values


def estimate(data: EstimationData, spec: Spec, *, rows_at_a_time: int | None = None) -> Result:
    """Estimate the free betas of the data's Biogeme likelihood, weighted and without writing files

    Runs `check_likelihood` first, and raises a ValueError above the tolerance.

    Parameters
    ----------
    data : EstimationData
        What a data function returned.
    spec : Spec
        The specification of its keys.
    rows_at_a_time : int, optional
        For large surveys. Biogeme's maximisation evaluates all the rows at once. With a number, SciPy maximises the
        same Biogeme expression that many rows at a time, and the memory of the evaluation is that of so many rows:
        1000 is a good start, fewer takes less. The estimates and robust standard errors are Biogeme's, except that a
        beta that the likelihood doesn't move with has the largest float for its error. `converged` then says that a
        Newton step expects to gain less than 1e-8 in log-likelihood, and `Result.raw` is SciPy's `OptimizeResult`:
        its `fun` and `jac` are of minus the log-likelihood, `message`, `nit` and `nfev` are L-BFGS-B's, and it has
        `newton_steps` and, in the order of the estimates, `loglike_hessian`, `bhhh` and the robust `covariance`.

    Returns
    -------
    Result
    """
    difference = check_likelihood(data, rows_at_a_time=rows_at_a_time)
    if not difference <= TOLERANCE:  # a NaN fails too
        raise ValueError(f"{data.name}: the likelihood differs from the engine's by up to {difference:.2g}")

    if rows_at_a_time is None:
        from biogeme.results_processing import get_pandas_estimated_parameters

        raw = to_biogeme(data, spec).estimate()
        table = get_pandas_estimated_parameters(estimation_results=raw)["Estimated parameters"].set_index("Name")
        columns = {"Value": "value", "Robust std err.": "robust_std_err", "Robust t-stat.": "robust_t_stat"}
        table = table[list(columns)].rename(columns=columns).rename_axis("name")
        betas = raw.get_beta_values()
        loglike, initial = float(raw.final_log_likelihood), float(raw.initial_log_likelihood)
        converged = bool(raw.algorithm_has_converged)
    else:
        formulas = {"log_like": data.loglike(spec)}  # first: the likelihood adds its columns to the spec
        rows = _with_columns(spec, data.table)
        # the expressions alone, on one row: no copy of the table
        estimator = _biogeme_object(data, formulas, rows.iloc[:1])
        table, betas, loglike, initial, converged, raw = _by_rows.maximise(
            estimator, rows, _weights(data).to_numpy(), rows_at_a_time
        )
    values = _values(spec, betas)
    if data.finish:
        values |= data.finish(values)
    return Result(
        estimates=table,
        values=values,
        loglike=loglike,
        initial_loglike=initial,
        observations=len(data.table),
        converged=converged,
        raw=raw,
        data=data,
    )
