"""The data of a logit that is linear in its coefficients: work from home, car ownership and tour frequency."""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from simpletour import _forms
from simpletour.estimation._spec import EstimationData, Spec, _element, _loaded

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from simpletour._model import DemandModel


def zeroed(term: dict) -> dict:
    """A copy of a term with every coefficient 0"""
    out = copy.deepcopy(term)
    _forms.scale(out, 0.0)
    return out


def probes(place: str, term: dict, one: float | list[float]) -> Iterator[tuple[str, dict]]:
    """The place of each coefficient of the term at `place`, and the zero term with that coefficient at `one`

    The place of a linear term is that of its coefficient.
    """
    for k, key in enumerate(_forms.places(place, term)):
        probe = zeroed(term)
        _forms.set_coefficient(probe, k, one)
        yield key, probe


def term_columns(place: str, term: dict, x: np.ndarray, codes: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """What each coefficient of a term multiplies, by its place (`_forms.places`); `codes` as in `_forms.basis`"""
    return dict(zip(_forms.places(place, term), _forms.basis(term, x, codes), strict=True))


def power_columns(
    place: str, term: dict, x: np.ndarray, codes: np.ndarray | None = None
) -> dict[str, tuple[str, float, np.ndarray]]:
    """Of each box_cox coefficient of the term at `place`, by the coefficient's place: the place of its power, the
    file's power, and x + shift where the coefficient enters, 1 elsewhere, of x's shape"""
    if not (found := _forms.powers(term)):
        return {}
    places, bases = _forms.places(place, term), _forms.basis(_forms.unit_power(term), x, codes)
    return {places[k]: (f"{place}.{suffix}", power, bases[k] + 1) for suffix, (k, power) in found.items()}


def linear(
    model: DemandModel,
    name: str,
    file: str,
    places: list[str],
    columns: list[np.ndarray],
    choice: np.ndarray,
    weight: np.ndarray,
    log_probability: np.ndarray,
    dropped: dict[str, int],
    ids: dict[str, np.ndarray],
    survey: Callable[[str, list[str]], dict[Any, np.ndarray]] | None = None,
    powers: dict[str, tuple[str, float, np.ndarray]] | None = None,
) -> EstimationData:
    """A logit whose utility of alternative `a` is the sum of `spec[place] * columns[i][:, a]`

    Parameters
    ----------
    model : DemandModel
        Its coefficients give the values of the places.
    name, file : str
        Those of the `EstimationData`.
    places : list of str
        The places of the file, each a number. One of car ownership may also be a whole list, such as `terms.constant`,
        whose element `a` enters alternative `a`.
    columns : list of np.ndarray
        float64 (n, alternatives) for each place: what it multiplies on each alternative.
    choice : np.ndarray
        int (n): the chosen alternative.
    weight : np.ndarray
        float64 (n).
    log_probability : np.ndarray
        float64 (n): the engine's ln P of each choice.
    dropped : dict
        The observations left out, by reason.
    ids : dict
        int64 (n) by name, such as `household_id`: the first columns of the table.
    survey : callable, optional
        `EstimationData._survey`, by alternative.
    powers : dict, optional
        Of the places that are box_cox coefficients, by place: the place of the power, the file's power and x + shift,
        float64 (n, alternatives), 1 where the coefficient doesn't enter; as `power_columns` gives them.
    """
    ctx = model._context
    alternatives = columns[0].shape[1]
    table = ids | {"choice": choice, "weight": weight}
    values = {}
    used: dict[str, list[int]] = {}  # the alternatives that each place enters
    powered: dict[str, tuple[str, list[str]]] = {}
    for place, column in zip(places, columns, strict=True):
        stem, i = _element(place)
        value = _loaded(ctx.coefficients, ctx.settings, file, stem)
        if i is not None:
            value = value[min(i, len(value) - 1)]  # a short list's last value repeats
        entered = np.flatnonzero((column != 0).any(axis=0)).tolist()
        if not isinstance(value, list):
            parts = {place: (value, entered)}
        elif file == "car_ownership":
            parts = {f"{place}[{a}]": (v, [a] if a in entered else []) for a, v in enumerate(value)}
        else:  # such as the constants of tour frequency, a list by instance and not by alternative
            raise ValueError(f"{place} holds a list: give its elements, such as {place}[0]")
        for element, (number, own) in parts.items():
            values[element], used[element] = number, own
            table |= {f"x.{element}.{a}": column[:, a] for a in own}
            if powers and element in powers:
                power_place, values[power_place], shifted = powers[element]
                table |= {f"shift.{element}.{a}": shifted[:, a] for a in own}
                powered |= {f"x.{element}.{a}": (power_place, [f"shift.{element}.{a}"]) for a in own}

    def loglike(spec: Spec) -> Any:
        from biogeme import models
        from biogeme.expressions import Numeric, Variable

        utilities: dict[int, Any] = {a: Numeric(0.0) for a in range(alternatives)}
        for place, entered in used.items():
            for a in entered:
                utilities[a] = utilities[a] + spec._at(place) * spec._variable(f"x.{place}.{a}")
        for a in utilities:
            for extra in spec._extra(a):
                utilities[a] = utilities[a] + extra
        return models.loglogit(utilities, None, Variable("choice"))

    return EstimationData(
        name=name,
        file=file,
        model=model,
        table=pd.DataFrame(table),
        log_probability=log_probability,
        dropped=dropped,
        values=values,
        loglike=loglike,
        _powers=powered,
        _survey=survey,
    )
