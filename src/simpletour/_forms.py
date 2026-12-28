"""Functional forms of utility terms: transformations of one variable, linear in their coefficients.

A term of a coefficient file is a number, its coefficient times the variable x, or a mapping with a `form`:

    linear      value * x
    log         value * ln(x + shift); shift 1 if left out
    linear_log  linear * x + log * ln(1 + x); the distance terms of the location choices, also written without `form`
    box_cox     value * ((x + shift) ** power - 1) / power, and value * ln(x + shift) at power 0; shift 1 if left out
    spline      piecewise linear and continuous: values[i] is the slope between knots[i - 1] and knots[i], values[0]
                below knots[0] and the last value beyond the last knot; values[0] * x up to knots[0], so 0 at x = 0
                unless a knot is negative
    bands       a constant per band: values[i] for edges[i - 1] <= x < edges[i], values[0] below edges[0]
    categories  values[c] where x equals c; 0 for the values of x not listed

The fixed parameters (shift, power, knots, edges, categories) make the basis functions, one per coefficient. The
coefficients are numbers, or lists of one per alternative in a choice whose terms differ by alternative (`width`).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

FORMS = ("linear", "log", "linear_log", "box_cox", "spline", "bands", "categories")
_FIXED = {"log": ("shift",), "box_cox": ("power", "shift"), "spline": ("knots",), "bands": ("edges",)}
_SCALARS = {"linear": ("value",), "log": ("value",), "box_cox": ("value",), "linear_log": ("linear", "log")}


class Term:
    """The spec of a term in `settings._fill`: a number or a form of `forms`; missing, a zero term of `default`.

    `width` None: each coefficient is a number; n: a list of n, one per alternative.
    """

    def __init__(self, width: int | None = None, forms: tuple[str, ...] = FORMS, default: str = "linear"):
        self.width, self.forms, self.default = width, forms, default

    def parse(self, value: Any, where: str) -> dict:
        """The term as a mapping with its `form`, its fixed parameters and its coefficients; checked"""
        if value is None:
            value = {"form": self.default}
        elif not isinstance(value, dict):
            value = {"form": "linear", "value": value}
        elif "form" not in value and set(value) <= {"linear", "log"}:
            value = {"form": "linear_log", **value}
        form = value.get("form")
        if form not in self.forms:
            raise ValueError(f"{where}: unknown form {form!r}; expected a number or a form of {', '.join(self.forms)}")
        allowed = {"form", *_FIXED.get(form, ()), *_SCALARS.get(form, ("values",))}
        if unknown := set(value) - allowed:
            raise ValueError(f"{where}: unknown key {sorted(unknown, key=str)[0]!r} of form {form}")
        term: dict[str, Any] = {"form": form}
        if form in ("log", "box_cox"):
            term["where"] = where  # for `check_domain`
        if "shift" in allowed:
            term["shift"] = _number(value.get("shift", 1.0), f"{where}.shift")
        if form == "box_cox":
            term["power"] = _number(value.get("power"), f"{where}.power")
        if form in ("spline", "bands"):
            name = "knots" if form == "spline" else "edges"
            points = value.get(name)
            if not isinstance(points, list) or not points:
                raise ValueError(f"{where}.{name}: expected a list of one or more numbers")
            term[name] = [_number(p, f"{where}.{name}") for p in points]
            if any(b <= a for a, b in zip(term[name], term[name][1:], strict=False)):
                raise ValueError(f"{where}.{name}: must increase")
            values = value.get("values", [None] * (len(points) + 1))
            if not isinstance(values, list) or len(values) != len(points) + 1:
                raise ValueError(f"{where}.values: expected a list of {len(points) + 1}, one more than the {name}")
            term["values"] = [self._coefficient(v, f"{where}.values") for v in values]
        elif form == "categories":
            values = value.get("values")
            if not isinstance(values, dict) or not values:
                raise ValueError(f"{where}.values: expected a mapping of each category to its coefficient")
            term["values"] = {_number(c, f"{where}.values"): self._coefficient(v, f"{where}.values.{c}")
                              for c, v in values.items()}  # fmt: skip
        else:
            for name in _SCALARS[form]:
                term[name] = self._coefficient(value.get(name), f"{where}.{name}")
        return term

    def _coefficient(self, value: Any, where: str) -> float | list[float]:
        if self.width is None:
            return 0.0 if value is None else _number(value, where)
        values = [0.0] * self.width if value is None else value
        if not isinstance(values, list) or len(values) != self.width:
            raise ValueError(f"{where}: expected a list of {self.width} numbers, one per alternative")
        return [_number(v, where) for v in values]


def _number(value: Any, where: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{where}: expected a number, got {value!r}") from None
    if not math.isfinite(number):
        raise ValueError(f"{where}: expected a finite number, got {value!r}")
    return number


def names(term: dict) -> list[str]:
    """The keys of the term's coefficients, in the order of `coefficients` and `basis`: value, linear and log, or
    values.<i> and values.<category>"""
    if term["form"] in _SCALARS:
        return list(_SCALARS[term["form"]])
    keys = range(len(term["values"])) if isinstance(term["values"], list) else term["values"]
    return [f"values.{_label(k)}" for k in keys]


def _label(key: Any) -> str:
    return str(int(key)) if isinstance(key, float) and key.is_integer() else str(key)


def coefficients(term: dict) -> list:
    """The term's coefficients, one per basis function: numbers, or lists of one per alternative"""
    if term["form"] in _SCALARS:
        return [term[name] for name in _SCALARS[term["form"]]]
    values = term["values"]
    return list(values) if isinstance(values, list) else list(values.values())


def set_coefficient(term: dict, k: int, value: float | list[float]) -> None:
    """Set the term's k-th coefficient, in the order of `coefficients`"""
    if term["form"] in _SCALARS:
        term[_SCALARS[term["form"]][k]] = value
    elif isinstance(term["values"], list):
        term["values"][k] = value
    else:
        term["values"][list(term["values"])[k]] = value


def scale(term: dict, factor: float) -> None:
    """Multiply every coefficient of the term by `factor`, in place"""
    for k, value in enumerate(coefficients(term)):
        set_coefficient(term, k, [v * factor for v in value] if isinstance(value, list) else value * factor)


def is_zero(term: dict) -> bool:
    """Whether every coefficient of the term is 0"""
    return not np.any(np.asarray(coefficients(term), np.float64))


def key(term: dict) -> tuple:
    """What makes the term's basis functions: its form and fixed parameters, without the coefficients"""
    fixed = tuple(
        tuple(term[name]) if isinstance(term[name], list) else term[name] for name in _FIXED.get(term["form"], ())
    )
    if term["form"] == "categories":
        fixed = tuple(term["values"])
    return (term["form"], *fixed)


def check_domain(term: dict, x: np.ndarray | float) -> None:
    """Raise where a log or box_cox term has x + shift <= 0; a box_cox of a positive power is also defined at 0"""
    if term["form"] not in ("log", "box_cox"):
        return
    closed = term["form"] == "box_cox" and term["power"] > 0
    low = -term["shift"]
    if np.any(x < low if closed else x <= low):
        raise ValueError(f"{term['where']}: x + shift must be positive, but x goes down to {np.nanmin(x):g}")


def basis(term: dict, x: np.ndarray, check: bool = True) -> list[np.ndarray]:
    """The term's basis functions at x, of x's shape and dtype, in the order of `coefficients`; unless `check` is
    False, `check_domain` of x"""
    form = term["form"]
    if check:
        check_domain(term, x)
    if form == "linear":
        return [x]
    if form == "linear_log":
        return [x, np.log1p(x)]
    if form == "log":
        return [np.log(x + term["shift"])]
    if form == "box_cox":
        power, shifted = term["power"], x + term["shift"]
        return [np.log(shifted) if power == 0 else (shifted**power - 1) / power]
    if form == "spline":
        knots = term["knots"]
        out = [np.minimum(x, knots[0])]
        out += [np.clip(x - a, 0, b - a) for a, b in zip(knots, knots[1:], strict=False)]
        return [*out, np.maximum(x - knots[-1], 0)]
    if form == "bands":
        bounds = [-np.inf, *term["edges"], np.inf]
        return [((x >= a) & (x < b)).astype(x.dtype) for a, b in zip(bounds, bounds[1:], strict=False)]
    return [(x == c).astype(x.dtype) for c in term["values"]]


def evaluate(term: dict, x: np.ndarray, check: bool = True) -> np.ndarray:
    """The term's utility at x: x's shape, with a last axis of one per alternative where the coefficients are lists"""
    parts = [
        values[..., None] * np.asarray(coefficient) if isinstance(coefficient, list) else coefficient * values
        for coefficient, values in zip(coefficients(term), basis(term, x, check), strict=True)
    ]
    total = parts[0]
    for part in parts[1:]:
        total = total + part
    return total


def plain(term: dict) -> Any:
    """The term as a coefficient file writes it: a number (or list) for a linear term, linear and log for linear_log"""
    if term["form"] == "linear":
        return term["value"]
    if term["form"] == "linear_log":
        return {"linear": term["linear"], "log": term["log"]}
    out = dict(term)
    out.pop("where", None)
    if out["form"] == "categories":
        out["values"] = {(int(c) if float(c).is_integer() else c): v for c, v in out["values"].items()}
    return out
