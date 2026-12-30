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

A term with `by` differs between choosers: `values` gives the term of each code of an income band, person type, car
sufficiency or integer population column, and the choosers of other codes have the own term, the rest of the mapping
(or `term`, for a form with `values` of its own). Parsed, its form is "by": the own `term`, the `values` by code and the
data `codes` of those.
"""

from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np

FORMS = ("linear", "log", "linear_log", "box_cox", "spline", "bands", "categories")
BY = ("income_band", "person_type", "car_sufficiency")  # what `by` reads that is not a population column
_FIXED = {"log": ("shift",), "box_cox": ("power", "shift"), "spline": ("knots",), "bands": ("edges",)}
_SCALARS = {"linear": ("value",), "log": ("value",), "box_cox": ("value",), "linear_log": ("linear", "log")}


class Term:
    """The spec of a term in `settings._fill`: a number or a form of `forms`; missing, a zero term of `default`.

    `width` None: each coefficient is a number; n: a list of n, one per alternative, or with `longer` of n or more, of
    which the first n are read. `by`: of each name of `BY` that a `by` of the term may be, the data code of each of its
    codes; a population column is one too. None: no `by`.
    """

    def __init__(
        self,
        width: int | None = None,
        forms: tuple[str, ...] = FORMS,
        default: str = "linear",
        by: dict[str, dict] | None = None,
        longer: bool = False,
    ):
        self.width, self.forms, self.default, self.by, self.longer = width, forms, default, by, longer

    def parse(self, value: Any, where: str) -> dict:
        """The term as a mapping with its `form`, its fixed parameters and its coefficients; checked"""
        if isinstance(value, dict) and "by" in value:
            return self._parse_by(value, where)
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

    def _parse_by(self, value: dict, where: str) -> dict:
        if self.by is None:
            raise ValueError(f"{where}: this term takes no `by`")
        by, values = value["by"], value.get("values")
        if not isinstance(by, str) or (by in BY and by not in self.by):
            raise ValueError(f"{where}.by: expected {', '.join(self.by)} or a population column, got {by!r}")
        if not isinstance(values, dict) or not values:
            raise ValueError(f"{where}.values: expected a mapping of codes of {by} to their terms")
        known, codes = self.by.get(by), []
        for label in values:
            if known is None:
                code = _number(label, f"{where}.values")
                if code % 1:
                    raise ValueError(f"{where}.values: expected an integer code of {by}, got {label!r}")
                codes.append(int(code))
            elif label in known:
                codes.append(known[label])
            else:
                raise ValueError(
                    f"{where}.values: unknown {by} {label!r}; expected one of {', '.join(map(str, known))}"
                )
        own = {k: v for k, v in value.items() if k not in ("by", "values")}
        if "term" in own:
            if unknown := [k for k in own if k != "term"]:
                raise ValueError(f"{where}: unknown key {unknown[0]!r} beside term")
            own = own["term"]
        elif set(own) == {"value"}:
            own = own["value"]
        inner = Term(self.width, self.forms, self.default, longer=self.longer)
        return {
            "form": "by",
            "by": by,
            "codes": codes,
            "term": inner.parse(None if own == {} else own, where),
            "values": {label: inner.parse(v, f"{where}.values.{label}") for label, v in values.items()},
        }

    def _coefficient(self, value: Any, where: str) -> float | list[float]:
        if self.width is None:
            return 0.0 if value is None else _number(value, where)
        values = [0.0] * self.width if value is None else value
        if not isinstance(values, list) or len(values) < self.width or (len(values) > self.width and not self.longer):
            least = "at least " if self.longer else ""
            raise ValueError(f"{where}: expected a list of {least}{self.width} numbers, one per alternative")
        return [_number(v, where) for v in values][: self.width]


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


def parts(term: dict) -> list[tuple[Any, dict]]:
    """The terms whose coefficients make up those of `term`, in order, each with the data code of the choosers whom it
    is for: the term itself and None, or of a `by` term its own term and None, then the term of each code"""
    if term["form"] != "by":
        return [(None, term)]
    return [(None, term["term"]), *zip(term["codes"], term["values"].values(), strict=True)]


def suffixes(term: dict) -> list[str]:
    """What the place of each coefficient has after that of the term, in the order of `coefficients`: nothing for a
    linear term, else `names`; of a `by` term `value` or the names of its own term, then `by.<code>...` of each
    code's"""
    if term["form"] == "linear":
        return [""]
    if term["form"] != "by":
        return names(term)
    out = names(term["term"])
    for label, part in term["values"].items():
        out += places(f"by.{_label(label)}", part)
    return out


def places(place: str, term: dict) -> list[str]:
    """The place of each coefficient of the term at `place`"""
    return [f"{place}.{suffix}" if suffix else place for suffix in suffixes(term)]


def coefficients(term: dict) -> list:
    """The term's coefficients, one per basis function: numbers, or lists of one per alternative"""
    if term["form"] == "by":
        return [coefficient for _, part in parts(term) for coefficient in coefficients(part)]
    if term["form"] in _SCALARS:
        return [term[name] for name in _SCALARS[term["form"]]]
    values = term["values"]
    return list(values) if isinstance(values, list) else list(values.values())


def set_coefficient(term: dict, k: int, value: float | list[float]) -> None:
    """Set the term's k-th coefficient, in the order of `coefficients`"""
    if term["form"] == "by":
        for _, part in parts(term):
            if k < (n := len(coefficients(part))):
                set_coefficient(part, k, value)
                return
            k -= n
    elif term["form"] in _SCALARS:
        term[_SCALARS[term["form"]][k]] = value
    elif isinstance(term["values"], list):
        term["values"][k] = value
    else:
        term["values"][list(term["values"])[k]] = value


def powers(term: dict) -> dict[str, tuple[int, float]]:
    """Of each box_cox part of `term`: the place of its power after that of the term, `power` or `by.<code>.power`,
    with the position of its coefficient among `coefficients` and the power"""
    labels = [None, *term["values"]] if term["form"] == "by" else [None]
    out, k = {}, 0
    for label, (_, part) in zip(labels, parts(term), strict=True):
        if part["form"] == "box_cox":
            out["power" if label is None else f"by.{_label(label)}.power"] = (k, part["power"])
        k += len(coefficients(part))
    return out


def set_power(term: dict, suffix: str, value: float) -> None:
    """Set the power at `suffix`, one of `powers`"""
    if term["form"] == "by":
        of_codes = {f"by.{_label(label)}.power": part for label, part in term["values"].items()}
        term = of_codes.get(suffix, term["term"])
    term["power"] = value


def unit_power(term: dict) -> dict:
    """A copy of the term with every box_cox power 1, whose box_cox basis functions are x + shift - 1, and so 0 where
    the part is not a chooser's"""
    out = copy.deepcopy(term)
    for suffix in powers(out):
        set_power(out, suffix, 1.0)
    return out


def scale(term: dict, factor: float) -> None:
    """Multiply every coefficient of the term by `factor`, in place"""
    for k, value in enumerate(coefficients(term)):
        set_coefficient(term, k, [v * factor for v in value] if isinstance(value, list) else value * factor)


def is_zero(term: dict) -> bool:
    """Whether every coefficient of the term is 0"""
    return not np.any(np.asarray(coefficients(term), np.float64))


def key(term: dict) -> tuple:
    """What makes the term's basis functions: its form and fixed parameters, without the coefficients"""
    if term["form"] == "by":
        return ("by", term["by"], tuple(term["codes"]), *(key(part) for _, part in parts(term)))
    fixed = tuple(
        tuple(term[name]) if isinstance(term[name], list) else term[name] for name in _FIXED.get(term["form"], ())
    )
    if term["form"] == "categories":
        fixed = tuple(term["values"])
    return (term["form"], *fixed)


def _applies(term: dict, codes: np.ndarray | None) -> list:
    """Of each of `parts`, whether it is the term of each chooser of data code `codes`, which may be one bool for all;
    None: every chooser has the own term"""
    if term["form"] != "by":
        return [True]
    if codes is None:
        return [True, *(False for _ in term["codes"])]
    return [~np.isin(codes, term["codes"]), *(codes == code for code in term["codes"])]


def check_domain(term: dict, x: np.ndarray | float, codes: np.ndarray | None = None) -> None:
    """Raise where a log or box_cox term has x + shift <= 0 for a chooser whose term it is (`codes` as in `basis`); a
    box_cox of a positive power is also defined at 0"""
    for here, (_, part) in zip(_applies(term, codes), parts(term), strict=True):
        if part["form"] not in ("log", "box_cox"):
            continue
        closed = part["form"] == "box_cox" and part["power"] > 0
        low = -part["shift"]
        if np.any(here & (x < low if closed else x <= low)):
            lowest = np.nanmin(np.where(here, x, np.nan))
            raise ValueError(f"{part['where']}: x + shift must be positive, but x goes down to {lowest:g}")


def basis(term: dict, x: np.ndarray, codes: np.ndarray | None = None, check: bool = True) -> list[np.ndarray]:
    """The term's basis functions at x, of x's shape and dtype, in the order of `coefficients`; unless `check` is
    False, `check_domain` of x

    A `by` term reads `codes`, the data code of each chooser, which broadcasts with x: those of the terms that are not
    the chooser's are 0. None: every chooser has the own term.
    """
    form = term["form"]
    if check:
        check_domain(term, x, codes)
    if form == "by":
        return [
            np.where(here, values, 0)
            for here, (_, part) in zip(_applies(term, codes), parts(term), strict=True)
            for values in basis(part, x, check=False)
        ]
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


def evaluate(term: dict, x: np.ndarray, codes: np.ndarray | None = None, check: bool = True) -> np.ndarray:
    """The term's utility at x: x's shape, with a last axis of one per alternative where the coefficients are lists;
    `codes` and `check` as in `basis`"""
    added = [
        values[..., None] * np.asarray(coefficient) if isinstance(coefficient, list) else coefficient * values
        for coefficient, values in zip(coefficients(term), basis(term, x, codes, check), strict=True)
    ]
    total = added[0]
    for part in added[1:]:
        total = total + part
    return total


def plain(term: dict) -> Any:
    """The term as a coefficient file writes it: a number (or list) for a linear term, linear and log for linear_log"""
    if term["form"] == "by":
        own = plain(term["term"])
        if term["term"]["form"] == "linear":
            own = {"value": own}
        elif "values" in own:
            own = {"term": own}
        return own | {"by": term["by"], "values": {label: plain(part) for label, part in term["values"].items()}}
    if term["form"] == "linear":
        return term["value"]
    if term["form"] == "linear_log":
        return {"linear": term["linear"], "log": term["log"]}
    out = dict(term)
    out.pop("where", None)
    if out["form"] == "categories":
        out["values"] = {(int(c) if float(c).is_integer() else c): v for c, v in out["values"].items()}
    return out
