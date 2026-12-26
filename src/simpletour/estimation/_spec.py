"""The data of a likelihood, which of its places are free, its estimation and the files that come back."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from simpletour._model import DemandModel


@dataclass
class EstimationData:
    """What every data function returns.

    A place is a dotted key of the coefficient file, such as `utility.all.walk_time`.
    """

    name: str  # such as "mode_choice"
    file: str  # the coefficient file, such as "departure_mode"
    model: DemandModel
    table: pd.DataFrame  # one row per observation: `choice`, `weight` and the columns that the expression reads
    log_probability: np.ndarray  # float64 (n): the engine's ln P of each row's choice at the model's coefficients
    dropped: dict[str, int]  # the observations left out, by reason
    # The file's value at every place that the likelihood reads; places by purpose for every purpose of the data
    values: dict[str, float | list[float]]
    # The row's log-likelihood as a Biogeme expression, which reads values only through `spec.at`
    loglike: Callable[[Spec], Any]
    # More places to write, from the estimated values, such as the hour terms when `time_scale` moves
    finish: Callable[[dict], dict] | None = None


class Spec:
    """What each place of a likelihood holds: the file's number until it is freed or set.

    A place under `all` sets every purpose, and a later call for one purpose overrides it for that purpose.

    Parameters
    ----------
    data : EstimationData
        The data whose places the specification fills.
    """

    def __init__(self, data: EstimationData) -> None:
        raise NotImplementedError

    def free(self, *places: str, lower: float | None = None, upper: float | None = None) -> None:
        """A Beta of its own for each place, named after it, starting at the file's value

        A place that holds a list gets one per element, named `place[i]`.
        """
        raise NotImplementedError

    def beta(self, name: str, start: float = 0.0, lower: float | None = None, upper: float | None = None) -> Any:
        """A Biogeme Beta to build expressions with"""
        raise NotImplementedError

    def set(self, place: str, value: Any) -> None:
        """Make a place hold a number, an expression of betas, or a list of them"""
        raise NotImplementedError

    def __getitem__(self, place: str) -> Any:
        """What the place holds now"""
        raise NotImplementedError

    def at(self, place: str) -> Any:
        """For the likelihoods: what the place holds, a number or an expression

        For a place by purpose, the purpose's own if the specification or the file has one, and that of `all`
        otherwise, as the loader merges them.
        """
        raise NotImplementedError

    def hours(self, purpose: str, out_hour: np.ndarray, ret_hour: np.ndarray, duration: np.ndarray) -> None:
        """Put the 72 hour terms of a purpose on bases

        One beta per column, in units of `time_scale`; the columns that the 300 hour pairs don't identify are fixed at
        0, and each place is `time_scale` times its basis times the betas.

        Parameters
        ----------
        purpose : str
            A purpose of the settings, or `all`.
        out_hour, ret_hour, duration : np.ndarray
            float (24, columns), such as those of `hats` and `steps`.
        """
        raise NotImplementedError


@dataclass
class Result:
    """An estimated specification"""

    estimates: pd.DataFrame  # the free betas: value, robust standard error and robust t-statistic
    values: dict[str, float | list[float]]  # every place that the spec set, at the estimates, and those of `finish`
    loglike: float
    initial_loglike: float
    observations: int
    converged: bool
    biogeme: Any  # Biogeme's own results object

    def write(self, folder: str | Path) -> None:
        """Write the estimates into the coefficient files of `folder`

        Copies the model's coefficient files into `folder` if it has none, then sets each place of `values` in the file
        of the data, with six significant digits; a place under `all` also removes that key from the purposes' own
        entries. The files it edits lose their comments. It then loads the folder and compares every written place with
        the loaded coefficients: a difference raises.
        """
        raise NotImplementedError


def hats(knots: Sequence[int]) -> np.ndarray:
    """A piecewise linear basis of the hour terms with these knots, float64 (24, columns)"""
    raise NotImplementedError


def steps(starts: Sequence[int]) -> np.ndarray:
    """A basis of the hour terms by blocks of hours that begin at `starts`, float64 (24, columns)"""
    raise NotImplementedError


def check(data: EstimationData) -> float:
    """The largest difference between the log-likelihood at the file's values and the engine's `log_probability`

    The legs are single precision in the kernel, so the tolerance of `estimate` is 1e-4.
    """
    raise NotImplementedError


def biogeme(data: EstimationData, spec: Spec) -> Any:
    """The `BIOGEME` object of a specification, without running it, for Biogeme's own options"""
    raise NotImplementedError


def estimate(data: EstimationData, spec: Spec) -> Result:
    """Estimate the free betas with Biogeme, weighted and without writing files

    Runs `check` first, and raises a ValueError above the tolerance.
    """
    raise NotImplementedError
