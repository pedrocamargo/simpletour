"""The data of a logit that is linear in its coefficients: car ownership and tour frequency."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from simpletour.estimation._spec import EstimationData

if TYPE_CHECKING:
    from simpletour._model import DemandModel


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
) -> EstimationData:
    """A logit whose utility of alternative `a` is the sum of `spec[place] * columns[i][:, a]`

    Parameters
    ----------
    model : DemandModel
        Its coefficients give the values of the places.
    name, file : str
        Those of the `EstimationData`.
    places : list of str
        The places of the file.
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
    """
    raise NotImplementedError
