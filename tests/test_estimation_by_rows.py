"""`estimate(..., rows_at_a_time=)` against Biogeme's own estimation, on choices of a logit"""

from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("biogeme")

from biogeme.expressions import Beta, Variable  # noqa: E402
from biogeme.models import loglogit  # noqa: E402
from biogeme.results_processing import get_pandas_estimated_parameters  # noqa: E402

from simpletour.estimation import _by_rows, _spec  # noqa: E402

LOWER = -0.425  # binds on x1's coefficient, and scaled for L-BFGS-B and back misses itself by the last digit


@pytest.fixture(scope="module")
def table() -> pd.DataFrame:
    """Weighted choices of three alternatives whose two attributes are strongly correlated"""
    rng = np.random.default_rng(3)
    common = rng.normal(size=(3000, 3))
    x1, x2 = (common + 0.3 * rng.normal(size=common.shape) for _ in range(2))
    p = np.exp(-x1 - x2 + np.array([0, 0.3, -0.2]))
    choice = np.array([rng.choice(3, p=row / row.sum()) for row in p]) + 1
    weight = rng.uniform(0.5, 1.5, len(p))
    columns = {f"x1_{j}": x1[:, j] for j in range(3)} | {f"x2_{j}": x2[:, j] for j in range(3)}
    return pd.DataFrame(columns).assign(choice=choice, weight=weight / weight.mean(), zero=0.0)


def biogeme(table: pd.DataFrame):
    """The logit, with a beta that the likelihood doesn't move with"""
    b1, b2 = Beta("b1", -0.1, LOWER, None, 0), Beta("b2", 0, None, None, 0)
    idle = Beta("idle", 0, None, None, 0)
    asc = [0, Beta("asc2", 0, None, None, 0), Beta("asc3", 0, None, None, 0)]
    utility: dict[int, Any] = {
        j + 1: asc[j] + b1 * Variable(f"x1_{j}") + b2 * Variable(f"x2_{j}") + idle * Variable("zero") for j in range(3)
    }
    formulas = {"log_like": loglogit(utility, None, Variable("choice")), "weight": Variable("weight")}
    data: Any = SimpleNamespace(name="logit")  # of which only the name is read
    return _spec._biogeme_object(data, formulas, table)


def test_by_rows_gives_biogemes_estimates_at_a_bound(table):
    weight = table.weight.to_numpy()
    estimates, _, loglike, _, converged, _ = _by_rows.maximise(biogeme(table.iloc[:1]), table, weight, 700)
    theirs = biogeme(table).estimate()
    expected = get_pandas_estimated_parameters(estimation_results=theirs)["Estimated parameters"].set_index("Name")
    assert converged and estimates.value["b1"] == LOWER
    np.testing.assert_allclose(loglike, theirs.final_log_likelihood, rtol=1e-10)
    moved = ["b1", "b2", "asc2", "asc3"]
    np.testing.assert_allclose(estimates.value[moved], expected.Value[moved], atol=1e-4)
    np.testing.assert_allclose(estimates.robust_std_err[moved], expected["Robust std err."][moved], rtol=1e-4)
    assert estimates.robust_std_err["idle"] == np.finfo(float).max and estimates.robust_t_stat["idle"] == 0


@pytest.mark.parametrize("rows", [0, -5, 250.0, True])
def test_rows_at_a_time_is_a_number_of_rows(table, rows):
    with pytest.raises(ValueError, match="rows_at_a_time must be"):
        _by_rows.log_likelihoods(biogeme(table.iloc[:1]), table, rows)
