"""The maximisation of a Biogeme likelihood a number of rows at a time, in place of Biogeme's own.

Biogeme evaluates a likelihood and its derivatives on all the rows at once, so its memory grows with the survey. Here
its JAX function of one row is evaluated a chunk of rows at a time, and SciPy maximises the sum.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

DIRECTIONS = 16  # columns of the Hessian evaluated at a time
TOLERANCE = 1e-8  # the gain in log-likelihood that a Newton step still expects at the maximum


def maximise(estimator: Any, rows_at_a_time: int) -> tuple[pd.DataFrame, dict[str, float], float, float, bool, Any]:
    """Maximise the weighted log-likelihood of a `BIOGEME` object from `to_biogeme`

    Parameters
    ----------
    estimator : biogeme.biogeme.BIOGEME
        Its `log_like` formula and `weight` column.
    rows_at_a_time : int
        The rows of a chunk, which bounds the memory.

    Returns
    -------
    tuple
        The table of estimates, the betas by name, the log-likelihood at the estimates and at the starting values,
        whether it converged, and SciPy's `OptimizeResult`.
    """
    import jax
    import jax.numpy as jnp
    from scipy.optimize import minimize

    registry = estimator.expressions_registry  # which numbers the betas and the columns of the expressions
    names = registry.free_betas_names
    row = estimator.log_like.recursive_construct_jax_function(numerically_safe=estimator.numerically_safe)
    table = estimator.database.dataframe
    values, weight = table.to_numpy(), table["weight"].to_numpy()
    none = jnp.zeros(0)  # the draws and random variables, of which these likelihoods have none
    n = len(values)
    size = min(rows_at_a_time, n)

    def chunks():
        for start in range(0, n, size):
            at = np.arange(start, start + size)
            # the last chunk is filled with rows of no weight: every chunk has one shape, and one compilation
            yield values[at % n], np.where(at < n, weight[at % n], 0.0)

    per_row = jax.jit(jax.vmap(jax.value_and_grad(row), in_axes=(None, 0, None, None)))

    @jax.jit
    def chunk_hessian(theta, rows, w):
        def total(theta):
            return jnp.dot(w, jax.vmap(row, in_axes=(None, 0, None, None))(theta, rows, none, none))

        product = jax.linearize(jax.grad(total), theta)[1]
        return jax.lax.map(product, jnp.eye(len(names)), batch_size=DIRECTIONS)

    def evaluate(theta):
        """The log-likelihood, its gradient and the BHHH matrix of the rows' scores"""
        value, gradient, bhhh = 0.0, np.zeros(len(names)), np.zeros((len(names), len(names)))
        for rows, w in chunks():
            logs, scores = map(np.asarray, per_row(theta, rows, none, none))
            weighted = scores * w[:, None]
            value += float(w @ logs)
            gradient += weighted.sum(axis=0)
            bhhh += scores.T @ weighted
        return value, gradient, bhhh

    def hessian(theta):
        return sum(np.asarray(chunk_hessian(theta, rows, w)) for rows, w in chunks())

    start = np.array(list(registry.free_betas_init_values.values()))
    lower = np.array([-np.inf if low is None else low for low, _ in registry.bounds])
    upper = np.array([np.inf if up is None else up for _, up in registry.bounds])
    initial, _, information = evaluate(start)

    # L-BFGS-B in coordinates scaled by the information at the start, then Newton's steps on the exact Hessian
    scale = 1.0 / np.sqrt(np.maximum(np.diag(information), 1.0))

    def objective(z):
        value, gradient, _ = evaluate(z * scale)
        return -value, -gradient * scale

    found = minimize(
        objective,
        start / scale,
        jac=True,
        method="L-BFGS-B",
        bounds=np.column_stack([lower / scale, upper / scale]),
        options={"maxiter": 2000, "maxcor": 100, "ftol": 1e-12, "gtol": 1e-5},
    )
    theta = np.clip(found.x * scale, lower, upper)
    value, gradient, bhhh = evaluate(theta)
    second = hessian(theta)

    converged, steps = False, 0
    while steps < 30:
        free = ~(((theta <= lower) & (gradient < 0)) | ((theta >= upper) & (gradient > 0)))
        eigenvalues, vectors = np.linalg.eigh(-second[np.ix_(free, free)])
        curvature = np.maximum(np.abs(eigenvalues), 1e-10 * max(np.abs(eigenvalues).max(initial=0.0), 1.0))
        direction = np.zeros_like(theta)
        direction[free] = vectors @ ((vectors.T @ gradient[free]) / curvature)  # uphill where not concave too
        if gradient @ direction / 2 < TOLERANCE:
            converged = True
            break
        for length in 0.25 ** np.arange(10):
            trial = np.clip(theta + length * direction, lower, upper)
            better = evaluate(trial)
            if better[0] > value:
                break
        else:
            break
        theta, (value, gradient, bhhh), steps = trial, better, steps + 1
        second = hessian(theta)

    # the robust standard errors as Biogeme's: H^-1 B H^-1, with the rows' weights once in B
    inverse = -np.linalg.pinv(np.nan_to_num(second))
    covariance = inverse @ bhhh @ inverse
    variance = np.diag(covariance)
    # the largest float, as Biogeme, for a beta without a variance, here also one that the likelihood doesn't move with
    unknown = (variance < 0) | (np.diag(second) == 0)
    error = np.where(unknown, np.finfo(float).max, np.sqrt(np.maximum(variance, 0.0)))
    estimates = pd.DataFrame(
        {"value": theta, "robust_std_err": error, "robust_t_stat": theta / error},
        index=pd.Index(names, name="name"),
    )
    found.update(x=theta, fun=-value, jac=-gradient, success=converged, newton_steps=steps)
    found.update(hessian=second, bhhh=bhhh, covariance=covariance)
    betas = dict(zip(names, map(float, theta), strict=True))
    return estimates, betas, value, initial, converged, found
