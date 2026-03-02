"""Iteratively Reweighted Least Squares (IRWLS) for robust regression.

This module implements IRWLS as used in LD Score Regression to downweight
high-leverage points and outliers. The algorithm uses a Huber-like
weighting scheme based on the Median Absolute Deviation (MAD) scale estimator.

Algorithm:
1. Start with initial weights w = 1
2. Compute weighted OLS: beta = (X'WX)^(-1) X'Wy
3. Compute residuals: r = y - X*beta
4. Update weights based on residuals (Huber-like scheme)
5. Iterate until convergence or max iterations
"""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array

from ldsc_jax.core.types import IRWLSResult


def _weighted_ols(
    x: Array,
    y: Array,
    weights: Array,
) -> Array:
    """Compute weighted OLS coefficients.

    Solves the weighted least squares problem using the same approach
    as the original LDSC: lstsq(W @ X, W @ Y), which minimizes
    ||W(Xb - y)||^2 = sum(w_i^2 * (x_i'b - y_i)^2).

    This is equivalent to (X'W^2 X)^(-1) X'W^2 y.

    Args:
        x: Predictor matrix with shape (n_obs, n_features).
        y: Response vector with shape (n_obs,).
        weights: Observation weights with shape (n_obs,).

    Returns:
        Coefficient estimates with shape (n_features,).
    """
    # Apply weights directly to both x and y (not sqrt)
    # This matches the LDSC reference: lstsq(W @ X, W @ Y)
    x_weighted = x * weights[:, None]
    y_weighted = y * weights

    # Solve normal equations: (X'W'WX)^(-1) X'W'Wy = (X'W^2 X)^(-1) X'W^2 y
    xtx = x_weighted.T @ x_weighted
    xty = x_weighted.T @ y_weighted

    return jnp.linalg.solve(xtx, xty)


def _update_weights(
    residuals: Array,
    initial_weights: Array,
) -> Array:
    """Update weights based on residuals using MAD scale estimator.

    Uses a Huber-like scheme:
        w_new = w * min(1, scale / |residual|)

    where scale = 1.4826 * median(|residuals|) is the MAD estimator of
    the standard deviation.

    The constant 1.4826 makes MAD consistent with standard deviation
    for normally distributed data.

    Args:
        residuals: Residuals with shape (n_obs,).
        initial_weights: Initial regression weights with shape (n_obs,).

    Returns:
        Updated weights with shape (n_obs,).
    """
    abs_resid = jnp.abs(residuals)

    # MAD scale estimator (1.4826 makes it consistent for normal distribution)
    scale = 1.4826 * jnp.median(abs_resid)

    # Huber-like weight update: downweight large residuals
    # w_new = w * min(1, scale / |residual|)
    # Avoid division by zero by using maximum with small epsilon
    weight_factor = jnp.minimum(1.0, scale / jnp.maximum(abs_resid, 1e-10))

    return initial_weights * weight_factor


def _weighted_block_jackknife(
    x: Array,
    y: Array,
    weights: Array,
    n_blocks: int,
) -> tuple[Array, Array, Array]:
    """Block jackknife for weighted linear regression coefficients.

    Computes weighted OLS coefficients and their standard errors using
    block jackknife.

    Args:
        x: Predictor matrix with shape (n_obs, n_features).
        y: Response vector with shape (n_obs,).
        weights: Observation weights with shape (n_obs,).
        n_blocks: Number of jackknife blocks.

    Returns:
        Tuple of:
        - estimate: (n_features,) weighted OLS coefficients
        - se: (n_features,) jackknife standard errors
        - delete_values: (n_blocks, n_features) leave-one-block-out estimates
    """
    n_obs = x.shape[0]

    # Compute block separators
    block_size = n_obs // n_blocks
    separators = jnp.array([k * block_size for k in range(n_blocks + 1)])
    separators = separators.at[-1].set(n_obs)

    # Compute full weighted OLS estimate
    estimate = _weighted_ols(x, y, weights)

    # Compute delete-k estimates for each block
    delete_values_list = []
    for k in range(n_blocks):
        start = int(separators[k])
        end = int(separators[k + 1])

        # Create mask for leave-one-block-out
        mask_before = jnp.arange(n_obs) < start
        mask_after = jnp.arange(n_obs) >= end
        mask = mask_before | mask_after

        # Extract leave-one-block-out data
        x_k = x[mask]
        y_k = y[mask]
        w_k = weights[mask]

        # Compute delete-k estimate (weighted)
        delete_k = _weighted_ols(x_k, y_k, w_k)
        delete_values_list.append(delete_k)

    delete_values = jnp.stack(delete_values_list, axis=0)

    # Compute jackknife SE using pseudo-values
    pseudo_values = n_blocks * estimate - (n_blocks - 1) * delete_values
    pseudo_mean = jnp.mean(pseudo_values, axis=0)
    pseudo_var = jnp.sum((pseudo_values - pseudo_mean) ** 2, axis=0) / (n_blocks - 1)
    se = jnp.sqrt(pseudo_var) / jnp.sqrt(n_blocks)

    return estimate, se, delete_values


def irwls(
    x: Array,
    y: Array,
    weights: Array,
    n_blocks: int,
    max_iter: int = 2,
    slow: bool = False,
) -> IRWLSResult:
    """Iteratively Reweighted Least Squares.

    Performs robust regression by iteratively reweighting observations
    to downweight outliers and high-leverage points. Uses a Huber-like
    scheme with the Median Absolute Deviation (MAD) scale estimator.

    Algorithm:
    1. Start with initial weights
    2. Compute weighted OLS: beta = (X'WX)^(-1) X'Wy
    3. Compute residuals: r = y - X*beta
    4. Update weights: w_new = w * min(1, scale / |r|)
       where scale = 1.4826 * median(|r|)
    5. Iterate until max_iter is reached

    After convergence, standard errors are computed using block jackknife.

    Args:
        x: Predictor matrix with shape (n_obs, n_features).
        y: Response vector with shape (n_obs, 1).
        weights: Initial regression weights with shape (n_obs, 1).
        n_blocks: Number of jackknife blocks for SE estimation. Must be >= 2.
        max_iter: Maximum number of IRWLS iterations. Default is 2.
        slow: If True, use more iterations for potentially better convergence.
            When slow=True, uses max_iter iterations with convergence checking.

    Returns:
        IRWLSResult with:
        - coef: (n_features,) final coefficients
        - se: (n_features,) standard errors from jackknife
        - delete_values: (n_blocks, n_features) jackknife delete values
        - weights: (n_obs,) final observation weights

    Raises:
        ValueError: If n_blocks < 2.
    """
    if n_blocks < 2:
        raise ValueError(f"n_blocks must be >= 2 for variance estimation, got {n_blocks}")

    # Flatten inputs to 1D
    y_flat = y.ravel()
    w_flat = weights.ravel()

    # Current weights (will be updated each iteration)
    current_weights = w_flat.copy()

    # IRWLS iterations
    num_iter = max_iter
    if slow:
        # In slow mode, potentially use more iterations
        num_iter = max(max_iter, 5)

    # Track weights used for the final coefficient computation
    weights_for_coef = current_weights

    for iteration in range(num_iter):
        # Compute weighted OLS coefficients using current weights
        coef = _weighted_ols(x, y_flat, current_weights)

        # Compute residuals
        residuals = y_flat - x @ coef

        # Store previous weights for convergence check (if slow mode)
        prev_weights = current_weights

        # Save the weights used for this coefficient calculation
        # (needed for final coefficient, which uses the weights from iteration n-1)
        weights_for_coef = current_weights

        # Update weights based on residuals
        current_weights = _update_weights(residuals, w_flat)

        # In slow mode, check for convergence
        if slow and iteration > 0:
            weight_change = jnp.max(jnp.abs(current_weights - prev_weights))
            if weight_change < 1e-6:
                break

    # The final coefficient is the one computed in the last iteration
    # which used weights_for_coef (the weights from the previous iteration)
    final_coef = coef

    # For jackknife SE estimation, we use the same weights that produced
    # the final coefficient
    _, se, delete_values = _weighted_block_jackknife(
        x, y_flat, weights_for_coef, n_blocks
    )

    return IRWLSResult(
        coef=final_coef,
        se=se,
        delete_values=delete_values,
        weights=current_weights,
    )
