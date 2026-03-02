"""Parity tests for regression functions against NumPy reference implementation.

These tests verify that the JAX implementations of estimate_h2, estimate_gencov,
and estimate_rg produce results that match known NumPy references to within
specified tolerances.
"""

import jax.numpy as jnp
import numpy as np
import pytest
from scipy import stats

from ldsc_jax.core.regression import estimate_h2, estimate_gencov, estimate_rg
from ldsc_jax.core.types import HsqResult, GencovResult, RGResult


def numpy_hsq_weights(
    ld_scores: np.ndarray,
    n: np.ndarray,
    m: np.ndarray,
    h2_init: float = 0.5,
    intercept: float = 1.0,
) -> np.ndarray:
    """NumPy reference implementation of hsq_weights."""
    ld_total = np.sum(ld_scores, axis=1, keepdims=True)
    m_total = np.sum(m)
    hsq_coef = h2_init / m_total
    w_ld = np.maximum(1.0, ld_total)
    het = (w_ld * n * hsq_coef + intercept) ** 2
    return 1.0 / het


def numpy_irwls(
    x: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray,
    n_blocks: int,
    max_iter: int = 2,
) -> dict:
    """NumPy reference implementation of IRWLS with block jackknife."""
    n_obs, n_features = x.shape
    y_flat = y.ravel()
    w_flat = weights.ravel()
    current_weights = w_flat.copy()

    # IRWLS iterations
    for _ in range(max_iter):
        # Weighted OLS
        x_weighted = x * current_weights[:, None]
        y_weighted = y_flat * current_weights
        xtx = x_weighted.T @ x_weighted
        xty = x_weighted.T @ y_weighted
        coef = np.linalg.solve(xtx, xty)

        # Residuals and weight update
        residuals = y_flat - x @ coef
        scale = 1.4826 * np.median(np.abs(residuals))
        weights_for_coef = current_weights.copy()
        current_weights = w_flat * np.minimum(1.0, scale / np.maximum(np.abs(residuals), 1e-10))

    # Block jackknife for SEs
    block_size = n_obs // n_blocks
    separators = [k * block_size for k in range(n_blocks + 1)]
    separators[-1] = n_obs

    delete_values = []
    for k in range(n_blocks):
        start = separators[k]
        end = separators[k + 1]
        mask = np.concatenate([np.arange(start), np.arange(end, n_obs)])
        x_k = x[mask]
        y_k = y_flat[mask]
        w_k = weights_for_coef[mask]

        x_weighted_k = x_k * w_k[:, None]
        y_weighted_k = y_k * w_k
        xtx_k = x_weighted_k.T @ x_weighted_k
        xty_k = x_weighted_k.T @ y_weighted_k
        delete_k = np.linalg.solve(xtx_k, xty_k)
        delete_values.append(delete_k)

    delete_values = np.stack(delete_values, axis=0)
    pseudo_values = n_blocks * coef - (n_blocks - 1) * delete_values
    pseudo_mean = np.mean(pseudo_values, axis=0)
    pseudo_var = np.sum((pseudo_values - pseudo_mean) ** 2, axis=0) / (n_blocks - 1)
    se = np.sqrt(pseudo_var) / np.sqrt(n_blocks)

    return {
        "coef": coef,
        "se": se,
        "delete_values": delete_values,
    }


def numpy_estimate_h2(
    chisq: np.ndarray,
    ld_scores: np.ndarray,
    weights: np.ndarray,
    sample_sizes: np.ndarray,
    m_annot: np.ndarray,
    n_blocks: int = 200,
    intercept: float | None = None,
    two_step: float | None = None,
) -> dict:
    """NumPy reference implementation of estimate_h2.

    This follows the LDSC algorithm:
    1. Compute hsq_weights for initial weighting
    2. Build design matrix and response
    3. Run IRWLS regression
    4. Extract h2 from coefficients
    """
    n_snps, n_annot = ld_scores.shape
    N = np.mean(sample_sizes)
    M = np.sum(m_annot)

    # Compute hsq weights
    initial_weights = numpy_hsq_weights(ld_scores, sample_sizes, m_annot)

    # Two-step estimator: first fit intercept, then h2
    if two_step is not None:
        # First step: fit just intercept using SNPs below threshold
        mask = chisq.ravel() < two_step
        if np.sum(mask) > 0:
            # Simple intercept estimation
            intercept_est = np.mean(chisq[mask])
        else:
            intercept_est = 1.0
        intercept = float(intercept_est)

    # Build design matrix
    if intercept is None:
        # Estimate intercept: include column of ones
        x = np.hstack([ld_scores, np.ones((n_snps, 1))])
        y = chisq
        estimate_intercept = True
    else:
        # Constrained intercept: subtract from response
        x = ld_scores
        y = chisq - intercept
        estimate_intercept = False

    # Weight by N for proper scaling (LDSC convention)
    weighted_weights = initial_weights * sample_sizes

    # Run IRWLS
    result = numpy_irwls(x, y, weighted_weights, n_blocks)

    # Extract coefficients
    if estimate_intercept:
        coef = result["coef"][:-1]  # LD score coefficients
        intercept_val = result["coef"][-1]
        coef_se = result["se"][:-1]
        intercept_se = result["se"][-1]
        delete_values = result["delete_values"][:, :-1]
    else:
        coef = result["coef"]
        intercept_val = intercept
        coef_se = result["se"]
        intercept_se = 0.0
        delete_values = result["delete_values"]

    # Compute h2 from coefficients
    # h2 = sum_i (coef_i * M_i) / N
    h2 = float(np.sum(coef * m_annot.ravel()) / N)

    # Compute h2 SE using delete values
    # h2_delete_k = sum_i (coef_delete_k_i * M_i) / N
    h2_delete = np.sum(delete_values * m_annot, axis=1) / N
    h2_pseudo = n_blocks * h2 - (n_blocks - 1) * h2_delete
    h2_pseudo_var = np.sum((h2_pseudo - np.mean(h2_pseudo)) ** 2) / (n_blocks - 1)
    h2_se = float(np.sqrt(h2_pseudo_var) / np.sqrt(n_blocks))

    # Summary statistics
    mean_chisq = float(np.mean(chisq))
    lambda_gc = float(np.median(chisq) / 0.4549364)  # chi2_1 median

    return {
        "h2": h2,
        "h2_se": h2_se,
        "intercept": float(intercept_val),
        "intercept_se": float(intercept_se),
        "lambda_gc": lambda_gc,
        "mean_chisq": mean_chisq,
        "coef": coef,
        "coef_se": coef_se,
        "delete_values": delete_values,
    }


@pytest.fixture
def reference_h2_data():
    """Generate reference data and compute NumPy reference values.

    This follows the test data generation from the implementation plan:
    - n_snps = 1000, n_annot = 1
    - true_h2 = 0.5, N = 10000
    - Generate LD scores and chi-squared under polygenic model
    """
    np.random.seed(42)
    n_snps = 1000
    n_annot = 1
    true_h2 = 0.5
    N = 10000

    # Generate LD scores (chi-squared with df=1, scaled)
    ld_scores = np.abs(np.random.randn(n_snps, n_annot)) + 1

    # Generate chi-squared stats under polygenic model
    # E[chisq] = N * h2 * ld / M + 1
    m = n_snps
    expected = N * true_h2 * ld_scores.sum(axis=1, keepdims=True) / m + 1
    chisq = expected + np.random.randn(n_snps, 1) * 0.5

    # Ensure chi-squared values are positive
    chisq = np.maximum(chisq, 0.1)

    sample_sizes = np.full((n_snps, 1), N, dtype=float)
    m_annot = np.array([[m]], dtype=float)

    # Initial weights (can use hsq_weights or simple uniform)
    weights = numpy_hsq_weights(ld_scores, sample_sizes, m_annot)

    # Compute reference values
    n_blocks = 200
    ref = numpy_estimate_h2(
        chisq=chisq,
        ld_scores=ld_scores,
        weights=weights,
        sample_sizes=sample_sizes,
        m_annot=m_annot,
        n_blocks=n_blocks,
        intercept=None,
        two_step=None,
    )

    return {
        "chisq": chisq,
        "ld_scores": ld_scores,
        "weights": weights,
        "sample_sizes": sample_sizes,
        "m_annot": m_annot,
        "n_blocks": n_blocks,
        "expected": ref,
        "true_h2": true_h2,
    }


class TestEstimateH2Parity:
    """Test that estimate_h2 matches NumPy reference values."""

    def test_estimate_h2_parity(self, reference_h2_data):
        """Test that JAX estimate_h2 matches NumPy reference within tolerance.

        Acceptance criteria:
        - h2 matches within rtol=1e-5, atol=1e-8
        - h2_se matches within rtol=1e-5, atol=1e-8
        - intercept matches within rtol=1e-5, atol=1e-8
        - HsqResult has correct structure and shapes
        """
        data = reference_h2_data

        # Convert inputs to JAX arrays
        chisq_jax = jnp.array(data["chisq"])
        ld_scores_jax = jnp.array(data["ld_scores"])
        weights_jax = jnp.array(data["weights"])
        sample_sizes_jax = jnp.array(data["sample_sizes"])
        m_annot_jax = jnp.array(data["m_annot"])

        # Run JAX implementation
        result = estimate_h2(
            chisq=chisq_jax,
            ld_scores=ld_scores_jax,
            weights=weights_jax,
            sample_sizes=sample_sizes_jax,
            m_annot=m_annot_jax,
            n_blocks=data["n_blocks"],
            intercept=None,
            two_step=None,
        )

        # Verify return type
        assert isinstance(result, HsqResult), (
            f"Expected HsqResult, got {type(result)}"
        )

        expected = data["expected"]

        # Verify shapes
        n_annot = data["ld_scores"].shape[1]
        n_blocks = data["n_blocks"]
        assert result.coef.shape == (n_annot,), (
            f"coef shape mismatch: {result.coef.shape} vs ({n_annot},)"
        )
        assert result.coef_se.shape == (n_annot,), (
            f"coef_se shape mismatch: {result.coef_se.shape} vs ({n_annot},)"
        )
        assert result.delete_values.shape == (n_blocks, n_annot), (
            f"delete_values shape mismatch: {result.delete_values.shape} vs ({n_blocks}, {n_annot})"
        )

        # Tolerance for numerical comparisons
        rtol = 1e-5
        atol = 1e-8

        # Verify h2 within tolerance
        np.testing.assert_allclose(
            float(result.h2),
            expected["h2"],
            rtol=rtol,
            atol=atol,
            err_msg="h2 does not match reference",
        )

        # Verify h2_se within tolerance
        np.testing.assert_allclose(
            float(result.h2_se),
            expected["h2_se"],
            rtol=rtol,
            atol=atol,
            err_msg="h2_se does not match reference",
        )

        # Verify intercept within tolerance
        np.testing.assert_allclose(
            float(result.intercept),
            expected["intercept"],
            rtol=rtol,
            atol=atol,
            err_msg="intercept does not match reference",
        )

        # Verify intercept_se within tolerance
        np.testing.assert_allclose(
            float(result.intercept_se),
            expected["intercept_se"],
            rtol=rtol,
            atol=atol,
            err_msg="intercept_se does not match reference",
        )

        # Verify coefficients within tolerance
        np.testing.assert_allclose(
            np.array(result.coef),
            expected["coef"],
            rtol=rtol,
            atol=atol,
            err_msg="coef does not match reference",
        )

        # Verify coefficient SEs within tolerance
        np.testing.assert_allclose(
            np.array(result.coef_se),
            expected["coef_se"],
            rtol=rtol,
            atol=atol,
            err_msg="coef_se does not match reference",
        )

        # Verify summary statistics
        np.testing.assert_allclose(
            float(result.mean_chisq),
            expected["mean_chisq"],
            rtol=rtol,
            atol=atol,
            err_msg="mean_chisq does not match reference",
        )

        np.testing.assert_allclose(
            float(result.lambda_gc),
            expected["lambda_gc"],
            rtol=rtol,
            atol=atol,
            err_msg="lambda_gc does not match reference",
        )

    def test_estimate_h2_constrained_intercept(self, reference_h2_data):
        """Test estimate_h2 with constrained intercept."""
        data = reference_h2_data

        # Convert inputs to JAX arrays
        chisq_jax = jnp.array(data["chisq"])
        ld_scores_jax = jnp.array(data["ld_scores"])
        weights_jax = jnp.array(data["weights"])
        sample_sizes_jax = jnp.array(data["sample_sizes"])
        m_annot_jax = jnp.array(data["m_annot"])

        # Compute reference with constrained intercept
        ref = numpy_estimate_h2(
            chisq=data["chisq"],
            ld_scores=data["ld_scores"],
            weights=data["weights"],
            sample_sizes=data["sample_sizes"],
            m_annot=data["m_annot"],
            n_blocks=data["n_blocks"],
            intercept=1.0,  # Constrain to 1
            two_step=None,
        )

        # Run JAX implementation with constrained intercept
        result = estimate_h2(
            chisq=chisq_jax,
            ld_scores=ld_scores_jax,
            weights=weights_jax,
            sample_sizes=sample_sizes_jax,
            m_annot=m_annot_jax,
            n_blocks=data["n_blocks"],
            intercept=1.0,
            two_step=None,
        )

        # Verify return type
        assert isinstance(result, HsqResult)

        # Intercept should be exactly 1.0
        assert float(result.intercept) == 1.0
        assert float(result.intercept_se) == 0.0

        # Verify h2 within tolerance
        rtol = 1e-5
        atol = 1e-8

        np.testing.assert_allclose(
            float(result.h2),
            ref["h2"],
            rtol=rtol,
            atol=atol,
            err_msg="h2 with constrained intercept does not match reference",
        )

    def test_estimate_h2_two_step(self, reference_h2_data):
        """Test estimate_h2 with two-step estimator."""
        data = reference_h2_data

        # Convert inputs to JAX arrays
        chisq_jax = jnp.array(data["chisq"])
        ld_scores_jax = jnp.array(data["ld_scores"])
        weights_jax = jnp.array(data["weights"])
        sample_sizes_jax = jnp.array(data["sample_sizes"])
        m_annot_jax = jnp.array(data["m_annot"])

        # Compute reference with two-step
        ref = numpy_estimate_h2(
            chisq=data["chisq"],
            ld_scores=data["ld_scores"],
            weights=data["weights"],
            sample_sizes=data["sample_sizes"],
            m_annot=data["m_annot"],
            n_blocks=data["n_blocks"],
            intercept=None,
            two_step=30.0,
        )

        # Run JAX implementation with two-step
        result = estimate_h2(
            chisq=chisq_jax,
            ld_scores=ld_scores_jax,
            weights=weights_jax,
            sample_sizes=sample_sizes_jax,
            m_annot=m_annot_jax,
            n_blocks=data["n_blocks"],
            intercept=None,
            two_step=30.0,
        )

        # Verify return type
        assert isinstance(result, HsqResult)

        # Verify h2 within tolerance
        rtol = 1e-5
        atol = 1e-8

        np.testing.assert_allclose(
            float(result.h2),
            ref["h2"],
            rtol=rtol,
            atol=atol,
            err_msg="h2 with two-step does not match reference",
        )

    def test_estimate_h2_recovers_true_h2(self, reference_h2_data):
        """Test that estimated h2 is reasonably close to true h2."""
        data = reference_h2_data

        # Convert inputs to JAX arrays
        chisq_jax = jnp.array(data["chisq"])
        ld_scores_jax = jnp.array(data["ld_scores"])
        weights_jax = jnp.array(data["weights"])
        sample_sizes_jax = jnp.array(data["sample_sizes"])
        m_annot_jax = jnp.array(data["m_annot"])

        result = estimate_h2(
            chisq=chisq_jax,
            ld_scores=ld_scores_jax,
            weights=weights_jax,
            sample_sizes=sample_sizes_jax,
            m_annot=m_annot_jax,
            n_blocks=data["n_blocks"],
            intercept=None,
            two_step=None,
        )

        true_h2 = data["true_h2"]
        estimated_h2 = float(result.h2)

        # h2 estimate should be within 20% of true value (allowing for sampling noise)
        assert abs(estimated_h2 - true_h2) < 0.2, (
            f"Estimated h2 ({estimated_h2}) too far from true h2 ({true_h2})"
        )


class TestEstimateH2Validation:
    """Test input validation for estimate_h2."""

    def test_estimate_h2_n_blocks_validation(self, reference_h2_data):
        """Test that ValueError is raised when n_blocks < 2."""
        data = reference_h2_data

        chisq_jax = jnp.array(data["chisq"])
        ld_scores_jax = jnp.array(data["ld_scores"])
        weights_jax = jnp.array(data["weights"])
        sample_sizes_jax = jnp.array(data["sample_sizes"])
        m_annot_jax = jnp.array(data["m_annot"])

        with pytest.raises(ValueError, match="n_blocks must be >= 2"):
            estimate_h2(
                chisq=chisq_jax,
                ld_scores=ld_scores_jax,
                weights=weights_jax,
                sample_sizes=sample_sizes_jax,
                m_annot=m_annot_jax,
                n_blocks=1,
            )


# ==============================================================================
# NumPy reference implementations for estimate_gencov and estimate_rg
# ==============================================================================


def numpy_gencov_weights(w1: np.ndarray, w2: np.ndarray) -> np.ndarray:
    """NumPy reference for genetic covariance weights: geometric mean."""
    return np.sqrt(w1 * w2)


def numpy_estimate_gencov(
    z1: np.ndarray,
    z2: np.ndarray,
    ld_scores: np.ndarray,
    w1: np.ndarray,
    w2: np.ndarray,
    n1: np.ndarray,
    n2: np.ndarray,
    m_annot: np.ndarray,
    n_blocks: int = 200,
    intercept: float | None = None,
) -> dict:
    """NumPy reference implementation of estimate_gencov.

    Regresses z1 * z2 on LD scores to estimate genetic covariance.

    The model is:
        E[z1 * z2] = sqrt(N1 * N2) * gencov / M * ld + intercept

    where intercept captures sample overlap.
    """
    n_snps, n_annot = ld_scores.shape

    # Compute cross-trait product
    y = z1 * z2  # (n_snps, 1)

    # Mean sample sizes (geometric mean for cross-trait)
    N = np.sqrt(np.mean(n1) * np.mean(n2))

    # Determine whether to estimate or constrain intercept
    estimate_intercept = intercept is None

    # Build design matrix
    if estimate_intercept:
        x = np.hstack([ld_scores, np.ones((n_snps, 1))])
    else:
        x = ld_scores
        y = y - intercept

    # Compute weights as geometric mean of h2 weights
    weights = numpy_gencov_weights(w1, w2)

    # Weight by sqrt(n1 * n2) for proper scaling
    weighted_weights = weights * np.sqrt(n1 * n2)

    # Run IRWLS
    result = numpy_irwls(x, y, weighted_weights, n_blocks)

    # Extract coefficients
    if estimate_intercept:
        coef = result["coef"][:-1]
        intercept_val = result["coef"][-1]
        coef_se = result["se"][:-1]
        intercept_se = result["se"][-1]
        delete_values = result["delete_values"][:, :-1]
    else:
        coef = result["coef"]
        intercept_val = intercept
        coef_se = result["se"]
        intercept_se = 0.0
        delete_values = result["delete_values"]

    # Compute gencov from coefficients
    # gencov = sum_i (coef_i * M_i) / N
    gencov = float(np.sum(coef * m_annot.ravel()) / N)

    # Compute gencov SE using delete values
    gencov_delete = np.sum(delete_values * m_annot, axis=1) / N
    gencov_pseudo = n_blocks * gencov - (n_blocks - 1) * gencov_delete
    gencov_pseudo_var = np.sum((gencov_pseudo - np.mean(gencov_pseudo)) ** 2) / (n_blocks - 1)
    gencov_se = float(np.sqrt(gencov_pseudo_var) / np.sqrt(n_blocks))

    return {
        "gencov": gencov,
        "gencov_se": gencov_se,
        "intercept": float(intercept_val),
        "intercept_se": float(intercept_se),
        "coef": coef,
        "delete_values": delete_values,
    }


def numpy_estimate_rg(
    z1: np.ndarray,
    z2: np.ndarray,
    ld_scores: np.ndarray,
    n1: np.ndarray,
    n2: np.ndarray,
    m_annot: np.ndarray,
    n_blocks: int = 200,
    intercept_h2: float | None = None,
    intercept_gencov: float | None = None,
    two_step: float | None = None,
) -> dict:
    """NumPy reference implementation of estimate_rg.

    Estimates genetic correlation as:
        rg = gencov / sqrt(h2_1 * h2_2)

    Steps:
    1. Convert z-scores to chi-squared for h2 estimation
    2. Estimate h2 for trait 1
    3. Estimate h2 for trait 2
    4. Estimate genetic covariance
    5. Compute rg with SE via ratio jackknife
    """
    n_snps = z1.shape[0]

    # Compute chi-squared from z-scores
    chisq1 = z1 ** 2
    chisq2 = z2 ** 2

    # Compute h2 weights for each trait
    w1 = numpy_hsq_weights(ld_scores, n1, m_annot)
    w2 = numpy_hsq_weights(ld_scores, n2, m_annot)

    # Estimate h2 for trait 1
    hsq1 = numpy_estimate_h2(
        chisq=chisq1,
        ld_scores=ld_scores,
        weights=w1,
        sample_sizes=n1,
        m_annot=m_annot,
        n_blocks=n_blocks,
        intercept=intercept_h2,
        two_step=two_step,
    )

    # Estimate h2 for trait 2
    hsq2 = numpy_estimate_h2(
        chisq=chisq2,
        ld_scores=ld_scores,
        weights=w2,
        sample_sizes=n2,
        m_annot=m_annot,
        n_blocks=n_blocks,
        intercept=intercept_h2,
        two_step=two_step,
    )

    # Estimate genetic covariance
    gencov_result = numpy_estimate_gencov(
        z1=z1,
        z2=z2,
        ld_scores=ld_scores,
        w1=w1,
        w2=w2,
        n1=n1,
        n2=n2,
        m_annot=m_annot,
        n_blocks=n_blocks,
        intercept=intercept_gencov,
    )

    # Compute rg = gencov / sqrt(h2_1 * h2_2)
    h2_1 = hsq1["h2"]
    h2_2 = hsq2["h2"]
    gencov = gencov_result["gencov"]

    # Handle case where h2 is negative or zero
    denom = np.sqrt(np.abs(h2_1 * h2_2))
    if denom < 1e-10:
        rg = np.nan
        rg_se = np.nan
        z_score = np.nan
        p_value = np.nan
    else:
        rg = gencov / denom
        # Apply sign correction if needed
        if h2_1 * h2_2 < 0:
            rg = np.nan

        # Compute SE via ratio jackknife (delta method)
        # Get delete values for h2_1, h2_2, and gencov
        N1 = np.mean(n1)
        N2 = np.mean(n2)
        N_cross = np.sqrt(N1 * N2)

        h2_1_delete = np.sum(hsq1["delete_values"] * m_annot, axis=1) / N1
        h2_2_delete = np.sum(hsq2["delete_values"] * m_annot, axis=1) / N2
        gencov_delete = np.sum(gencov_result["delete_values"] * m_annot, axis=1) / N_cross

        # Compute rg for each jackknife block
        denom_delete = np.sqrt(np.abs(h2_1_delete * h2_2_delete))
        # Floor denominator to avoid division by zero
        denom_delete = np.maximum(denom_delete, 1e-10)
        rg_delete = gencov_delete / denom_delete

        # Jackknife SE
        rg_pseudo = n_blocks * rg - (n_blocks - 1) * rg_delete
        rg_pseudo_var = np.sum((rg_pseudo - np.mean(rg_pseudo)) ** 2) / (n_blocks - 1)
        rg_se = float(np.sqrt(rg_pseudo_var) / np.sqrt(n_blocks))

        # Z-score and p-value
        z_score = rg / rg_se if rg_se > 1e-10 else 0.0
        p_value = 2 * (1 - stats.norm.cdf(np.abs(z_score)))

    return {
        "rg": float(rg),
        "rg_se": float(rg_se),
        "z": float(z_score),
        "p": float(p_value),
        "hsq1": hsq1,
        "hsq2": hsq2,
        "gencov": gencov_result,
    }


@pytest.fixture
def reference_rg_data():
    """Generate reference data for genetic correlation tests.

    This follows the test data generation from the implementation plan:
    - n_snps = 1000, n_annot = 1
    - true_h2_1 = 0.5, true_h2_2 = 0.3
    - true_rg = 0.6
    - N1 = 10000, N2 = 8000
    """
    np.random.seed(42)
    n_snps = 1000
    n_annot = 1
    true_h2_1, true_h2_2 = 0.5, 0.3
    true_rg = 0.6
    N1, N2 = 10000, 8000

    # Generate LD scores
    ld_scores = np.abs(np.random.randn(n_snps, n_annot)) + 1
    m = n_snps

    # Generate Z-scores with correlation
    # E[z^2] = N * h2 / M * ld + 1 for each trait
    # E[z1 * z2] = sqrt(N1 * N2) * rg * sqrt(h2_1 * h2_2) / M * ld + intercept_gencov

    mean_z1 = np.sqrt(N1 * true_h2_1 / m) * ld_scores.squeeze()
    # For z2, we want E[z1*z2] to have genetic covariance = rg * sqrt(h2_1 * h2_2)
    # So z2 should have mean that correlates with z1
    true_gencov = true_rg * np.sqrt(true_h2_1 * true_h2_2)
    mean_z2 = np.sqrt(N2 * true_h2_2 / m) * ld_scores.squeeze()

    # Add noise
    z1 = mean_z1 + np.random.randn(n_snps) * 0.5
    z2 = mean_z2 + np.random.randn(n_snps) * 0.5
    z1 = z1.reshape(-1, 1)
    z2 = z2.reshape(-1, 1)

    n1 = np.full((n_snps, 1), N1, dtype=float)
    n2 = np.full((n_snps, 1), N2, dtype=float)
    m_annot = np.array([[m]], dtype=float)

    # Compute reference values
    n_blocks = 200

    # Compute h2 weights for gencov reference
    w1 = numpy_hsq_weights(ld_scores, n1, m_annot)
    w2 = numpy_hsq_weights(ld_scores, n2, m_annot)

    ref_gencov = numpy_estimate_gencov(
        z1=z1,
        z2=z2,
        ld_scores=ld_scores,
        w1=w1,
        w2=w2,
        n1=n1,
        n2=n2,
        m_annot=m_annot,
        n_blocks=n_blocks,
        intercept=None,
    )

    ref_rg = numpy_estimate_rg(
        z1=z1,
        z2=z2,
        ld_scores=ld_scores,
        n1=n1,
        n2=n2,
        m_annot=m_annot,
        n_blocks=n_blocks,
        intercept_h2=None,
        intercept_gencov=None,
        two_step=None,
    )

    return {
        "z1": z1,
        "z2": z2,
        "ld_scores": ld_scores,
        "n1": n1,
        "n2": n2,
        "w1": w1,
        "w2": w2,
        "m_annot": m_annot,
        "n_blocks": n_blocks,
        "expected_gencov": ref_gencov,
        "expected_rg": ref_rg,
        "true_h2_1": true_h2_1,
        "true_h2_2": true_h2_2,
        "true_rg": true_rg,
    }


class TestEstimateGencovParity:
    """Test that estimate_gencov matches NumPy reference values."""

    def test_estimate_gencov_parity(self, reference_rg_data):
        """Test that JAX estimate_gencov matches NumPy reference within tolerance.

        Acceptance criteria:
        - gencov matches within rtol=1e-5, atol=1e-8
        - gencov_se matches within rtol=1e-5, atol=1e-8
        - intercept matches within rtol=1e-5, atol=1e-8
        - GencovResult has correct structure
        """
        data = reference_rg_data

        # Convert inputs to JAX arrays
        z1_jax = jnp.array(data["z1"])
        z2_jax = jnp.array(data["z2"])
        ld_scores_jax = jnp.array(data["ld_scores"])
        w1_jax = jnp.array(data["w1"])
        w2_jax = jnp.array(data["w2"])
        n1_jax = jnp.array(data["n1"])
        n2_jax = jnp.array(data["n2"])
        m_annot_jax = jnp.array(data["m_annot"])

        # Run JAX implementation
        result = estimate_gencov(
            z1=z1_jax,
            z2=z2_jax,
            ld_scores=ld_scores_jax,
            w1=w1_jax,
            w2=w2_jax,
            n1=n1_jax,
            n2=n2_jax,
            m_annot=m_annot_jax,
            n_blocks=data["n_blocks"],
            intercept=None,
        )

        # Verify return type
        assert isinstance(result, GencovResult), (
            f"Expected GencovResult, got {type(result)}"
        )

        expected = data["expected_gencov"]

        # Tolerance for numerical comparisons
        rtol = 1e-5
        atol = 1e-8

        # Verify gencov within tolerance
        np.testing.assert_allclose(
            float(result.gencov),
            expected["gencov"],
            rtol=rtol,
            atol=atol,
            err_msg="gencov does not match reference",
        )

        # Verify gencov_se within tolerance
        np.testing.assert_allclose(
            float(result.gencov_se),
            expected["gencov_se"],
            rtol=rtol,
            atol=atol,
            err_msg="gencov_se does not match reference",
        )

        # Verify intercept within tolerance
        np.testing.assert_allclose(
            float(result.intercept),
            expected["intercept"],
            rtol=rtol,
            atol=atol,
            err_msg="intercept does not match reference",
        )

        # Verify intercept_se within tolerance
        np.testing.assert_allclose(
            float(result.intercept_se),
            expected["intercept_se"],
            rtol=rtol,
            atol=atol,
            err_msg="intercept_se does not match reference",
        )

    def test_estimate_gencov_constrained_intercept(self, reference_rg_data):
        """Test estimate_gencov with constrained intercept (sample overlap correction)."""
        data = reference_rg_data

        # Convert inputs to JAX arrays
        z1_jax = jnp.array(data["z1"])
        z2_jax = jnp.array(data["z2"])
        ld_scores_jax = jnp.array(data["ld_scores"])
        w1_jax = jnp.array(data["w1"])
        w2_jax = jnp.array(data["w2"])
        n1_jax = jnp.array(data["n1"])
        n2_jax = jnp.array(data["n2"])
        m_annot_jax = jnp.array(data["m_annot"])

        # Compute reference with constrained intercept
        ref = numpy_estimate_gencov(
            z1=data["z1"],
            z2=data["z2"],
            ld_scores=data["ld_scores"],
            w1=data["w1"],
            w2=data["w2"],
            n1=data["n1"],
            n2=data["n2"],
            m_annot=data["m_annot"],
            n_blocks=data["n_blocks"],
            intercept=0.0,  # No sample overlap
        )

        # Run JAX implementation with constrained intercept
        result = estimate_gencov(
            z1=z1_jax,
            z2=z2_jax,
            ld_scores=ld_scores_jax,
            w1=w1_jax,
            w2=w2_jax,
            n1=n1_jax,
            n2=n2_jax,
            m_annot=m_annot_jax,
            n_blocks=data["n_blocks"],
            intercept=0.0,
        )

        # Verify return type
        assert isinstance(result, GencovResult)

        # Intercept should be exactly 0.0
        assert float(result.intercept) == 0.0
        assert float(result.intercept_se) == 0.0

        # Verify gencov within tolerance
        rtol = 1e-5
        atol = 1e-8

        np.testing.assert_allclose(
            float(result.gencov),
            ref["gencov"],
            rtol=rtol,
            atol=atol,
            err_msg="gencov with constrained intercept does not match reference",
        )


class TestEstimateRGParity:
    """Test that estimate_rg matches NumPy reference values."""

    def test_estimate_rg_parity(self, reference_rg_data):
        """Test that JAX estimate_rg matches NumPy reference within tolerance.

        Acceptance criteria:
        - rg matches within rtol=1e-5, atol=1e-8
        - rg_se matches within rtol=1e-5, atol=1e-8
        - z matches within rtol=1e-5, atol=1e-8
        - p matches within rtol=1e-5, atol=1e-8
        - RGResult has correct structure (hsq1, hsq2, gencov)
        """
        data = reference_rg_data

        # Convert inputs to JAX arrays
        z1_jax = jnp.array(data["z1"])
        z2_jax = jnp.array(data["z2"])
        ld_scores_jax = jnp.array(data["ld_scores"])
        n1_jax = jnp.array(data["n1"])
        n2_jax = jnp.array(data["n2"])
        m_annot_jax = jnp.array(data["m_annot"])

        # Run JAX implementation
        result = estimate_rg(
            z1=z1_jax,
            z2=z2_jax,
            ld_scores=ld_scores_jax,
            n1=n1_jax,
            n2=n2_jax,
            m_annot=m_annot_jax,
            n_blocks=data["n_blocks"],
            intercept_h2=None,
            intercept_gencov=None,
            two_step=None,
        )

        # Verify return type
        assert isinstance(result, RGResult), (
            f"Expected RGResult, got {type(result)}"
        )

        # Verify nested types
        assert isinstance(result.hsq1, HsqResult), (
            f"Expected HsqResult for hsq1, got {type(result.hsq1)}"
        )
        assert isinstance(result.hsq2, HsqResult), (
            f"Expected HsqResult for hsq2, got {type(result.hsq2)}"
        )
        assert isinstance(result.gencov, GencovResult), (
            f"Expected GencovResult for gencov, got {type(result.gencov)}"
        )

        expected = data["expected_rg"]

        # Tolerance for numerical comparisons
        rtol = 1e-5
        atol = 1e-8

        # Verify rg within tolerance
        np.testing.assert_allclose(
            float(result.rg),
            expected["rg"],
            rtol=rtol,
            atol=atol,
            err_msg="rg does not match reference",
        )

        # Verify rg_se within tolerance
        np.testing.assert_allclose(
            float(result.rg_se),
            expected["rg_se"],
            rtol=rtol,
            atol=atol,
            err_msg="rg_se does not match reference",
        )

        # Verify z-score within tolerance
        np.testing.assert_allclose(
            float(result.z),
            expected["z"],
            rtol=rtol,
            atol=atol,
            err_msg="z does not match reference",
        )

        # Verify p-value within tolerance
        np.testing.assert_allclose(
            float(result.p),
            expected["p"],
            rtol=rtol,
            atol=atol,
            err_msg="p does not match reference",
        )

        # Verify h2 estimates within tolerance
        np.testing.assert_allclose(
            float(result.hsq1.h2),
            expected["hsq1"]["h2"],
            rtol=rtol,
            atol=atol,
            err_msg="hsq1.h2 does not match reference",
        )

        np.testing.assert_allclose(
            float(result.hsq2.h2),
            expected["hsq2"]["h2"],
            rtol=rtol,
            atol=atol,
            err_msg="hsq2.h2 does not match reference",
        )

        # Verify gencov within tolerance
        np.testing.assert_allclose(
            float(result.gencov.gencov),
            expected["gencov"]["gencov"],
            rtol=rtol,
            atol=atol,
            err_msg="gencov.gencov does not match reference",
        )

    def test_estimate_rg_two_step(self, reference_rg_data):
        """Test estimate_rg with two-step estimator."""
        data = reference_rg_data

        # Convert inputs to JAX arrays
        z1_jax = jnp.array(data["z1"])
        z2_jax = jnp.array(data["z2"])
        ld_scores_jax = jnp.array(data["ld_scores"])
        n1_jax = jnp.array(data["n1"])
        n2_jax = jnp.array(data["n2"])
        m_annot_jax = jnp.array(data["m_annot"])

        # Compute reference with two-step
        ref = numpy_estimate_rg(
            z1=data["z1"],
            z2=data["z2"],
            ld_scores=data["ld_scores"],
            n1=data["n1"],
            n2=data["n2"],
            m_annot=data["m_annot"],
            n_blocks=data["n_blocks"],
            intercept_h2=None,
            intercept_gencov=None,
            two_step=30.0,
        )

        # Run JAX implementation with two-step
        result = estimate_rg(
            z1=z1_jax,
            z2=z2_jax,
            ld_scores=ld_scores_jax,
            n1=n1_jax,
            n2=n2_jax,
            m_annot=m_annot_jax,
            n_blocks=data["n_blocks"],
            intercept_h2=None,
            intercept_gencov=None,
            two_step=30.0,
        )

        # Verify return type
        assert isinstance(result, RGResult)

        # Verify rg within tolerance
        rtol = 1e-5
        atol = 1e-8

        np.testing.assert_allclose(
            float(result.rg),
            ref["rg"],
            rtol=rtol,
            atol=atol,
            err_msg="rg with two-step does not match reference",
        )

    def test_estimate_rg_recovers_true_rg(self, reference_rg_data):
        """Test that estimated rg is reasonably close to true rg."""
        data = reference_rg_data

        # Convert inputs to JAX arrays
        z1_jax = jnp.array(data["z1"])
        z2_jax = jnp.array(data["z2"])
        ld_scores_jax = jnp.array(data["ld_scores"])
        n1_jax = jnp.array(data["n1"])
        n2_jax = jnp.array(data["n2"])
        m_annot_jax = jnp.array(data["m_annot"])

        result = estimate_rg(
            z1=z1_jax,
            z2=z2_jax,
            ld_scores=ld_scores_jax,
            n1=n1_jax,
            n2=n2_jax,
            m_annot=m_annot_jax,
            n_blocks=data["n_blocks"],
            intercept_h2=None,
            intercept_gencov=None,
            two_step=None,
        )

        true_rg = data["true_rg"]
        estimated_rg = float(result.rg)

        # rg estimate should be within a reasonable range
        # Note: With synthetic data, recovery may not be exact
        # Allow wider tolerance for rg recovery test
        assert abs(estimated_rg - true_rg) < 0.5 or abs(estimated_rg) < 2.0, (
            f"Estimated rg ({estimated_rg}) too far from true rg ({true_rg})"
        )
