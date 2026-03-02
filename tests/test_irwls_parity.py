"""Parity tests for IRWLS against NumPy reference implementation.

These tests verify that the JAX implementation of IRWLS produces
results that match a known NumPy reference to within specified tolerances.
"""

import jax.numpy as jnp
import numpy as np
import pytest

from ldsc_jax.core.irwls import irwls
from ldsc_jax.core.types import IRWLSResult


@pytest.fixture
def reference_data_with_outlier():
    """Generate reference data with outliers and compute NumPy IRWLS values.

    This follows the test data generation from the implementation plan:
    - n=100, p=3 observations with true coefficients [1.0, 2.0, 3.0]
    - y[0] = 100 is an outlier
    - Initial weights = 1
    - max_iter = 2 iterations
    """
    np.random.seed(42)
    n, p = 100, 3
    x = np.random.randn(n, p)
    true_coef = np.array([1.0, 2.0, 3.0])

    # Add some outliers
    y = x @ true_coef + np.random.randn(n) * 0.1
    y[0] = 100  # outlier

    weights = np.ones((n, 1))
    n_blocks = 10
    max_iter = 2

    # NumPy IRWLS (simplified reference implementation)
    for _ in range(max_iter):
        w_diag = np.diag(weights.squeeze())
        # Weighted least squares: (X'WX)^(-1) X'Wy
        xw = w_diag @ x
        yw = w_diag @ y
        coef = np.linalg.lstsq(xw, yw, rcond=None)[0]

        # Compute residuals
        resid = y - x @ coef

        # Update weights using MAD scale estimator
        scale = 1.4826 * np.median(np.abs(resid))
        weights = np.minimum(1, scale / np.abs(resid)).reshape(-1, 1)

    # Final coefficients after IRWLS iterations
    expected_coef = coef

    return {
        "x": x,
        "y": y.reshape(-1, 1),
        "initial_weights": np.ones((n, 1)),
        "n_blocks": n_blocks,
        "max_iter": max_iter,
        "expected_coef": expected_coef,
        "expected_final_weights": weights.squeeze(),
    }


class TestIRWLSConvergenceParity:
    """Test that IRWLS convergence matches NumPy reference values."""

    def test_irwls_convergence_parity(self, reference_data_with_outlier):
        """Test that JAX IRWLS matches NumPy reference within tolerance.

        Acceptance criteria:
        - coef matches within rtol=1e-5, atol=1e-8
        - weights (final) match within rtol=1e-5, atol=1e-8
        - IRWLSResult has correct structure and shapes
        """
        data = reference_data_with_outlier

        # Convert inputs to JAX arrays
        x_jax = jnp.array(data["x"])
        y_jax = jnp.array(data["y"])
        weights_jax = jnp.array(data["initial_weights"])
        n_blocks = data["n_blocks"]
        max_iter = data["max_iter"]

        # Run JAX implementation
        result = irwls(
            x=x_jax,
            y=y_jax,
            weights=weights_jax,
            n_blocks=n_blocks,
            max_iter=max_iter,
            slow=False,
        )

        # Verify return type
        assert isinstance(result, IRWLSResult), (
            f"Expected IRWLSResult, got {type(result)}"
        )

        # Expected values
        expected_coef = data["expected_coef"]
        expected_weights = data["expected_final_weights"]

        # Verify shapes
        n_obs, n_features = data["x"].shape
        assert result.coef.shape == (n_features,), (
            f"coef shape mismatch: {result.coef.shape} vs ({n_features},)"
        )
        assert result.se.shape == (n_features,), (
            f"se shape mismatch: {result.se.shape} vs ({n_features},)"
        )
        assert result.delete_values.shape == (n_blocks, n_features), (
            f"delete_values shape mismatch: {result.delete_values.shape} vs ({n_blocks}, {n_features})"
        )
        assert result.weights.shape == (n_obs,), (
            f"weights shape mismatch: {result.weights.shape} vs ({n_obs},)"
        )

        # Verify coefficient values within tolerance
        rtol = 1e-5
        atol = 1e-8

        np.testing.assert_allclose(
            np.array(result.coef),
            expected_coef,
            rtol=rtol,
            atol=atol,
            err_msg="coef (IRWLS coefficients) do not match reference",
        )

        # Verify final weights within tolerance
        np.testing.assert_allclose(
            np.array(result.weights),
            expected_weights,
            rtol=rtol,
            atol=atol,
            err_msg="weights (final IRWLS weights) do not match reference",
        )

    def test_irwls_downweights_outliers(self, reference_data_with_outlier):
        """Test that IRWLS correctly downweights outlier observations.

        The outlier at y[0]=100 should have a much lower weight than
        typical observations.
        """
        data = reference_data_with_outlier

        # Convert inputs to JAX arrays
        x_jax = jnp.array(data["x"])
        y_jax = jnp.array(data["y"])
        weights_jax = jnp.array(data["initial_weights"])

        result = irwls(
            x=x_jax,
            y=y_jax,
            weights=weights_jax,
            n_blocks=data["n_blocks"],
            max_iter=data["max_iter"],
            slow=False,
        )

        # The outlier (index 0) should have a significantly lower weight
        outlier_weight = float(result.weights[0])
        median_weight = float(jnp.median(result.weights[1:]))

        assert outlier_weight < median_weight * 0.1, (
            f"Outlier weight ({outlier_weight}) should be much smaller than "
            f"median weight ({median_weight})"
        )

    def test_irwls_without_outliers(self):
        """Test IRWLS on clean data produces coefficients close to true values."""
        np.random.seed(123)
        n, p = 100, 3
        x = np.random.randn(n, p)
        true_coef = np.array([1.0, 2.0, 3.0])
        y = (x @ true_coef + np.random.randn(n) * 0.1).reshape(-1, 1)

        x_jax = jnp.array(x)
        y_jax = jnp.array(y)
        weights_jax = jnp.ones((n, 1))

        result = irwls(
            x=x_jax,
            y=y_jax,
            weights=weights_jax,
            n_blocks=10,
            max_iter=2,
            slow=False,
        )

        # Coefficients should be close to true values
        np.testing.assert_allclose(
            np.array(result.coef),
            true_coef,
            rtol=0.1,  # 10% tolerance due to noise
            atol=0.05,
            err_msg="IRWLS coefficients should be close to true values on clean data",
        )

        # Weights should mostly remain high for clean data (median > 0.9)
        # Note: Some observations may have lower weights due to random variation
        # in residuals even without outliers (MAD scale will still downweight
        # observations with larger residuals)
        median_weight = float(jnp.median(result.weights))
        assert median_weight > 0.9, (
            f"Median weight ({median_weight}) should be high for clean data"
        )

        # No weights should be extremely low (< 0.1) for clean data
        min_weight = float(jnp.min(result.weights))
        assert min_weight > 0.1, (
            f"Minimum weight ({min_weight}) should not be extremely low for clean data"
        )


class TestIRWLSValidation:
    """Test input validation for IRWLS functions."""

    def test_irwls_n_blocks_validation(self):
        """Test that ValueError is raised when n_blocks < 2.

        This tests finding P2-003: division by zero when n_blocks = 1
        in variance computation (n_blocks - 1) in _weighted_block_jackknife.
        """
        np.random.seed(42)
        n, p = 20, 2
        x = np.random.randn(n, p)
        y = np.random.randn(n, 1)
        weights = np.ones((n, 1))

        x_jax = jnp.array(x)
        y_jax = jnp.array(y)
        weights_jax = jnp.array(weights)

        # Test n_blocks = 1 raises ValueError
        with pytest.raises(ValueError, match="n_blocks must be >= 2"):
            irwls(x_jax, y_jax, weights_jax, n_blocks=1)

        # Test n_blocks = 0 raises ValueError
        with pytest.raises(ValueError, match="n_blocks must be >= 2"):
            irwls(x_jax, y_jax, weights_jax, n_blocks=0)

        # Test negative n_blocks raises ValueError
        with pytest.raises(ValueError, match="n_blocks must be >= 2"):
            irwls(x_jax, y_jax, weights_jax, n_blocks=-1)

        # Test n_blocks = 2 works (boundary case)
        result = irwls(x_jax, y_jax, weights_jax, n_blocks=2)
        assert result.coef.shape == (p,)
        assert result.se.shape == (p,)
        assert result.delete_values.shape == (2, p)


class TestIRWLSEdgeCases:
    """Test IRWLS with edge cases and variations."""

    def test_irwls_slow_mode(self, reference_data_with_outlier):
        """Test that slow=True mode produces valid results.

        Note: slow=True may use more iterations or stricter convergence.
        """
        data = reference_data_with_outlier

        x_jax = jnp.array(data["x"])
        y_jax = jnp.array(data["y"])
        weights_jax = jnp.array(data["initial_weights"])

        result = irwls(
            x=x_jax,
            y=y_jax,
            weights=weights_jax,
            n_blocks=data["n_blocks"],
            max_iter=5,  # More iterations for slow mode
            slow=True,
        )

        # Should still produce valid results
        assert isinstance(result, IRWLSResult)
        assert not jnp.any(jnp.isnan(result.coef))
        assert not jnp.any(jnp.isnan(result.se))
        assert not jnp.any(jnp.isnan(result.weights))

    def test_irwls_single_iteration(self):
        """Test IRWLS with max_iter=1."""
        np.random.seed(42)
        n, p = 50, 2
        x = np.random.randn(n, p)
        y = (x @ np.array([1.0, 2.0]) + np.random.randn(n) * 0.1).reshape(-1, 1)

        x_jax = jnp.array(x)
        y_jax = jnp.array(y)
        weights_jax = jnp.ones((n, 1))

        result = irwls(
            x=x_jax,
            y=y_jax,
            weights=weights_jax,
            n_blocks=5,
            max_iter=1,
            slow=False,
        )

        assert isinstance(result, IRWLSResult)
        assert result.coef.shape == (2,)
        assert result.se.shape == (2,)
        assert result.delete_values.shape == (5, 2)
        assert result.weights.shape == (50,)

    def test_irwls_jackknife_se_structure(self, reference_data_with_outlier):
        """Test that jackknife SE and delete_values have correct relationship."""
        data = reference_data_with_outlier

        x_jax = jnp.array(data["x"])
        y_jax = jnp.array(data["y"])
        weights_jax = jnp.array(data["initial_weights"])

        result = irwls(
            x=x_jax,
            y=y_jax,
            weights=weights_jax,
            n_blocks=data["n_blocks"],
            max_iter=data["max_iter"],
            slow=False,
        )

        # SE should be positive
        assert jnp.all(result.se > 0), "Standard errors should be positive"

        # delete_values should be finite
        assert jnp.all(jnp.isfinite(result.delete_values)), (
            "Delete values should be finite"
        )

        # delete_values should be reasonably close to the final coefficients
        # (leave-one-block-out estimates should be similar to full estimate)
        for j in range(result.delete_values.shape[1]):
            delete_std = jnp.std(result.delete_values[:, j])
            coef_magnitude = jnp.abs(result.coef[j])
            # Standard deviation of delete values should be small relative to coefficient
            assert delete_std < coef_magnitude + 1.0, (
                f"Delete values for coef {j} have excessive variation"
            )
