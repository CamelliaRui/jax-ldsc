"""Parity tests for block_jackknife against NumPy reference implementation.

These tests verify that the JAX implementation of block_jackknife produces
results that match a known NumPy reference to within specified tolerances.
"""

import jax.numpy as jnp
import numpy as np
import pytest

from ldsc_jax.core.jackknife import block_jackknife, ratio_jackknife
from ldsc_jax.core.types import JackknifeResult


# Reference values computed with NumPy (seed=42, n=100, p=3, n_blocks=10)
# See implementation plan for reference computation code
@pytest.fixture
def reference_data():
    """Generate reference data and expected values using NumPy."""
    np.random.seed(42)
    n, p = 100, 3
    x = np.random.randn(n, p)
    y = x @ np.array([1.0, 2.0, 3.0]) + np.random.randn(n) * 0.1
    n_blocks = 10

    # OLS estimate
    coef = np.linalg.lstsq(x, y, rcond=None)[0]

    # Delete-k estimates
    block_size = n // n_blocks
    delete_values = []
    for k in range(n_blocks):
        mask = np.ones(n, dtype=bool)
        mask[k * block_size : (k + 1) * block_size] = False
        x_k, y_k = x[mask], y[mask]
        delete_values.append(np.linalg.lstsq(x_k, y_k, rcond=None)[0])
    delete_values = np.array(delete_values)

    # Jackknife SE using pseudo-values
    pseudo = n_blocks * coef - (n_blocks - 1) * delete_values
    se = np.std(pseudo, axis=0, ddof=1) / np.sqrt(n_blocks)

    return {
        "x": x,
        "y": y.reshape(-1, 1),  # Shape (n, 1) as required by signature
        "n_blocks": n_blocks,
        "expected_coef": coef,
        "expected_se": se,
        "expected_delete_values": delete_values,
    }


class TestBlockJackknifeParity:
    """Test block_jackknife matches NumPy reference values."""

    def test_block_jackknife_parity(self, reference_data):
        """Test that JAX block_jackknife matches NumPy reference within tolerance.

        Acceptance criteria:
        - estimate matches within rtol=1e-5, atol=1e-8
        - se matches within rtol=1e-5, atol=1e-8
        - delete_values match within rtol=1e-5, atol=1e-8
        """
        # Convert inputs to JAX arrays
        x_jax = jnp.array(reference_data["x"])
        y_jax = jnp.array(reference_data["y"])
        n_blocks = reference_data["n_blocks"]

        # Run JAX implementation
        result = block_jackknife(x_jax, y_jax, n_blocks)

        # Verify return type
        assert isinstance(result, JackknifeResult), (
            f"Expected JackknifeResult, got {type(result)}"
        )

        # Verify shapes
        expected_coef = reference_data["expected_coef"]
        expected_se = reference_data["expected_se"]
        expected_delete_values = reference_data["expected_delete_values"]

        assert result.estimate.shape == expected_coef.shape, (
            f"estimate shape mismatch: {result.estimate.shape} vs {expected_coef.shape}"
        )
        assert result.se.shape == expected_se.shape, (
            f"se shape mismatch: {result.se.shape} vs {expected_se.shape}"
        )
        assert result.delete_values.shape == expected_delete_values.shape, (
            f"delete_values shape mismatch: {result.delete_values.shape} vs {expected_delete_values.shape}"
        )

        # Verify values within tolerance
        rtol = 1e-5
        atol = 1e-8

        np.testing.assert_allclose(
            np.array(result.estimate),
            expected_coef,
            rtol=rtol,
            atol=atol,
            err_msg="estimate (OLS coefficients) do not match reference",
        )

        np.testing.assert_allclose(
            np.array(result.se),
            expected_se,
            rtol=rtol,
            atol=atol,
            err_msg="se (standard errors) do not match reference",
        )

        np.testing.assert_allclose(
            np.array(result.delete_values),
            expected_delete_values,
            rtol=rtol,
            atol=atol,
            err_msg="delete_values do not match reference",
        )

    def test_parity_failure_message(self, reference_data):
        """Verify that parity failures produce clear error messages.

        This test intentionally uses wrong expected values to verify
        the error message format is informative.
        """
        x_jax = jnp.array(reference_data["x"])
        y_jax = jnp.array(reference_data["y"])
        n_blocks = reference_data["n_blocks"]

        result = block_jackknife(x_jax, y_jax, n_blocks)

        # Intentionally wrong expected values
        wrong_coef = np.array([999.0, 999.0, 999.0])

        with pytest.raises(AssertionError) as exc_info:
            np.testing.assert_allclose(
                np.array(result.estimate),
                wrong_coef,
                rtol=1e-5,
                atol=1e-8,
                err_msg="Parity check failed for estimate",
            )

        # Verify the error message is informative
        error_msg = str(exc_info.value)
        assert "Parity check failed" in error_msg or "Not equal to tolerance" in error_msg, (
            f"Error message should be informative, got: {error_msg}"
        )


class TestBlockJackknifeValidation:
    """Test input validation for jackknife functions."""

    def test_block_jackknife_n_blocks_validation(self):
        """Test that ValueError is raised when n_blocks < 2.

        This tests finding P2-003: division by zero when n_blocks = 1
        in variance computation (n_blocks - 1).
        """
        np.random.seed(42)
        n, p = 20, 2
        x = np.random.randn(n, p)
        y = np.random.randn(n, 1)

        x_jax = jnp.array(x)
        y_jax = jnp.array(y)

        # Test n_blocks = 1 raises ValueError
        with pytest.raises(ValueError, match="n_blocks must be >= 2"):
            block_jackknife(x_jax, y_jax, n_blocks=1)

        # Test n_blocks = 0 raises ValueError
        with pytest.raises(ValueError, match="n_blocks must be >= 2"):
            block_jackknife(x_jax, y_jax, n_blocks=0)

        # Test negative n_blocks raises ValueError
        with pytest.raises(ValueError, match="n_blocks must be >= 2"):
            block_jackknife(x_jax, y_jax, n_blocks=-1)

        # Test n_blocks = 2 works (boundary case)
        result = block_jackknife(x_jax, y_jax, n_blocks=2)
        assert result.estimate.shape == (p,)
        assert result.se.shape == (p,)
        assert result.delete_values.shape == (2, p)

    def test_ratio_jackknife_n_blocks_validation(self):
        """Test that ValueError is raised when n_blocks < 2 for ratio_jackknife.

        n_blocks is inferred from numer_delete_values.shape[0].
        """
        # Test n_blocks = 1 raises ValueError
        est = jnp.array(2.5)
        numer_delete = jnp.array([5.0])  # shape (1,) -> n_blocks = 1
        denom_delete = jnp.array([2.0])

        with pytest.raises(ValueError, match="n_blocks must be >= 2"):
            ratio_jackknife(est, numer_delete, denom_delete)

        # Test n_blocks = 2 works (boundary case)
        numer_delete_2 = jnp.array([5.0, 5.1])  # shape (2,) -> n_blocks = 2
        denom_delete_2 = jnp.array([2.0, 2.1])

        result = ratio_jackknife(est, numer_delete_2, denom_delete_2)
        assert result.estimate.shape == ()
        assert result.se.shape == ()
        assert result.delete_values.shape == (2,)


class TestBlockJackknifeEdgeCases:
    """Test block_jackknife with edge cases and optional parameters."""

    def test_single_feature(self):
        """Test with single feature (simple linear regression)."""
        np.random.seed(123)
        n = 50
        x = np.random.randn(n, 1)
        y = 2.5 * x + np.random.randn(n, 1) * 0.1

        x_jax = jnp.array(x)
        y_jax = jnp.array(y)

        result = block_jackknife(x_jax, y_jax, n_blocks=5)

        assert result.estimate.shape == (1,)
        assert result.se.shape == (1,)
        assert result.delete_values.shape == (5, 1)

        # Coefficient should be close to 2.5
        assert jnp.abs(result.estimate[0] - 2.5) < 0.1

    def test_with_separators(self, reference_data):
        """Test that separators parameter works (when provided)."""
        x_jax = jnp.array(reference_data["x"])
        y_jax = jnp.array(reference_data["y"])
        n = x_jax.shape[0]
        n_blocks = 10
        block_size = n // n_blocks

        # Create separators array: [0, 10, 20, 30, ..., 100]
        separators = jnp.array([i * block_size for i in range(n_blocks + 1)])

        result = block_jackknife(x_jax, y_jax, n_blocks, separators=separators)

        # Should produce same results as without separators when blocks are equal
        result_no_sep = block_jackknife(x_jax, y_jax, n_blocks)

        np.testing.assert_allclose(
            np.array(result.estimate),
            np.array(result_no_sep.estimate),
            rtol=1e-10,
            atol=1e-12,
        )

    def test_many_blocks(self):
        """Test with larger number of blocks."""
        np.random.seed(456)
        n = 200
        p = 5
        x = np.random.randn(n, p)
        y = (x @ np.array([1.0, 2.0, 3.0, 4.0, 5.0])).reshape(-1, 1)

        x_jax = jnp.array(x)
        y_jax = jnp.array(y)

        result = block_jackknife(x_jax, y_jax, n_blocks=20)

        assert result.estimate.shape == (5,)
        assert result.se.shape == (5,)
        assert result.delete_values.shape == (20, 5)


class TestRatioJackknifeParity:
    """Test ratio_jackknife matches NumPy reference values."""

    @pytest.fixture
    def ratio_reference_data(self):
        """Generate reference data for ratio_jackknife using NumPy."""
        np.random.seed(123)
        n_blocks = 10

        # Create numerator and denominator delete values
        numer_delete = np.random.randn(n_blocks) + 5  # centered around 5
        denom_delete = np.random.randn(n_blocks) * 0.5 + 2  # centered around 2

        # True ratio from full data (simulated)
        numer_full = np.mean(numer_delete) + np.random.randn() * 0.1
        denom_full = np.mean(denom_delete) + np.random.randn() * 0.1
        est = numer_full / denom_full

        # Ratio delete values
        ratio_delete = numer_delete / denom_delete

        # Pseudo-values and SE
        pseudo = n_blocks * est - (n_blocks - 1) * ratio_delete
        se = np.std(pseudo, ddof=1) / np.sqrt(n_blocks)

        return {
            "est": est,
            "numer_delete": numer_delete,
            "denom_delete": denom_delete,
            "expected_ratio_delete": ratio_delete,
            "expected_se": se,
            "n_blocks": n_blocks,
        }

    def test_ratio_jackknife_parity(self, ratio_reference_data):
        """Test that JAX ratio_jackknife matches NumPy reference within tolerance.

        Acceptance criteria:
        - estimate matches input est exactly
        - se matches within rtol=1e-5, atol=1e-8
        - delete_values match within rtol=1e-5, atol=1e-8
        """
        # Convert inputs to JAX arrays
        est_jax = jnp.array(ratio_reference_data["est"])
        numer_delete_jax = jnp.array(ratio_reference_data["numer_delete"])
        denom_delete_jax = jnp.array(ratio_reference_data["denom_delete"])

        # Run JAX implementation
        result = ratio_jackknife(
            est=est_jax,
            numer_delete_values=numer_delete_jax,
            denom_delete_values=denom_delete_jax,
        )

        # Verify return type
        assert isinstance(result, JackknifeResult), (
            f"Expected JackknifeResult, got {type(result)}"
        )

        # Expected values
        expected_se = ratio_reference_data["expected_se"]
        expected_ratio_delete = ratio_reference_data["expected_ratio_delete"]

        # Verify shapes
        assert result.estimate.shape == (), (
            f"estimate shape mismatch: {result.estimate.shape} vs ()"
        )
        assert result.se.shape == (), (
            f"se shape mismatch: {result.se.shape} vs ()"
        )
        assert result.delete_values.shape == (ratio_reference_data["n_blocks"],), (
            f"delete_values shape mismatch: {result.delete_values.shape} vs ({ratio_reference_data['n_blocks']},)"
        )

        # Verify values within tolerance
        rtol = 1e-5
        atol = 1e-8

        # Estimate should match the input exactly
        np.testing.assert_allclose(
            np.array(result.estimate),
            np.array(ratio_reference_data["est"]),
            rtol=rtol,
            atol=atol,
            err_msg="estimate (ratio) does not match input",
        )

        np.testing.assert_allclose(
            np.array(result.se),
            expected_se,
            rtol=rtol,
            atol=atol,
            err_msg="se (standard error) does not match reference",
        )

        np.testing.assert_allclose(
            np.array(result.delete_values),
            expected_ratio_delete,
            rtol=rtol,
            atol=atol,
            err_msg="delete_values (ratio delete values) do not match reference",
        )

    def test_ratio_jackknife_multivariate_parity(self):
        """Test ratio_jackknife with multiple parameters (vectorized case).

        Tests (n_blocks, n_params) shaped inputs.
        """
        np.random.seed(456)
        n_blocks = 10
        n_params = 3

        # Create numerator and denominator delete values for multiple params
        numer_delete = np.random.randn(n_blocks, n_params) + np.array([5.0, 10.0, 15.0])
        denom_delete = np.random.randn(n_blocks, n_params) * 0.5 + np.array([2.0, 4.0, 6.0])

        # Simulated point estimates for each param
        est = np.array([2.5, 2.4, 2.6])  # approximate ratios

        # Reference calculations
        ratio_delete = numer_delete / denom_delete
        pseudo = n_blocks * est - (n_blocks - 1) * ratio_delete
        se = np.std(pseudo, axis=0, ddof=1) / np.sqrt(n_blocks)

        # Convert to JAX
        est_jax = jnp.array(est)
        numer_delete_jax = jnp.array(numer_delete)
        denom_delete_jax = jnp.array(denom_delete)

        # Run JAX implementation
        result = ratio_jackknife(
            est=est_jax,
            numer_delete_values=numer_delete_jax,
            denom_delete_values=denom_delete_jax,
        )

        # Verify return type
        assert isinstance(result, JackknifeResult)

        # Verify shapes
        assert result.estimate.shape == (n_params,), (
            f"estimate shape mismatch: {result.estimate.shape} vs ({n_params},)"
        )
        assert result.se.shape == (n_params,), (
            f"se shape mismatch: {result.se.shape} vs ({n_params},)"
        )
        assert result.delete_values.shape == (n_blocks, n_params), (
            f"delete_values shape mismatch: {result.delete_values.shape} vs ({n_blocks}, {n_params})"
        )

        # Verify values
        rtol = 1e-5
        atol = 1e-8

        np.testing.assert_allclose(
            np.array(result.estimate),
            est,
            rtol=rtol,
            atol=atol,
            err_msg="estimate does not match input",
        )

        np.testing.assert_allclose(
            np.array(result.se),
            se,
            rtol=rtol,
            atol=atol,
            err_msg="se does not match reference",
        )

        np.testing.assert_allclose(
            np.array(result.delete_values),
            ratio_delete,
            rtol=rtol,
            atol=atol,
            err_msg="delete_values do not match reference",
        )
