"""Parity tests for weight functions against NumPy reference implementation.

These tests verify that the JAX implementation of weight functions produces
results that match a known NumPy reference to within specified tolerances.

Weight functions are used in LDSC regression to account for heteroscedasticity.
"""

import jax.numpy as jnp
import numpy as np
import pytest

from ldsc_jax.core.weights import hsq_weights, gencov_weights


class TestHsqWeightsReference:
    """Reference implementation and parity tests for hsq_weights."""

    @staticmethod
    def numpy_hsq_weights(
        ld_scores: np.ndarray,
        n: np.ndarray,
        m: np.ndarray,
        h2_init: float | None = None,
        intercept: float = 1.0,
    ) -> np.ndarray:
        """NumPy reference implementation of hsq_weights.

        Computes weights for heritability regression based on the LDSC formula:
            w = 1 / ((ld * n * h2/m + intercept)^2)

        Where h2/m is the per-SNP heritability coefficient.

        Args:
            ld_scores: (n_snps, n_annot) LD scores per annotation.
            n: (n_snps, 1) sample sizes per SNP.
            m: (1, n_annot) number of SNPs per annotation.
            h2_init: Initial heritability estimate. If None, uses 0.5.
            intercept: Intercept term (default 1.0).

        Returns:
            (n_snps, 1) regression weights.
        """
        # Sum LD scores across annotations for total LD
        ld_total = np.sum(ld_scores, axis=1, keepdims=True)  # (n_snps, 1)

        # Total number of SNPs (sum across annotations)
        m_total = np.sum(m)

        # Default h2_init if not provided
        if h2_init is None:
            h2_init = 0.5

        # Per-SNP heritability coefficient
        hsq_coef = h2_init / m_total

        # Floor LD scores at 1 to avoid instability
        w_ld = np.maximum(1.0, ld_total)

        # Heteroscedasticity term: (ld * n * h2_coef + intercept)^2
        het = (w_ld * n * hsq_coef + intercept) ** 2

        # Weights are inverse of heteroscedasticity
        weights = 1.0 / het

        return weights

    @pytest.fixture
    def simple_data(self):
        """Simple test case with known values."""
        np.random.seed(42)
        n_snps = 100
        n_annot = 1

        # Generate simple LD scores (all positive, typical range 1-100)
        ld_scores = np.random.uniform(1, 100, (n_snps, n_annot))

        # Sample sizes (constant for simplicity)
        n = np.full((n_snps, 1), 10000.0)

        # Number of SNPs per annotation
        m = np.array([[1000000.0]])

        # Initial h2 estimate
        h2_init = 0.5

        # Compute reference weights
        expected_weights = self.numpy_hsq_weights(ld_scores, n, m, h2_init)

        return {
            "ld_scores": ld_scores,
            "n": n,
            "m": m,
            "h2_init": h2_init,
            "intercept": 1.0,
            "expected_weights": expected_weights,
        }

    @pytest.fixture
    def multi_annot_data(self):
        """Test case with multiple annotations."""
        np.random.seed(123)
        n_snps = 200
        n_annot = 3

        # LD scores for multiple annotations
        ld_scores = np.random.uniform(1, 50, (n_snps, n_annot))

        # Variable sample sizes
        n = np.random.uniform(5000, 50000, (n_snps, 1))

        # M values per annotation
        m = np.array([[500000.0, 200000.0, 100000.0]])

        h2_init = 0.3

        expected_weights = self.numpy_hsq_weights(ld_scores, n, m, h2_init)

        return {
            "ld_scores": ld_scores,
            "n": n,
            "m": m,
            "h2_init": h2_init,
            "intercept": 1.0,
            "expected_weights": expected_weights,
        }

    def test_hsq_weights_simple_parity(self, simple_data):
        """Test hsq_weights matches NumPy reference on simple data.

        Acceptance criteria:
        - weights match within rtol=1e-5, atol=1e-8
        - Output shape is (n_snps, 1)
        """
        data = simple_data

        # Convert to JAX arrays
        ld_jax = jnp.array(data["ld_scores"])
        n_jax = jnp.array(data["n"])
        m_jax = jnp.array(data["m"])

        # Run JAX implementation
        result = hsq_weights(
            ld_scores=ld_jax,
            n=n_jax,
            m=m_jax,
            h2_init=data["h2_init"],
            intercept=data["intercept"],
        )

        # Verify shape
        expected_shape = data["expected_weights"].shape
        assert result.shape == expected_shape, (
            f"Shape mismatch: {result.shape} vs {expected_shape}"
        )

        # Verify values within tolerance
        np.testing.assert_allclose(
            np.array(result),
            data["expected_weights"],
            rtol=1e-5,
            atol=1e-8,
            err_msg="hsq_weights do not match NumPy reference",
        )

    def test_hsq_weights_multi_annot_parity(self, multi_annot_data):
        """Test hsq_weights with multiple annotations.

        Verifies that LD scores are correctly summed across annotations.
        """
        data = multi_annot_data

        ld_jax = jnp.array(data["ld_scores"])
        n_jax = jnp.array(data["n"])
        m_jax = jnp.array(data["m"])

        result = hsq_weights(
            ld_scores=ld_jax,
            n=n_jax,
            m=m_jax,
            h2_init=data["h2_init"],
            intercept=data["intercept"],
        )

        np.testing.assert_allclose(
            np.array(result),
            data["expected_weights"],
            rtol=1e-5,
            atol=1e-8,
            err_msg="hsq_weights with multiple annotations do not match reference",
        )

    def test_hsq_weights_default_h2(self, simple_data):
        """Test hsq_weights with default h2_init (None -> 0.5)."""
        data = simple_data

        ld_jax = jnp.array(data["ld_scores"])
        n_jax = jnp.array(data["n"])
        m_jax = jnp.array(data["m"])

        # Call without h2_init (should default to 0.5)
        result = hsq_weights(
            ld_scores=ld_jax,
            n=n_jax,
            m=m_jax,
            h2_init=None,  # Should default to 0.5
            intercept=data["intercept"],
        )

        # Reference with explicit h2_init=0.5
        expected = self.numpy_hsq_weights(
            data["ld_scores"], data["n"], data["m"], h2_init=0.5
        )

        np.testing.assert_allclose(
            np.array(result),
            expected,
            rtol=1e-5,
            atol=1e-8,
            err_msg="hsq_weights default h2_init does not match",
        )

    def test_hsq_weights_custom_intercept(self, simple_data):
        """Test hsq_weights with custom intercept value."""
        data = simple_data

        ld_jax = jnp.array(data["ld_scores"])
        n_jax = jnp.array(data["n"])
        m_jax = jnp.array(data["m"])

        custom_intercept = 1.5

        result = hsq_weights(
            ld_scores=ld_jax,
            n=n_jax,
            m=m_jax,
            h2_init=data["h2_init"],
            intercept=custom_intercept,
        )

        expected = self.numpy_hsq_weights(
            data["ld_scores"],
            data["n"],
            data["m"],
            h2_init=data["h2_init"],
            intercept=custom_intercept,
        )

        np.testing.assert_allclose(
            np.array(result),
            expected,
            rtol=1e-5,
            atol=1e-8,
            err_msg="hsq_weights with custom intercept do not match",
        )

    def test_hsq_weights_positive(self, simple_data):
        """Test that all weights are strictly positive."""
        data = simple_data

        ld_jax = jnp.array(data["ld_scores"])
        n_jax = jnp.array(data["n"])
        m_jax = jnp.array(data["m"])

        result = hsq_weights(
            ld_scores=ld_jax,
            n=n_jax,
            m=m_jax,
            h2_init=data["h2_init"],
            intercept=data["intercept"],
        )

        assert jnp.all(result > 0), "All hsq_weights should be strictly positive"

    def test_hsq_weights_ld_floor(self):
        """Test that LD scores below 1 are floored at 1."""
        n_snps = 10
        n_annot = 1

        # LD scores below 1
        ld_scores = np.array([[0.1], [0.5], [0.9], [1.0], [2.0],
                              [0.01], [0.0], [1.5], [3.0], [0.99]])
        n = np.full((n_snps, 1), 10000.0)
        m = np.array([[1000000.0]])
        h2_init = 0.5

        ld_jax = jnp.array(ld_scores)
        n_jax = jnp.array(n)
        m_jax = jnp.array(m)

        result = hsq_weights(
            ld_scores=ld_jax,
            n=n_jax,
            m=m_jax,
            h2_init=h2_init,
            intercept=1.0,
        )

        # Compute expected with floored LD scores
        expected = self.numpy_hsq_weights(ld_scores, n, m, h2_init)

        np.testing.assert_allclose(
            np.array(result),
            expected,
            rtol=1e-5,
            atol=1e-8,
            err_msg="hsq_weights LD floor behavior does not match",
        )


class TestGencovWeightsReference:
    """Reference implementation and parity tests for gencov_weights."""

    @staticmethod
    def numpy_gencov_weights(
        ld_scores: np.ndarray,
        w1: np.ndarray,
        w2: np.ndarray,
        n1: np.ndarray,
        n2: np.ndarray,
        intercept: float = 0.0,
    ) -> np.ndarray:
        """NumPy reference implementation of gencov_weights.

        Computes weights for genetic covariance regression.
        The weight combines information from both traits.

        From LDSC: weight is product of sqrt of each trait's hsq weights,
        adjusted for the covariance term.

        Args:
            ld_scores: (n_snps, n_annot) LD scores.
            w1: (n_snps, 1) hsq weights for trait 1.
            w2: (n_snps, 1) hsq weights for trait 2.
            n1: (n_snps, 1) sample sizes for trait 1.
            n2: (n_snps, 1) sample sizes for trait 2.
            intercept: Covariance intercept (default 0.0).

        Returns:
            (n_snps, 1) regression weights for genetic covariance.
        """
        # Geometric mean of the two hsq weights
        # weight = sqrt(w1 * w2)
        combined_weights = np.sqrt(w1 * w2)

        return combined_weights

    @pytest.fixture
    def gencov_data(self):
        """Test data for genetic covariance weights."""
        np.random.seed(456)
        n_snps = 150
        n_annot = 1

        # LD scores
        ld_scores = np.random.uniform(1, 80, (n_snps, n_annot))

        # Sample sizes for each trait
        n1 = np.full((n_snps, 1), 20000.0)
        n2 = np.full((n_snps, 1), 15000.0)

        # M values
        m = np.array([[1000000.0]])

        # Compute hsq weights for each trait
        h2_1 = 0.4
        h2_2 = 0.3

        # Reference hsq weights
        w1 = TestHsqWeightsReference.numpy_hsq_weights(ld_scores, n1, m, h2_1)
        w2 = TestHsqWeightsReference.numpy_hsq_weights(ld_scores, n2, m, h2_2)

        # Expected gencov weights
        expected_weights = self.numpy_gencov_weights(ld_scores, w1, w2, n1, n2)

        return {
            "ld_scores": ld_scores,
            "w1": w1,
            "w2": w2,
            "n1": n1,
            "n2": n2,
            "intercept": 0.0,
            "expected_weights": expected_weights,
        }

    def test_gencov_weights_parity(self, gencov_data):
        """Test gencov_weights matches NumPy reference.

        Acceptance criteria:
        - weights match within rtol=1e-5, atol=1e-8
        - Output shape is (n_snps, 1)
        """
        data = gencov_data

        ld_jax = jnp.array(data["ld_scores"])
        w1_jax = jnp.array(data["w1"])
        w2_jax = jnp.array(data["w2"])
        n1_jax = jnp.array(data["n1"])
        n2_jax = jnp.array(data["n2"])

        result = gencov_weights(
            ld_scores=ld_jax,
            w1=w1_jax,
            w2=w2_jax,
            n1=n1_jax,
            n2=n2_jax,
            intercept=data["intercept"],
        )

        # Verify shape
        expected_shape = data["expected_weights"].shape
        assert result.shape == expected_shape, (
            f"Shape mismatch: {result.shape} vs {expected_shape}"
        )

        # Verify values
        np.testing.assert_allclose(
            np.array(result),
            data["expected_weights"],
            rtol=1e-5,
            atol=1e-8,
            err_msg="gencov_weights do not match NumPy reference",
        )

    def test_gencov_weights_positive(self, gencov_data):
        """Test that all gencov weights are strictly positive."""
        data = gencov_data

        ld_jax = jnp.array(data["ld_scores"])
        w1_jax = jnp.array(data["w1"])
        w2_jax = jnp.array(data["w2"])
        n1_jax = jnp.array(data["n1"])
        n2_jax = jnp.array(data["n2"])

        result = gencov_weights(
            ld_scores=ld_jax,
            w1=w1_jax,
            w2=w2_jax,
            n1=n1_jax,
            n2=n2_jax,
            intercept=data["intercept"],
        )

        assert jnp.all(result > 0), "All gencov_weights should be strictly positive"

    def test_gencov_weights_symmetric(self, gencov_data):
        """Test that gencov_weights is symmetric in the two traits.

        Swapping trait 1 and trait 2 should give the same weights.
        """
        data = gencov_data

        ld_jax = jnp.array(data["ld_scores"])
        w1_jax = jnp.array(data["w1"])
        w2_jax = jnp.array(data["w2"])
        n1_jax = jnp.array(data["n1"])
        n2_jax = jnp.array(data["n2"])

        # Original order
        result1 = gencov_weights(
            ld_scores=ld_jax,
            w1=w1_jax,
            w2=w2_jax,
            n1=n1_jax,
            n2=n2_jax,
            intercept=data["intercept"],
        )

        # Swapped order
        result2 = gencov_weights(
            ld_scores=ld_jax,
            w1=w2_jax,  # swapped
            w2=w1_jax,  # swapped
            n1=n2_jax,  # swapped
            n2=n1_jax,  # swapped
            intercept=data["intercept"],
        )

        np.testing.assert_allclose(
            np.array(result1),
            np.array(result2),
            rtol=1e-5,
            atol=1e-8,
            err_msg="gencov_weights should be symmetric",
        )


class TestWeightsEdgeCases:
    """Test edge cases for weight functions."""

    def test_hsq_weights_single_snp(self):
        """Test hsq_weights with a single SNP."""
        ld_scores = jnp.array([[50.0]])
        n = jnp.array([[10000.0]])
        m = jnp.array([[1000000.0]])

        result = hsq_weights(ld_scores, n, m, h2_init=0.5)

        assert result.shape == (1, 1)
        assert jnp.isfinite(result[0, 0])
        assert result[0, 0] > 0

    def test_hsq_weights_large_ld(self):
        """Test hsq_weights with very large LD scores."""
        ld_scores = jnp.array([[1000.0], [5000.0], [10000.0]])
        n = jnp.array([[50000.0], [50000.0], [50000.0]])
        m = jnp.array([[1000000.0]])

        result = hsq_weights(ld_scores, n, m, h2_init=0.5)

        assert jnp.all(jnp.isfinite(result))
        assert jnp.all(result > 0)
        # Larger LD should give smaller weights
        assert result[0, 0] > result[1, 0] > result[2, 0]

    def test_gencov_weights_equal_traits(self):
        """Test gencov_weights when both traits have identical weights."""
        n_snps = 50
        ld_scores = jnp.ones((n_snps, 1)) * 50.0
        w = jnp.ones((n_snps, 1)) * 0.01
        n = jnp.ones((n_snps, 1)) * 10000.0

        result = gencov_weights(
            ld_scores=ld_scores,
            w1=w,
            w2=w,  # Same as w1
            n1=n,
            n2=n,
            intercept=0.0,
        )

        # When w1 == w2, gencov_weights = sqrt(w1 * w2) = w
        np.testing.assert_allclose(
            np.array(result),
            np.array(w),
            rtol=1e-5,
            atol=1e-8,
            err_msg="gencov_weights with equal traits should equal input weights",
        )
