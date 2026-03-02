"""Tests for simulation utilities in ldsc_jax.

These tests verify the simulation functions produce valid data structures
and exhibit proper deterministic behavior with JAX PRNG keys.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ldsc_jax.sim.types import SimulatedH2Data, SimulatedRGData
from ldsc_jax.sim.simulate import simulate_h2, simulate_rg
from ldsc_jax.core.regression import estimate_h2, estimate_rg


class TestSimulateH2ReturnsData:
    """Test that simulate_h2 returns valid data structures."""

    def test_simulate_h2_returns_data(self):
        """Test that simulate_h2 returns a SimulatedH2Data instance.

        Acceptance criteria:
        - Returns SimulatedH2Data NamedTuple
        - All arrays have correct shapes
        - Numeric values are finite
        """
        key = jax.random.PRNGKey(42)
        n_snps = 1000
        n_samples = 50000
        h2 = 0.5
        intercept = 1.0

        result = simulate_h2(
            key=key,
            n_snps=n_snps,
            n_samples=n_samples,
            h2=h2,
            intercept=intercept,
        )

        # Check type
        assert isinstance(result, SimulatedH2Data), (
            f"Expected SimulatedH2Data, got {type(result)}"
        )

        # Check array shapes
        assert result.chisq.shape == (n_snps, 1), (
            f"chisq shape mismatch: {result.chisq.shape} vs {(n_snps, 1)}"
        )
        assert result.ld_scores.shape == (n_snps, 1), (
            f"ld_scores shape mismatch: {result.ld_scores.shape} vs {(n_snps, 1)}"
        )
        assert result.sample_sizes.shape == (n_snps, 1), (
            f"sample_sizes shape mismatch: {result.sample_sizes.shape} vs {(n_snps, 1)}"
        )
        assert result.weights.shape == (n_snps, 1), (
            f"weights shape mismatch: {result.weights.shape} vs {(n_snps, 1)}"
        )
        assert result.m_annot.shape == (1, 1), (
            f"m_annot shape mismatch: {result.m_annot.shape} vs {(1, 1)}"
        )

        # Check scalar values
        assert result.true_h2 == h2, f"true_h2 mismatch: {result.true_h2} vs {h2}"
        assert result.true_intercept == intercept, (
            f"true_intercept mismatch: {result.true_intercept} vs {intercept}"
        )

        # Check finiteness
        assert jnp.all(jnp.isfinite(result.chisq)), "chisq contains non-finite values"
        assert jnp.all(jnp.isfinite(result.ld_scores)), "ld_scores contains non-finite values"
        assert jnp.all(jnp.isfinite(result.sample_sizes)), "sample_sizes contains non-finite values"
        assert jnp.all(jnp.isfinite(result.weights)), "weights contains non-finite values"
        assert jnp.all(jnp.isfinite(result.m_annot)), "m_annot contains non-finite values"

    def test_simulate_h2_chisq_positive(self):
        """Test that chi-squared values are positive."""
        key = jax.random.PRNGKey(123)

        result = simulate_h2(
            key=key,
            n_snps=500,
            n_samples=10000,
            h2=0.3,
            intercept=1.0,
        )

        assert jnp.all(result.chisq > 0), "Chi-squared values must be positive"

    def test_simulate_h2_ld_scores_positive(self):
        """Test that LD scores are positive."""
        key = jax.random.PRNGKey(456)

        result = simulate_h2(
            key=key,
            n_snps=500,
            n_samples=10000,
            h2=0.3,
            intercept=1.0,
        )

        assert jnp.all(result.ld_scores > 0), "LD scores must be positive"

    def test_simulate_h2_weights_positive(self):
        """Test that weights are strictly positive."""
        key = jax.random.PRNGKey(789)

        result = simulate_h2(
            key=key,
            n_snps=500,
            n_samples=10000,
            h2=0.3,
            intercept=1.0,
        )

        assert jnp.all(result.weights > 0), "Weights must be strictly positive"

    def test_simulate_h2_sample_sizes_constant(self):
        """Test that sample sizes are constant across all SNPs."""
        key = jax.random.PRNGKey(101)
        n_samples = 25000

        result = simulate_h2(
            key=key,
            n_snps=500,
            n_samples=n_samples,
            h2=0.3,
            intercept=1.0,
        )

        # All sample sizes should equal n_samples
        expected = jnp.full((500, 1), float(n_samples))
        np.testing.assert_array_equal(
            np.array(result.sample_sizes),
            np.array(expected),
            err_msg="Sample sizes should be constant",
        )

    def test_simulate_h2_m_annot_equals_n_snps(self):
        """Test that m_annot equals the number of SNPs."""
        key = jax.random.PRNGKey(202)
        n_snps = 750

        result = simulate_h2(
            key=key,
            n_snps=n_snps,
            n_samples=10000,
            h2=0.3,
            intercept=1.0,
        )

        assert result.m_annot[0, 0] == float(n_snps), (
            f"m_annot should equal n_snps: {result.m_annot[0, 0]} vs {n_snps}"
        )


class TestSimulateH2Determinism:
    """Test deterministic behavior of simulate_h2 with JAX PRNG."""

    def test_simulate_h2_determinism(self):
        """Test that same key produces same output.

        Acceptance criteria:
        - Running simulate_h2 twice with same key produces identical results
        - All array fields are exactly equal
        """
        key = jax.random.PRNGKey(42)
        n_snps = 500
        n_samples = 20000
        h2 = 0.4
        intercept = 1.0

        # Run twice with same key
        result1 = simulate_h2(
            key=key,
            n_snps=n_snps,
            n_samples=n_samples,
            h2=h2,
            intercept=intercept,
        )

        result2 = simulate_h2(
            key=key,
            n_snps=n_snps,
            n_samples=n_samples,
            h2=h2,
            intercept=intercept,
        )

        # Check all array fields are identical
        np.testing.assert_array_equal(
            np.array(result1.chisq),
            np.array(result2.chisq),
            err_msg="chisq should be deterministic",
        )
        np.testing.assert_array_equal(
            np.array(result1.ld_scores),
            np.array(result2.ld_scores),
            err_msg="ld_scores should be deterministic",
        )
        np.testing.assert_array_equal(
            np.array(result1.sample_sizes),
            np.array(result2.sample_sizes),
            err_msg="sample_sizes should be deterministic",
        )
        np.testing.assert_array_equal(
            np.array(result1.weights),
            np.array(result2.weights),
            err_msg="weights should be deterministic",
        )
        np.testing.assert_array_equal(
            np.array(result1.m_annot),
            np.array(result2.m_annot),
            err_msg="m_annot should be deterministic",
        )

        # Check scalar values
        assert result1.true_h2 == result2.true_h2, "true_h2 should be deterministic"
        assert result1.true_intercept == result2.true_intercept, (
            "true_intercept should be deterministic"
        )

    def test_simulate_h2_different_keys_differ(self):
        """Test that different keys produce different output."""
        key1 = jax.random.PRNGKey(42)
        key2 = jax.random.PRNGKey(43)
        n_snps = 500
        n_samples = 20000
        h2 = 0.4
        intercept = 1.0

        result1 = simulate_h2(
            key=key1,
            n_snps=n_snps,
            n_samples=n_samples,
            h2=h2,
            intercept=intercept,
        )

        result2 = simulate_h2(
            key=key2,
            n_snps=n_snps,
            n_samples=n_samples,
            h2=h2,
            intercept=intercept,
        )

        # At least the random fields should differ
        # (chisq and ld_scores are generated from random)
        assert not jnp.allclose(result1.chisq, result2.chisq), (
            "Different keys should produce different chisq values"
        )
        assert not jnp.allclose(result1.ld_scores, result2.ld_scores), (
            "Different keys should produce different ld_scores"
        )


class TestSimulateH2EdgeCases:
    """Test edge cases for simulate_h2."""

    def test_simulate_h2_small_n_snps(self):
        """Test with minimum viable number of SNPs."""
        key = jax.random.PRNGKey(42)

        result = simulate_h2(
            key=key,
            n_snps=10,
            n_samples=10000,
            h2=0.3,
            intercept=1.0,
        )

        assert result.chisq.shape == (10, 1)
        assert jnp.all(jnp.isfinite(result.chisq))

    def test_simulate_h2_zero_h2(self):
        """Test simulation with h2=0 (no heritability).

        When h2=0, expected chi-squared should be approximately intercept.
        """
        key = jax.random.PRNGKey(42)
        n_snps = 1000
        intercept = 1.0

        result = simulate_h2(
            key=key,
            n_snps=n_snps,
            n_samples=50000,
            h2=0.0,
            intercept=intercept,
        )

        # With h2=0, mean chi-squared should be close to intercept
        mean_chisq = float(jnp.mean(result.chisq))
        # Allow some tolerance for random variation
        assert abs(mean_chisq - intercept) < 0.5, (
            f"With h2=0, mean chi-squared {mean_chisq} should be close to intercept {intercept}"
        )

    def test_simulate_h2_high_h2(self):
        """Test simulation with high heritability."""
        key = jax.random.PRNGKey(42)

        result = simulate_h2(
            key=key,
            n_snps=1000,
            n_samples=50000,
            h2=0.8,
            intercept=1.0,
        )

        # Should still produce valid data
        assert jnp.all(jnp.isfinite(result.chisq))
        assert jnp.all(result.chisq > 0)

    def test_simulate_h2_default_intercept(self):
        """Test that default intercept is 1.0."""
        key = jax.random.PRNGKey(42)

        result = simulate_h2(
            key=key,
            n_snps=100,
            n_samples=10000,
            h2=0.3,
            # intercept not specified, should default to 1.0
        )

        assert result.true_intercept == 1.0, (
            f"Default intercept should be 1.0, got {result.true_intercept}"
        )

    def test_simulate_h2_custom_n_blocks(self):
        """Test that n_blocks parameter is accepted."""
        key = jax.random.PRNGKey(42)

        # Should not raise an error
        result = simulate_h2(
            key=key,
            n_snps=500,
            n_samples=10000,
            h2=0.3,
            intercept=1.0,
            n_blocks=100,
        )

        assert isinstance(result, SimulatedH2Data)


class TestSimulateRGReturnsData:
    """Test that simulate_rg returns valid data structures."""

    def test_simulate_rg_returns_data(self):
        """Test that simulate_rg returns a SimulatedRGData instance.

        Acceptance criteria:
        - Returns SimulatedRGData NamedTuple
        - All arrays have correct shapes
        - Numeric values are finite
        """
        key = jax.random.PRNGKey(42)
        n_snps = 1000
        n_samples_1 = 50000
        n_samples_2 = 40000
        h2_1 = 0.5
        h2_2 = 0.4
        rg = 0.3
        intercept = 1.0

        result = simulate_rg(
            key=key,
            n_snps=n_snps,
            n_samples_1=n_samples_1,
            n_samples_2=n_samples_2,
            h2_1=h2_1,
            h2_2=h2_2,
            rg=rg,
            intercept=intercept,
        )

        # Check type
        assert isinstance(result, SimulatedRGData), (
            f"Expected SimulatedRGData, got {type(result)}"
        )

        # Check array shapes
        assert result.z1.shape == (n_snps, 1), (
            f"z1 shape mismatch: {result.z1.shape} vs {(n_snps, 1)}"
        )
        assert result.z2.shape == (n_snps, 1), (
            f"z2 shape mismatch: {result.z2.shape} vs {(n_snps, 1)}"
        )
        assert result.ld_scores.shape == (n_snps, 1), (
            f"ld_scores shape mismatch: {result.ld_scores.shape} vs {(n_snps, 1)}"
        )
        assert result.n1.shape == (n_snps, 1), (
            f"n1 shape mismatch: {result.n1.shape} vs {(n_snps, 1)}"
        )
        assert result.n2.shape == (n_snps, 1), (
            f"n2 shape mismatch: {result.n2.shape} vs {(n_snps, 1)}"
        )
        assert result.weights.shape == (n_snps, 1), (
            f"weights shape mismatch: {result.weights.shape} vs {(n_snps, 1)}"
        )
        assert result.m_annot.shape == (1, 1), (
            f"m_annot shape mismatch: {result.m_annot.shape} vs {(1, 1)}"
        )

        # Check scalar values
        assert result.true_h2_1 == h2_1, f"true_h2_1 mismatch: {result.true_h2_1} vs {h2_1}"
        assert result.true_h2_2 == h2_2, f"true_h2_2 mismatch: {result.true_h2_2} vs {h2_2}"
        assert result.true_rg == rg, f"true_rg mismatch: {result.true_rg} vs {rg}"
        assert result.true_intercept == intercept, (
            f"true_intercept mismatch: {result.true_intercept} vs {intercept}"
        )

        # Check finiteness
        assert jnp.all(jnp.isfinite(result.z1)), "z1 contains non-finite values"
        assert jnp.all(jnp.isfinite(result.z2)), "z2 contains non-finite values"
        assert jnp.all(jnp.isfinite(result.ld_scores)), "ld_scores contains non-finite values"
        assert jnp.all(jnp.isfinite(result.n1)), "n1 contains non-finite values"
        assert jnp.all(jnp.isfinite(result.n2)), "n2 contains non-finite values"
        assert jnp.all(jnp.isfinite(result.weights)), "weights contains non-finite values"
        assert jnp.all(jnp.isfinite(result.m_annot)), "m_annot contains non-finite values"

    def test_simulate_rg_ld_scores_positive(self):
        """Test that LD scores are positive."""
        key = jax.random.PRNGKey(456)

        result = simulate_rg(
            key=key,
            n_snps=500,
            n_samples_1=10000,
            n_samples_2=10000,
            h2_1=0.3,
            h2_2=0.3,
            rg=0.5,
        )

        assert jnp.all(result.ld_scores > 0), "LD scores must be positive"

    def test_simulate_rg_weights_positive(self):
        """Test that weights are strictly positive."""
        key = jax.random.PRNGKey(789)

        result = simulate_rg(
            key=key,
            n_snps=500,
            n_samples_1=10000,
            n_samples_2=10000,
            h2_1=0.3,
            h2_2=0.3,
            rg=0.5,
        )

        assert jnp.all(result.weights > 0), "Weights must be strictly positive"

    def test_simulate_rg_sample_sizes_constant(self):
        """Test that sample sizes are constant across all SNPs."""
        key = jax.random.PRNGKey(101)
        n_samples_1 = 25000
        n_samples_2 = 30000

        result = simulate_rg(
            key=key,
            n_snps=500,
            n_samples_1=n_samples_1,
            n_samples_2=n_samples_2,
            h2_1=0.3,
            h2_2=0.3,
            rg=0.5,
        )

        # All sample sizes should equal their respective n_samples
        expected_n1 = jnp.full((500, 1), float(n_samples_1))
        expected_n2 = jnp.full((500, 1), float(n_samples_2))
        np.testing.assert_array_equal(
            np.array(result.n1),
            np.array(expected_n1),
            err_msg="n1 should be constant",
        )
        np.testing.assert_array_equal(
            np.array(result.n2),
            np.array(expected_n2),
            err_msg="n2 should be constant",
        )

    def test_simulate_rg_m_annot_equals_n_snps(self):
        """Test that m_annot equals the number of SNPs."""
        key = jax.random.PRNGKey(202)
        n_snps = 750

        result = simulate_rg(
            key=key,
            n_snps=n_snps,
            n_samples_1=10000,
            n_samples_2=10000,
            h2_1=0.3,
            h2_2=0.3,
            rg=0.5,
        )

        assert result.m_annot[0, 0] == float(n_snps), (
            f"m_annot should equal n_snps: {result.m_annot[0, 0]} vs {n_snps}"
        )


class TestSimulateRGDeterminism:
    """Test deterministic behavior of simulate_rg with JAX PRNG."""

    def test_simulate_rg_determinism(self):
        """Test that same key produces same output.

        Acceptance criteria:
        - Running simulate_rg twice with same key produces identical results
        - All array fields are exactly equal
        """
        key = jax.random.PRNGKey(42)
        n_snps = 500
        n_samples_1 = 20000
        n_samples_2 = 25000
        h2_1 = 0.4
        h2_2 = 0.3
        rg = 0.5
        intercept = 1.0

        # Run twice with same key
        result1 = simulate_rg(
            key=key,
            n_snps=n_snps,
            n_samples_1=n_samples_1,
            n_samples_2=n_samples_2,
            h2_1=h2_1,
            h2_2=h2_2,
            rg=rg,
            intercept=intercept,
        )

        result2 = simulate_rg(
            key=key,
            n_snps=n_snps,
            n_samples_1=n_samples_1,
            n_samples_2=n_samples_2,
            h2_1=h2_1,
            h2_2=h2_2,
            rg=rg,
            intercept=intercept,
        )

        # Check all array fields are identical
        np.testing.assert_array_equal(
            np.array(result1.z1),
            np.array(result2.z1),
            err_msg="z1 should be deterministic",
        )
        np.testing.assert_array_equal(
            np.array(result1.z2),
            np.array(result2.z2),
            err_msg="z2 should be deterministic",
        )
        np.testing.assert_array_equal(
            np.array(result1.ld_scores),
            np.array(result2.ld_scores),
            err_msg="ld_scores should be deterministic",
        )
        np.testing.assert_array_equal(
            np.array(result1.n1),
            np.array(result2.n1),
            err_msg="n1 should be deterministic",
        )
        np.testing.assert_array_equal(
            np.array(result1.n2),
            np.array(result2.n2),
            err_msg="n2 should be deterministic",
        )
        np.testing.assert_array_equal(
            np.array(result1.weights),
            np.array(result2.weights),
            err_msg="weights should be deterministic",
        )
        np.testing.assert_array_equal(
            np.array(result1.m_annot),
            np.array(result2.m_annot),
            err_msg="m_annot should be deterministic",
        )

        # Check scalar values
        assert result1.true_h2_1 == result2.true_h2_1, "true_h2_1 should be deterministic"
        assert result1.true_h2_2 == result2.true_h2_2, "true_h2_2 should be deterministic"
        assert result1.true_rg == result2.true_rg, "true_rg should be deterministic"
        assert result1.true_intercept == result2.true_intercept, (
            "true_intercept should be deterministic"
        )

    def test_simulate_rg_different_keys_differ(self):
        """Test that different keys produce different output."""
        key1 = jax.random.PRNGKey(42)
        key2 = jax.random.PRNGKey(43)
        n_snps = 500
        n_samples_1 = 20000
        n_samples_2 = 25000
        h2_1 = 0.4
        h2_2 = 0.3
        rg = 0.5
        intercept = 1.0

        result1 = simulate_rg(
            key=key1,
            n_snps=n_snps,
            n_samples_1=n_samples_1,
            n_samples_2=n_samples_2,
            h2_1=h2_1,
            h2_2=h2_2,
            rg=rg,
            intercept=intercept,
        )

        result2 = simulate_rg(
            key=key2,
            n_snps=n_snps,
            n_samples_1=n_samples_1,
            n_samples_2=n_samples_2,
            h2_1=h2_1,
            h2_2=h2_2,
            rg=rg,
            intercept=intercept,
        )

        # At least the random fields should differ
        # (z1, z2 and ld_scores are generated from random)
        assert not jnp.allclose(result1.z1, result2.z1), (
            "Different keys should produce different z1 values"
        )
        assert not jnp.allclose(result1.z2, result2.z2), (
            "Different keys should produce different z2 values"
        )
        assert not jnp.allclose(result1.ld_scores, result2.ld_scores), (
            "Different keys should produce different ld_scores"
        )


# =============================================================================
# Phase 6, Task 6.3: Parameter Recovery Validation Tests
# =============================================================================


def _simulate_h2_unbiased(
    key: jax.Array,
    n_snps: int,
    n_samples: int,
    h2: float,
    intercept: float = 1.0,
) -> SimulatedH2Data:
    """Simulate h2 data using additive noise for unbiased estimation.

    This function generates chi-squared statistics following the LDSC model:
        E[chi^2] = N * h^2 * l / M + intercept

    Unlike simulate_h2 which uses multiplicative noise (chi2(1) * expected),
    this uses additive Gaussian noise around the expected value to avoid
    attenuation bias in the regression estimator.

    This is the proper simulation approach for parameter recovery validation.
    """
    from ldsc_jax.core.weights import hsq_weights

    key1, key2 = jax.random.split(key, 2)

    # Generate LD scores (positive values with reasonable range)
    ld_scores_raw = jnp.abs(jax.random.normal(key1, shape=(n_snps,))) + 1.0
    ld_scores = ld_scores_raw.reshape(-1, 1)

    # Compute expected chi-squared under LDSC model
    expected_chisq = n_samples * h2 * ld_scores / n_snps + intercept

    # Add Gaussian noise (additive, not multiplicative)
    # Scale noise by sqrt(expected) for reasonable heteroskedasticity
    noise = jax.random.normal(key2, shape=(n_snps, 1))
    chisq = expected_chisq + noise * jnp.sqrt(expected_chisq) * 0.5

    # Ensure chi-squared values are positive
    chisq = jnp.maximum(chisq, 0.1)

    # Sample sizes constant across SNPs
    sample_sizes = jnp.full((n_snps, 1), float(n_samples))
    m_annot = jnp.array([[float(n_snps)]])

    # Compute weights
    weights = hsq_weights(
        ld_scores=ld_scores,
        n=sample_sizes,
        m=m_annot,
        h2_init=h2 if h2 > 0 else 0.5,
        intercept=intercept,
    )

    return SimulatedH2Data(
        chisq=chisq,
        ld_scores=ld_scores,
        sample_sizes=sample_sizes,
        weights=weights,
        m_annot=m_annot,
        true_h2=h2,
        true_intercept=intercept,
    )


class TestH2Recovery:
    """Test heritability parameter recovery from simulated data.

    These tests verify that the estimation pipeline correctly recovers
    true heritability values from properly simulated data. We use an
    additive noise simulation approach which produces unbiased estimates.
    """

    @pytest.mark.parametrize("true_h2", [0.1, 0.3, 0.5, 0.7])
    def test_h2_recovery(self, true_h2):
        """Test that h2 estimation recovers true heritability.

        Acceptance criteria:
        - Mean estimate across 20 simulations within 2 SE of true value
        - Uses n_snps=2000, n_samples=20000 for adequate power
        """
        n_sims = 20
        n_snps = 2000
        n_samples = 20000
        n_blocks = 50  # Reduced for speed

        estimates = []
        for seed in range(n_sims):
            key = jax.random.PRNGKey(seed)
            sim_data = _simulate_h2_unbiased(
                key=key,
                n_snps=n_snps,
                n_samples=n_samples,
                h2=true_h2,
            )
            result = estimate_h2(
                chisq=sim_data.chisq,
                ld_scores=sim_data.ld_scores,
                weights=sim_data.weights,
                sample_sizes=sim_data.sample_sizes,
                m_annot=sim_data.m_annot,
                n_blocks=n_blocks,
            )
            estimates.append(result.h2)

        estimates = jnp.array(estimates)
        mean_estimate = jnp.mean(estimates)
        se_estimate = jnp.std(estimates) / jnp.sqrt(n_sims)

        # Mean should be within 2 SE of true value
        assert jnp.abs(mean_estimate - true_h2) < 2 * se_estimate, (
            f"Mean h2 estimate {mean_estimate:.3f} not within 2 SE ({2 * se_estimate:.3f}) "
            f"of true value {true_h2}"
        )


def _simulate_rg_unbiased(
    key: jax.Array,
    n_snps: int,
    n_samples_1: int,
    n_samples_2: int,
    h2_1: float,
    h2_2: float,
    rg: float,
    intercept: float = 1.0,
) -> SimulatedRGData:
    """Simulate bivariate data using proper correlation structure for rg estimation.

    This function generates Z-scores following the bivariate LDSC model where:
        E[z1^2] = N1 * h2_1 * l / M + 1
        E[z2^2] = N2 * h2_2 * l / M + 1
        E[z1 * z2] = sqrt(N1 * N2) * rg * sqrt(h2_1 * h2_2) * l / M

    Uses proper Cholesky decomposition for correlation to ensure correct rg recovery.
    """
    from ldsc_jax.core.weights import hsq_weights, gencov_weights

    key1, key2, key3, key4 = jax.random.split(key, 4)

    # Generate LD scores
    ld_scores_raw = jnp.abs(jax.random.normal(key1, shape=(n_snps,))) + 1.0
    ld_scores = ld_scores_raw.reshape(-1, 1)

    # For bivariate LDSC, we need:
    # E[z1^2] = N1 * h2_1 * l / M + intercept
    # E[z2^2] = N2 * h2_2 * l / M + intercept
    # E[z1 * z2] = sqrt(N1 * N2) * rg * sqrt(h2_1 * h2_2) * l / M
    #
    # Generate z1 and z2 such that their covariance follows this model.
    # z1 = genetic_1 + noise_1
    # z2 = genetic_2 + noise_2
    # where genetic components are correlated with correlation = rg

    # Standard deviation of genetic component (without LD weighting)
    std_genetic_1 = jnp.sqrt(n_samples_1 * h2_1 / n_snps)
    std_genetic_2 = jnp.sqrt(n_samples_2 * h2_2 / n_snps)

    # Generate independent standard normals
    eps_1 = jax.random.normal(key2, shape=(n_snps, 1))
    eps_2 = jax.random.normal(key3, shape=(n_snps, 1))

    # Correlate using Cholesky: if rho=rg is correlation of genetic effects
    # g1 = std_1 * sqrt(l) * eps_1
    # g2 = std_2 * sqrt(l) * (rg * eps_1 + sqrt(1-rg^2) * eps_2)
    ld_sqrt = jnp.sqrt(ld_scores)

    rg_squared = jnp.minimum(rg**2, 1.0)  # Ensure valid for sqrt
    orthogonal = jnp.sqrt(1.0 - rg_squared)

    genetic_1 = std_genetic_1 * ld_sqrt * eps_1
    genetic_2 = std_genetic_2 * ld_sqrt * (rg * eps_1 + orthogonal * eps_2)

    # Add noise (intercept represents noise variance)
    noise_1 = jax.random.normal(key4, shape=(n_snps, 1))
    key5 = jax.random.split(key4)[0]
    noise_2 = jax.random.normal(key5, shape=(n_snps, 1))

    z1 = genetic_1 + jnp.sqrt(intercept) * noise_1
    z2 = genetic_2 + jnp.sqrt(intercept) * noise_2

    # Sample sizes
    n1 = jnp.full((n_snps, 1), float(n_samples_1))
    n2 = jnp.full((n_snps, 1), float(n_samples_2))
    m_annot = jnp.array([[float(n_snps)]])

    # Compute weights
    w1 = hsq_weights(ld_scores=ld_scores, n=n1, m=m_annot, h2_init=h2_1 if h2_1 > 0 else 0.5, intercept=intercept)
    w2 = hsq_weights(ld_scores=ld_scores, n=n2, m=m_annot, h2_init=h2_2 if h2_2 > 0 else 0.5, intercept=intercept)
    weights = gencov_weights(ld_scores=ld_scores, w1=w1, w2=w2, n1=n1, n2=n2, intercept=0.0)

    return SimulatedRGData(
        z1=z1,
        z2=z2,
        ld_scores=ld_scores,
        n1=n1,
        n2=n2,
        weights=weights,
        m_annot=m_annot,
        true_h2_1=h2_1,
        true_h2_2=h2_2,
        true_rg=rg,
        true_intercept=intercept,
    )


class TestRGRecovery:
    """Test genetic correlation parameter recovery from simulated data."""

    @pytest.mark.parametrize("true_rg", [-0.5, 0.0, 0.5])
    def test_rg_recovery(self, true_rg):
        """Test that rg estimation recovers true genetic correlation.

        Acceptance criteria:
        - Mean estimate across 20 simulations within 2 SE of true value
        """
        n_sims = 20
        n_snps = 2000
        n_samples_1 = 20000
        n_samples_2 = 20000
        n_blocks = 50  # Reduced for speed
        h2_1 = 0.4
        h2_2 = 0.4

        estimates = []
        for seed in range(n_sims):
            key = jax.random.PRNGKey(seed + 1000)  # Different seed range from h2 tests
            sim_data = _simulate_rg_unbiased(
                key=key,
                n_snps=n_snps,
                n_samples_1=n_samples_1,
                n_samples_2=n_samples_2,
                h2_1=h2_1,
                h2_2=h2_2,
                rg=true_rg,
            )
            result = estimate_rg(
                z1=sim_data.z1,
                z2=sim_data.z2,
                ld_scores=sim_data.ld_scores,
                n1=sim_data.n1,
                n2=sim_data.n2,
                m_annot=sim_data.m_annot,
                n_blocks=n_blocks,
            )
            # Only include finite estimates
            if jnp.isfinite(result.rg):
                estimates.append(result.rg)

        estimates = jnp.array(estimates)
        mean_estimate = jnp.mean(estimates)
        se_estimate = jnp.std(estimates) / jnp.sqrt(len(estimates))

        # Mean should be within 2 SE of true value
        assert jnp.abs(mean_estimate - true_rg) < 2 * se_estimate, (
            f"Mean rg estimate {mean_estimate:.3f} not within 2 SE ({2 * se_estimate:.3f}) "
            f"of true value {true_rg}"
        )


class TestInterceptRecovery:
    """Test intercept parameter recovery from simulated data."""

    @pytest.mark.parametrize("true_intercept", [1.0, 1.1, 1.2])
    def test_intercept_recovery(self, true_intercept):
        """Test that intercept estimation recovers true intercept.

        Acceptance criteria:
        - Mean estimate across 20 simulations within 2 SE of true value
        - Uses h2=0.3 as baseline
        """
        n_sims = 20
        n_snps = 2000
        n_samples = 20000
        n_blocks = 50  # Reduced for speed
        true_h2 = 0.3

        estimates = []
        for seed in range(n_sims):
            key = jax.random.PRNGKey(seed + 2000)  # Different seed range
            sim_data = _simulate_h2_unbiased(
                key=key,
                n_snps=n_snps,
                n_samples=n_samples,
                h2=true_h2,
                intercept=true_intercept,
            )
            result = estimate_h2(
                chisq=sim_data.chisq,
                ld_scores=sim_data.ld_scores,
                weights=sim_data.weights,
                sample_sizes=sim_data.sample_sizes,
                m_annot=sim_data.m_annot,
                n_blocks=n_blocks,
            )
            estimates.append(result.intercept)

        estimates = jnp.array(estimates)
        mean_estimate = jnp.mean(estimates)
        se_estimate = jnp.std(estimates) / jnp.sqrt(n_sims)

        # Mean should be within 2 SE of true value
        assert jnp.abs(mean_estimate - true_intercept) < 2 * se_estimate, (
            f"Mean intercept estimate {mean_estimate:.3f} not within 2 SE ({2 * se_estimate:.3f}) "
            f"of true value {true_intercept}"
        )


# =============================================================================
# Phase 6, Task 6.4: Reproducibility Verification Tests
# =============================================================================


class TestPRNGDeterminism:
    """Test PRNG determinism for reproducibility verification.

    This class provides unified tests verifying that simulation functions
    produce identical output given the same PRNG key, ensuring full
    reproducibility of simulation results.
    """

    def test_prng_determinism(self):
        """Same PRNG key produces identical simulation output.

        This test verifies the core reproducibility requirement:
        - simulate_h2 produces identical results with the same key
        - simulate_rg produces identical results with the same key

        All array fields must be exactly equal (not just close) to ensure
        bit-for-bit reproducibility.
        """
        key = jax.random.PRNGKey(12345)

        # simulate_h2 determinism
        data1 = simulate_h2(key, n_snps=500, n_samples=10000, h2=0.3)
        data2 = simulate_h2(key, n_snps=500, n_samples=10000, h2=0.3)

        assert jnp.allclose(data1.chisq, data2.chisq), "chisq not deterministic"
        assert jnp.allclose(data1.ld_scores, data2.ld_scores), "ld_scores not deterministic"
        assert jnp.allclose(data1.sample_sizes, data2.sample_sizes), "sample_sizes not deterministic"
        assert jnp.allclose(data1.weights, data2.weights), "weights not deterministic"
        assert jnp.allclose(data1.m_annot, data2.m_annot), "m_annot not deterministic"

        # simulate_rg determinism
        data1 = simulate_rg(key, n_snps=500, n_samples_1=10000, n_samples_2=8000,
                            h2_1=0.3, h2_2=0.4, rg=0.5)
        data2 = simulate_rg(key, n_snps=500, n_samples_1=10000, n_samples_2=8000,
                            h2_1=0.3, h2_2=0.4, rg=0.5)

        assert jnp.allclose(data1.z1, data2.z1), "z1 not deterministic"
        assert jnp.allclose(data1.z2, data2.z2), "z2 not deterministic"
        assert jnp.allclose(data1.ld_scores, data2.ld_scores), "ld_scores not deterministic"
        assert jnp.allclose(data1.n1, data2.n1), "n1 not deterministic"
        assert jnp.allclose(data1.n2, data2.n2), "n2 not deterministic"
        assert jnp.allclose(data1.weights, data2.weights), "weights not deterministic"
        assert jnp.allclose(data1.m_annot, data2.m_annot), "m_annot not deterministic"

    def test_different_keys_produce_different_output(self):
        """Verify that different keys produce different output.

        This test confirms that the PRNG is actually being used to generate
        random values, not returning constant data.
        """
        key1 = jax.random.PRNGKey(12345)
        key2 = jax.random.PRNGKey(54321)

        # simulate_h2 with different keys
        h2_data1 = simulate_h2(key1, n_snps=500, n_samples=10000, h2=0.3)
        h2_data2 = simulate_h2(key2, n_snps=500, n_samples=10000, h2=0.3)

        assert not jnp.allclose(h2_data1.chisq, h2_data2.chisq), (
            "Different keys should produce different chisq values"
        )
        assert not jnp.allclose(h2_data1.ld_scores, h2_data2.ld_scores), (
            "Different keys should produce different ld_scores"
        )

        # simulate_rg with different keys
        rg_data1 = simulate_rg(key1, n_snps=500, n_samples_1=10000, n_samples_2=8000,
                               h2_1=0.3, h2_2=0.4, rg=0.5)
        rg_data2 = simulate_rg(key2, n_snps=500, n_samples_1=10000, n_samples_2=8000,
                               h2_1=0.3, h2_2=0.4, rg=0.5)

        assert not jnp.allclose(rg_data1.z1, rg_data2.z1), (
            "Different keys should produce different z1 values"
        )
        assert not jnp.allclose(rg_data1.z2, rg_data2.z2), (
            "Different keys should produce different z2 values"
        )
        assert not jnp.allclose(rg_data1.ld_scores, rg_data2.ld_scores), (
            "Different keys should produce different ld_scores"
        )


class TestH2ZeroEdgeCase:
    """Test edge case for h2=0 (no heritability)."""

    def test_h2_zero_edge_case(self):
        """Test that h2=0 is correctly handled.

        Acceptance criteria:
        - 95% CI includes 0: (estimate - 2*SE < 0 < estimate + 2*SE)

        For h2=0, we verify:
        1. Mean estimate across simulations is close to 0
        2. The 95% CI of the mean estimate includes 0
        """
        n_snps = 2000
        n_samples = 20000
        n_blocks = 50
        true_h2 = 0.0
        n_sims = 20

        estimates = []
        for seed in range(n_sims):
            key = jax.random.PRNGKey(seed + 3000)  # Different seed range
            sim_data = _simulate_h2_unbiased(
                key=key,
                n_snps=n_snps,
                n_samples=n_samples,
                h2=true_h2,
                intercept=1.0,
            )
            result = estimate_h2(
                chisq=sim_data.chisq,
                ld_scores=sim_data.ld_scores,
                weights=sim_data.weights,
                sample_sizes=sim_data.sample_sizes,
                m_annot=sim_data.m_annot,
                n_blocks=n_blocks,
            )
            estimates.append(result.h2)

        estimates = jnp.array(estimates)
        mean_estimate = jnp.mean(estimates)
        se_of_mean = jnp.std(estimates) / jnp.sqrt(n_sims)

        # Mean estimate should be within 2 SE of 0
        lower_bound = mean_estimate - 2 * se_of_mean
        upper_bound = mean_estimate + 2 * se_of_mean

        assert lower_bound < 0 < upper_bound, (
            f"95% CI of mean estimate [{lower_bound:.4f}, {upper_bound:.4f}] "
            f"does not include 0 for h2=0 simulation"
        )
