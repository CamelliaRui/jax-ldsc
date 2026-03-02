"""Parity tests for LD score computation against NumPy reference implementation.

These tests verify that the JAX implementation of compute_ld_scores produces
results that match a known NumPy reference to within specified tolerances.
"""

import jax.numpy as jnp
import numpy as np
import pytest

from ldsc_jax.core.ldscore import compute_ld_scores


def numpy_ld_scores(geno: np.ndarray, block_left: np.ndarray) -> np.ndarray:
    """NumPy reference implementation for LD score computation.

    For each SNP j, computes:
        ℓ_j = sum_{k in window} r²_{jk}

    where window is from block_left[j] to j (inclusive).

    Args:
        geno: Normalized genotype matrix (n_indiv, n_snps).
        block_left: For each SNP, index of leftmost SNP in its LD window.

    Returns:
        LD scores with shape (n_snps,).
    """
    n_indiv, n_snps = geno.shape
    ld_scores = np.zeros(n_snps)
    for j in range(n_snps):
        left = block_left[j]
        for k in range(left, j + 1):  # window from block_left[j] to j (inclusive)
            r = np.corrcoef(geno[:, j], geno[:, k])[0, 1]
            ld_scores[j] += r ** 2
    return ld_scores


def numpy_ld_scores_annot(
    geno: np.ndarray,
    block_left: np.ndarray,
    annot: np.ndarray,
) -> np.ndarray:
    """NumPy reference implementation for annotated LD score computation.

    For each SNP j and annotation a, computes:
        ℓ_{ja} = sum_{k in window} r²_{jk} * annot[k, a]

    Args:
        geno: Normalized genotype matrix (n_indiv, n_snps).
        block_left: For each SNP, index of leftmost SNP in its LD window.
        annot: Annotation matrix (n_snps, n_annot).

    Returns:
        LD scores with shape (n_snps, n_annot).
    """
    n_indiv, n_snps = geno.shape
    n_annot = annot.shape[1]
    ld_scores = np.zeros((n_snps, n_annot))
    for j in range(n_snps):
        left = block_left[j]
        for k in range(left, j + 1):
            r = np.corrcoef(geno[:, j], geno[:, k])[0, 1]
            r_sq = r ** 2
            ld_scores[j, :] += r_sq * annot[k, :]
    return ld_scores


@pytest.fixture
def reference_data():
    """Generate reference data for LD score parity tests.

    This follows the test data generation from the implementation plan:
    - n_indiv=100, n_snps=20
    - Random normalized genotypes
    - Window size of 5 SNPs to the left
    """
    np.random.seed(42)
    n_indiv, n_snps = 100, 20

    # Generate normalized genotypes (random, uncorrelated for simplicity)
    genotypes = np.random.randn(n_indiv, n_snps)

    # Define windows: each SNP sees 5 SNPs to its left
    window_size = 5
    block_left = np.array([max(0, j - window_size) for j in range(n_snps)])

    # Compute NumPy reference LD scores
    expected_ld_scores = numpy_ld_scores(genotypes, block_left)

    return {
        "genotypes": genotypes,
        "block_left": block_left,
        "n_indiv": n_indiv,
        "n_snps": n_snps,
        "expected_ld_scores": expected_ld_scores,
    }


@pytest.fixture
def reference_data_with_annot():
    """Generate reference data with annotations for partitioned LD score tests."""
    np.random.seed(42)
    n_indiv, n_snps, n_annot = 100, 20, 3

    # Generate normalized genotypes
    genotypes = np.random.randn(n_indiv, n_snps)

    # Define windows: each SNP sees 5 SNPs to its left
    window_size = 5
    block_left = np.array([max(0, j - window_size) for j in range(n_snps)])

    # Generate annotation matrix (binary + continuous)
    np.random.seed(123)  # Different seed for annotations
    annot = np.zeros((n_snps, n_annot))
    annot[:, 0] = 1.0  # Base annotation (all 1s)
    annot[:, 1] = np.random.binomial(1, 0.3, n_snps)  # Binary annotation
    annot[:, 2] = np.random.rand(n_snps)  # Continuous annotation

    # Compute NumPy reference annotated LD scores
    expected_ld_scores = numpy_ld_scores_annot(genotypes, block_left, annot)

    return {
        "genotypes": genotypes,
        "block_left": block_left,
        "annot": annot,
        "n_indiv": n_indiv,
        "n_snps": n_snps,
        "n_annot": n_annot,
        "expected_ld_scores": expected_ld_scores,
    }


class TestLDScoreParity:
    """Test that JAX LD score computation matches NumPy reference."""

    def test_ld_scores_basic_parity(self, reference_data):
        """Test that basic LD scores match NumPy reference within tolerance.

        Acceptance criteria:
        - LD scores match within rtol=1e-5, atol=1e-8
        - Output shape is (n_snps,)
        """
        data = reference_data

        # Convert inputs to JAX arrays
        genotypes_jax = jnp.array(data["genotypes"])
        block_left_jax = jnp.array(data["block_left"])

        # Run JAX implementation
        result = compute_ld_scores(
            genotypes=genotypes_jax,
            block_left=block_left_jax,
            chunk_size=50,
            annot=None,
        )

        # Verify output shape
        assert result.shape == (data["n_snps"],), (
            f"Output shape mismatch: {result.shape} vs ({data['n_snps']},)"
        )

        # Verify values match reference
        rtol = 1e-5
        atol = 1e-8
        expected = data["expected_ld_scores"]

        np.testing.assert_allclose(
            np.array(result),
            expected,
            rtol=rtol,
            atol=atol,
            err_msg="LD scores do not match NumPy reference",
        )

    def test_ld_scores_with_annotations_parity(self, reference_data_with_annot):
        """Test that annotated LD scores match NumPy reference within tolerance.

        Acceptance criteria:
        - LD scores match within rtol=1e-5, atol=1e-8
        - Output shape is (n_snps, n_annot)
        """
        data = reference_data_with_annot

        # Convert inputs to JAX arrays
        genotypes_jax = jnp.array(data["genotypes"])
        block_left_jax = jnp.array(data["block_left"])
        annot_jax = jnp.array(data["annot"])

        # Run JAX implementation
        result = compute_ld_scores(
            genotypes=genotypes_jax,
            block_left=block_left_jax,
            chunk_size=50,
            annot=annot_jax,
        )

        # Verify output shape
        assert result.shape == (data["n_snps"], data["n_annot"]), (
            f"Output shape mismatch: {result.shape} vs ({data['n_snps']}, {data['n_annot']})"
        )

        # Verify values match reference
        rtol = 1e-5
        atol = 1e-8
        expected = data["expected_ld_scores"]

        np.testing.assert_allclose(
            np.array(result),
            expected,
            rtol=rtol,
            atol=atol,
            err_msg="Annotated LD scores do not match NumPy reference",
        )

    def test_ld_scores_diagonal_is_one(self, reference_data):
        """Test that r²_{jj} = 1 contributes correctly to LD scores.

        Each SNP should have at least LD score >= 1 (self-correlation contribution).
        """
        data = reference_data

        genotypes_jax = jnp.array(data["genotypes"])
        block_left_jax = jnp.array(data["block_left"])

        result = compute_ld_scores(
            genotypes=genotypes_jax,
            block_left=block_left_jax,
            chunk_size=50,
            annot=None,
        )

        # All LD scores should be >= 1 (at minimum, r²_{jj} = 1)
        assert jnp.all(result >= 1.0 - 1e-6), (
            f"LD scores should all be >= 1, but min is {float(jnp.min(result))}"
        )

    def test_ld_scores_non_negative(self, reference_data):
        """Test that all LD scores are non-negative (r² is always >= 0)."""
        data = reference_data

        genotypes_jax = jnp.array(data["genotypes"])
        block_left_jax = jnp.array(data["block_left"])

        result = compute_ld_scores(
            genotypes=genotypes_jax,
            block_left=block_left_jax,
            chunk_size=50,
            annot=None,
        )

        assert jnp.all(result >= 0), (
            f"LD scores should be non-negative, but min is {float(jnp.min(result))}"
        )


class TestLDScoreChunking:
    """Test chunked processing for memory efficiency."""

    def test_chunk_size_consistency(self, reference_data):
        """Test that different chunk sizes produce the same result."""
        data = reference_data

        genotypes_jax = jnp.array(data["genotypes"])
        block_left_jax = jnp.array(data["block_left"])

        # Compute with different chunk sizes
        result_small = compute_ld_scores(
            genotypes=genotypes_jax,
            block_left=block_left_jax,
            chunk_size=5,
            annot=None,
        )

        result_large = compute_ld_scores(
            genotypes=genotypes_jax,
            block_left=block_left_jax,
            chunk_size=100,
            annot=None,
        )

        # Results should be identical (within floating point tolerance)
        np.testing.assert_allclose(
            np.array(result_small),
            np.array(result_large),
            rtol=1e-10,
            atol=1e-12,
            err_msg="Different chunk sizes produce different results",
        )

    def test_chunk_size_one(self, reference_data):
        """Test that chunk_size=1 (minimum) works correctly."""
        data = reference_data

        genotypes_jax = jnp.array(data["genotypes"])
        block_left_jax = jnp.array(data["block_left"])

        result = compute_ld_scores(
            genotypes=genotypes_jax,
            block_left=block_left_jax,
            chunk_size=1,
            annot=None,
        )

        # Verify values match reference
        rtol = 1e-5
        atol = 1e-8
        expected = data["expected_ld_scores"]

        np.testing.assert_allclose(
            np.array(result),
            expected,
            rtol=rtol,
            atol=atol,
            err_msg="LD scores with chunk_size=1 do not match reference",
        )


class TestLDScoreEdgeCases:
    """Test edge cases and special scenarios."""

    def test_single_snp(self):
        """Test LD score computation with a single SNP."""
        np.random.seed(42)
        n_indiv = 50

        # Single SNP genotype
        genotypes = np.random.randn(n_indiv, 1)
        block_left = np.array([0])

        genotypes_jax = jnp.array(genotypes)
        block_left_jax = jnp.array(block_left)

        result = compute_ld_scores(
            genotypes=genotypes_jax,
            block_left=block_left_jax,
            chunk_size=50,
            annot=None,
        )

        # Single SNP LD score should be 1 (r²_{00} = 1)
        assert result.shape == (1,)
        np.testing.assert_allclose(
            np.array(result),
            np.array([1.0]),
            rtol=1e-5,
            atol=1e-8,
            err_msg="Single SNP LD score should be 1",
        )

    def test_no_window_overlap(self):
        """Test LD scores when each SNP only sees itself (no left neighbors)."""
        np.random.seed(42)
        n_indiv, n_snps = 50, 10

        genotypes = np.random.randn(n_indiv, n_snps)
        # Each SNP's window starts at itself (no left neighbors)
        block_left = np.arange(n_snps)

        genotypes_jax = jnp.array(genotypes)
        block_left_jax = jnp.array(block_left)

        result = compute_ld_scores(
            genotypes=genotypes_jax,
            block_left=block_left_jax,
            chunk_size=50,
            annot=None,
        )

        # All LD scores should be 1 (only self-correlation)
        np.testing.assert_allclose(
            np.array(result),
            np.ones(n_snps),
            rtol=1e-5,
            atol=1e-8,
            err_msg="LD scores without overlap should all be 1",
        )

    def test_perfectly_correlated_snps(self):
        """Test LD scores with perfectly correlated SNPs."""
        np.random.seed(42)
        n_indiv = 50

        # Two perfectly correlated SNPs (columns are identical)
        base = np.random.randn(n_indiv)
        genotypes = np.column_stack([base, base])
        block_left = np.array([0, 0])  # Both SNPs see each other

        genotypes_jax = jnp.array(genotypes)
        block_left_jax = jnp.array(block_left)

        result = compute_ld_scores(
            genotypes=genotypes_jax,
            block_left=block_left_jax,
            chunk_size=50,
            annot=None,
        )

        # SNP 0: only r²_{00} = 1
        # SNP 1: r²_{10} + r²_{11} = 1 + 1 = 2
        expected = np.array([1.0, 2.0])
        np.testing.assert_allclose(
            np.array(result),
            expected,
            rtol=1e-5,
            atol=1e-8,
            err_msg="LD scores for perfectly correlated SNPs are incorrect",
        )

    def test_larger_dataset(self):
        """Test LD scores on a larger dataset to verify chunking works correctly."""
        np.random.seed(42)
        n_indiv, n_snps = 200, 100

        genotypes = np.random.randn(n_indiv, n_snps)
        window_size = 10
        block_left = np.array([max(0, j - window_size) for j in range(n_snps)])

        expected = numpy_ld_scores(genotypes, block_left)

        genotypes_jax = jnp.array(genotypes)
        block_left_jax = jnp.array(block_left)

        result = compute_ld_scores(
            genotypes=genotypes_jax,
            block_left=block_left_jax,
            chunk_size=20,
            annot=None,
        )

        np.testing.assert_allclose(
            np.array(result),
            expected,
            rtol=1e-5,
            atol=1e-8,
            err_msg="LD scores on larger dataset do not match reference",
        )

    def test_zero_variance_snp(self):
        """Test LD score computation when a SNP has zero variance.

        This tests the fix for P4-003: Division by zero risk in _compute_correlation().
        When a genotype vector has all identical values (zero variance), the
        correlation should be defined as 0 rather than producing NaN.
        """
        np.random.seed(42)
        n_indiv, n_snps = 50, 5

        # Create genotypes where SNP 2 has zero variance (all identical values)
        genotypes = np.random.randn(n_indiv, n_snps)
        genotypes[:, 2] = 1.0  # All individuals have the same value

        # Window includes all SNPs to the left
        block_left = np.array([0, 0, 0, 0, 0])

        genotypes_jax = jnp.array(genotypes)
        block_left_jax = jnp.array(block_left)

        result = compute_ld_scores(
            genotypes=genotypes_jax,
            block_left=block_left_jax,
            chunk_size=50,
            annot=None,
        )

        # Verify no NaN values in the output
        assert not jnp.any(jnp.isnan(result)), (
            f"LD scores contain NaN values: {result}"
        )

        # Verify all LD scores are non-negative
        assert jnp.all(result >= 0), (
            f"LD scores should be non-negative, but got: {result}"
        )

        # The zero-variance SNP (index 2) should have LD score of 1.0
        # (only the self-correlation r^2_{22} = 0^2 contributes 0, but we need
        # to account for the self-correlation being 0 when variance is 0)
        # Actually, for zero-variance SNP: r_{jk} = 0 for all k != j, and
        # r_{jj} = 0/0 which we define as 0, so LD score = 0
        # But the SNPs in its window that correlate with each other still count
        # Wait - for SNP j=2: l_2 = sum_{k=0}^{2} r^2_{2k}
        # r_{2,0} = 0 (zero-var SNP), r_{2,1} = 0 (zero-var SNP), r_{2,2} = 0 (zero-var self)
        # So l_2 = 0
        assert float(result[2]) == 0.0, (
            f"Zero-variance SNP should have LD score of 0, but got {float(result[2])}"
        )
