"""Tests for LDSC sumstats file parsing.

Tests verify:
1. Reading .sumstats.gz and .sumstats formats
2. Column name normalization (case-insensitive)
3. Z-score computation from BETA/SE when Z is missing
4. Required column validation
"""

from pathlib import Path
import gzip
import tempfile

import numpy as np
import polars as pl
import pytest

# Import will fail until implementation exists
from ldsc_jax.ingress.sumstats import read_sumstats


class TestBasicReading:
    """Test basic sumstats file reading."""

    @pytest.fixture
    def sumstats_with_z(self, tmp_path):
        """Create sumstats file with Z-scores."""
        content = """SNP\tA1\tA2\tN\tZ
rs1\tA\tG\t10000\t2.5
rs2\tC\tT\t10000\t-1.8
rs3\tG\tA\t9500\t0.5
"""
        path = tmp_path / "test.sumstats"
        path.write_text(content)
        return path

    @pytest.fixture
    def sumstats_gz(self, tmp_path):
        """Create gzipped sumstats file."""
        content = b"""SNP\tA1\tA2\tN\tZ
rs1\tA\tG\t10000\t2.5
rs2\tC\tT\t10000\t-1.8
rs3\tG\tA\t9500\t0.5
"""
        path = tmp_path / "test.sumstats.gz"
        with gzip.open(path, "wb") as f:
            f.write(content)
        return path

    def test_read_sumstats_returns_dataframe(self, sumstats_with_z):
        """read_sumstats should return Polars DataFrame."""
        result = read_sumstats(sumstats_with_z)
        assert isinstance(result, pl.DataFrame)

    def test_read_sumstats_correct_columns(self, sumstats_with_z):
        """Result should have standardized column names."""
        result = read_sumstats(sumstats_with_z)
        # Check for required columns (standardized to uppercase)
        assert "SNP" in result.columns
        assert "A1" in result.columns
        assert "A2" in result.columns
        assert "N" in result.columns
        assert "Z" in result.columns

    def test_read_sumstats_correct_values(self, sumstats_with_z):
        """Result should have correct values."""
        result = read_sumstats(sumstats_with_z)
        assert result.shape[0] == 3
        assert result["SNP"].to_list() == ["rs1", "rs2", "rs3"]
        np.testing.assert_allclose(
            result["Z"].to_numpy(),
            np.array([2.5, -1.8, 0.5]),
            rtol=1e-6
        )

    def test_read_gzipped_file(self, sumstats_gz):
        """Should read gzipped sumstats files."""
        result = read_sumstats(sumstats_gz)
        assert isinstance(result, pl.DataFrame)
        assert result.shape[0] == 3
        assert result["SNP"].to_list() == ["rs1", "rs2", "rs3"]

    def test_accepts_string_path(self, sumstats_with_z):
        """Should accept string path in addition to Path object."""
        result = read_sumstats(str(sumstats_with_z))
        assert isinstance(result, pl.DataFrame)


class TestZScoreComputation:
    """Test Z-score computation from BETA/SE."""

    @pytest.fixture
    def sumstats_with_beta_se(self, tmp_path):
        """Create sumstats file with BETA/SE instead of Z."""
        content = """SNP\tA1\tA2\tN\tBETA\tSE
rs1\tA\tG\t10000\t0.05\t0.02
rs2\tC\tT\t10000\t-0.036\t0.02
rs3\tG\tA\t9500\t0.01\t0.02
"""
        path = tmp_path / "test_beta.sumstats"
        path.write_text(content)
        return path

    def test_z_computed_from_beta_se(self, sumstats_with_beta_se):
        """Z should be computed as BETA/SE when not present."""
        result = read_sumstats(sumstats_with_beta_se)

        # Z = BETA / SE
        # rs1: 0.05 / 0.02 = 2.5
        # rs2: -0.036 / 0.02 = -1.8
        # rs3: 0.01 / 0.02 = 0.5
        expected_z = np.array([2.5, -1.8, 0.5])

        assert "Z" in result.columns
        np.testing.assert_allclose(
            result["Z"].to_numpy(),
            expected_z,
            rtol=1e-6
        )

    def test_z_column_present_after_computation(self, sumstats_with_beta_se):
        """Result should include computed Z column."""
        result = read_sumstats(sumstats_with_beta_se)
        assert "Z" in result.columns


class TestColumnNameNormalization:
    """Test case-insensitive column name matching."""

    @pytest.fixture
    def sumstats_lowercase(self, tmp_path):
        """Create sumstats with lowercase column names."""
        content = """snp\ta1\ta2\tn\tz
rs1\tA\tG\t10000\t2.5
rs2\tC\tT\t10000\t-1.8
"""
        path = tmp_path / "test_lower.sumstats"
        path.write_text(content)
        return path

    @pytest.fixture
    def sumstats_mixed_case(self, tmp_path):
        """Create sumstats with mixed case column names."""
        content = """Snp\tA1\ta2\tN\tZ
rs1\tA\tG\t10000\t2.5
rs2\tC\tT\t10000\t-1.8
"""
        path = tmp_path / "test_mixed.sumstats"
        path.write_text(content)
        return path

    @pytest.fixture
    def sumstats_beta_se_lowercase(self, tmp_path):
        """Create sumstats with lowercase beta/se."""
        content = """snp\ta1\ta2\tn\tbeta\tse
rs1\tA\tG\t10000\t0.05\t0.02
rs2\tC\tT\t10000\t-0.036\t0.02
"""
        path = tmp_path / "test_beta_lower.sumstats"
        path.write_text(content)
        return path

    def test_lowercase_columns_normalized(self, sumstats_lowercase):
        """Lowercase column names should be normalized to uppercase."""
        result = read_sumstats(sumstats_lowercase)
        # All standard columns should be uppercase
        assert "SNP" in result.columns
        assert "A1" in result.columns
        assert "A2" in result.columns
        assert "N" in result.columns
        assert "Z" in result.columns

    def test_mixed_case_columns_normalized(self, sumstats_mixed_case):
        """Mixed case column names should be normalized."""
        result = read_sumstats(sumstats_mixed_case)
        assert "SNP" in result.columns
        assert "A1" in result.columns
        assert "A2" in result.columns

    def test_beta_se_case_insensitive(self, sumstats_beta_se_lowercase):
        """BETA/SE columns should be recognized regardless of case."""
        result = read_sumstats(sumstats_beta_se_lowercase)
        # Z should be computed from beta/se even when lowercase
        assert "Z" in result.columns
        expected_z = np.array([2.5, -1.8])
        np.testing.assert_allclose(
            result["Z"].to_numpy(),
            expected_z,
            rtol=1e-6
        )


class TestValidation:
    """Test required column validation."""

    @pytest.fixture
    def sumstats_missing_snp(self, tmp_path):
        """Create sumstats missing SNP column."""
        content = """A1\tA2\tN\tZ
A\tG\t10000\t2.5
C\tT\t10000\t-1.8
"""
        path = tmp_path / "test_no_snp.sumstats"
        path.write_text(content)
        return path

    @pytest.fixture
    def sumstats_missing_z_and_beta(self, tmp_path):
        """Create sumstats missing both Z and BETA/SE."""
        content = """SNP\tA1\tA2\tN
rs1\tA\tG\t10000
rs2\tC\tT\t10000
"""
        path = tmp_path / "test_no_z.sumstats"
        path.write_text(content)
        return path

    @pytest.fixture
    def sumstats_missing_alleles(self, tmp_path):
        """Create sumstats missing allele columns."""
        content = """SNP\tN\tZ
rs1\t10000\t2.5
rs2\t10000\t-1.8
"""
        path = tmp_path / "test_no_alleles.sumstats"
        path.write_text(content)
        return path

    def test_missing_snp_raises_error(self, sumstats_missing_snp):
        """Should raise ValueError when SNP column is missing."""
        with pytest.raises(ValueError, match="SNP"):
            read_sumstats(sumstats_missing_snp)

    def test_missing_z_and_beta_se_raises_error(self, sumstats_missing_z_and_beta):
        """Should raise ValueError when both Z and BETA/SE are missing."""
        with pytest.raises(ValueError, match="Z|BETA|SE"):
            read_sumstats(sumstats_missing_z_and_beta)

    def test_missing_alleles_raises_error(self, sumstats_missing_alleles):
        """Should raise ValueError when allele columns are missing."""
        with pytest.raises(ValueError, match="A1|A2"):
            read_sumstats(sumstats_missing_alleles)


class TestEdgeCases:
    """Test edge cases and special scenarios."""

    @pytest.fixture
    def sumstats_with_both_z_and_beta(self, tmp_path):
        """Create sumstats with both Z and BETA/SE columns."""
        content = """SNP\tA1\tA2\tN\tZ\tBETA\tSE
rs1\tA\tG\t10000\t2.5\t0.05\t0.02
rs2\tC\tT\t10000\t-1.8\t-0.036\t0.02
"""
        path = tmp_path / "test_both.sumstats"
        path.write_text(content)
        return path

    @pytest.fixture
    def sumstats_extra_columns(self, tmp_path):
        """Create sumstats with extra columns."""
        content = """SNP\tCHR\tBP\tA1\tA2\tN\tZ\tP
rs1\t1\t100\tA\tG\t10000\t2.5\t0.01
rs2\t1\t200\tC\tT\t10000\t-1.8\t0.05
"""
        path = tmp_path / "test_extra.sumstats"
        path.write_text(content)
        return path

    def test_prefers_existing_z_over_computed(self, sumstats_with_both_z_and_beta):
        """When Z column exists, should use it instead of computing."""
        result = read_sumstats(sumstats_with_both_z_and_beta)
        # Z values from file should be used
        expected_z = np.array([2.5, -1.8])
        np.testing.assert_allclose(
            result["Z"].to_numpy(),
            expected_z,
            rtol=1e-6
        )

    def test_preserves_extra_columns(self, sumstats_extra_columns):
        """Extra columns should be preserved in output."""
        result = read_sumstats(sumstats_extra_columns)
        # Required columns present
        assert "SNP" in result.columns
        assert "Z" in result.columns
        # Extra columns also present
        assert "CHR" in result.columns
        assert "BP" in result.columns
        assert "P" in result.columns

    def test_file_not_found_raises_error(self, tmp_path):
        """Should raise FileNotFoundError for missing file."""
        with pytest.raises(FileNotFoundError):
            read_sumstats(tmp_path / "nonexistent.sumstats")
