"""Tests for LDSC LD score file parsing.

Tests verify:
1. Reading .l2.ldscore.gz and .l2.ldscore formats
2. Single annotation format (L2 column)
3. Multiple annotation format (L2_0, L2_1, ... columns)
4. Required column validation (CHR, SNP, BP, L2/L2_*)
"""

from pathlib import Path
import gzip
import tempfile

import numpy as np
import polars as pl
import pytest

# Import will fail until implementation exists
from ldsc_jax.ingress.ldscore import read_ldscore


class TestSingleAnnotationFormat:
    """Test reading ldscore files with single annotation (L2 column)."""

    @pytest.fixture
    def ldscore_single(self, tmp_path):
        """Create ldscore file with single annotation."""
        content = """CHR\tSNP\tBP\tL2
1\trs1\t100\t5.5
1\trs2\t200\t8.2
1\trs3\t300\t3.1
"""
        path = tmp_path / "test.l2.ldscore"
        path.write_text(content)
        return path

    @pytest.fixture
    def ldscore_single_gz(self, tmp_path):
        """Create gzipped ldscore file with single annotation."""
        content = b"""CHR\tSNP\tBP\tL2
1\trs1\t100\t5.5
1\trs2\t200\t8.2
1\trs3\t300\t3.1
"""
        path = tmp_path / "test.l2.ldscore.gz"
        with gzip.open(path, "wb") as f:
            f.write(content)
        return path

    def test_read_ldscore_returns_dataframe(self, ldscore_single):
        """read_ldscore should return Polars DataFrame."""
        result = read_ldscore(ldscore_single)
        assert isinstance(result, pl.DataFrame)

    def test_read_ldscore_correct_columns(self, ldscore_single):
        """Result should have CHR, SNP, BP, and L2 columns."""
        result = read_ldscore(ldscore_single)
        assert "CHR" in result.columns
        assert "SNP" in result.columns
        assert "BP" in result.columns
        assert "L2" in result.columns

    def test_read_ldscore_correct_shape(self, ldscore_single):
        """Result should have correct number of rows."""
        result = read_ldscore(ldscore_single)
        assert result.shape[0] == 3

    def test_read_ldscore_correct_snp_values(self, ldscore_single):
        """SNP column should have correct values."""
        result = read_ldscore(ldscore_single)
        assert result["SNP"].to_list() == ["rs1", "rs2", "rs3"]

    def test_read_ldscore_correct_l2_values(self, ldscore_single):
        """L2 column should have correct values."""
        result = read_ldscore(ldscore_single)
        expected_l2 = np.array([5.5, 8.2, 3.1])
        np.testing.assert_allclose(
            result["L2"].to_numpy(),
            expected_l2,
            rtol=1e-6
        )

    def test_read_ldscore_correct_chr_values(self, ldscore_single):
        """CHR column should have correct values."""
        result = read_ldscore(ldscore_single)
        assert result["CHR"].to_list() == [1, 1, 1]

    def test_read_ldscore_correct_bp_values(self, ldscore_single):
        """BP column should have correct values."""
        result = read_ldscore(ldscore_single)
        assert result["BP"].to_list() == [100, 200, 300]

    def test_read_gzipped_file(self, ldscore_single_gz):
        """Should read gzipped ldscore files."""
        result = read_ldscore(ldscore_single_gz)
        assert isinstance(result, pl.DataFrame)
        assert result.shape[0] == 3
        assert result["SNP"].to_list() == ["rs1", "rs2", "rs3"]

    def test_accepts_string_path(self, ldscore_single):
        """Should accept string path in addition to Path object."""
        result = read_ldscore(str(ldscore_single))
        assert isinstance(result, pl.DataFrame)


class TestMultipleAnnotationFormat:
    """Test reading ldscore files with multiple annotations (L2_0, L2_1, ...)."""

    @pytest.fixture
    def ldscore_multi(self, tmp_path):
        """Create ldscore file with multiple annotations."""
        content = """CHR\tSNP\tBP\tL2_0\tL2_1
1\trs1\t100\t5.5\t2.1
1\trs2\t200\t8.2\t3.4
1\trs3\t300\t3.1\t1.5
"""
        path = tmp_path / "test_multi.l2.ldscore"
        path.write_text(content)
        return path

    @pytest.fixture
    def ldscore_multi_gz(self, tmp_path):
        """Create gzipped ldscore file with multiple annotations."""
        content = b"""CHR\tSNP\tBP\tL2_0\tL2_1
1\trs1\t100\t5.5\t2.1
1\trs2\t200\t8.2\t3.4
1\trs3\t300\t3.1\t1.5
"""
        path = tmp_path / "test_multi.l2.ldscore.gz"
        with gzip.open(path, "wb") as f:
            f.write(content)
        return path

    @pytest.fixture
    def ldscore_many_annotations(self, tmp_path):
        """Create ldscore file with many annotations."""
        content = """CHR\tSNP\tBP\tL2_0\tL2_1\tL2_2\tL2_3
1\trs1\t100\t5.5\t2.1\t1.0\t0.5
1\trs2\t200\t8.2\t3.4\t2.0\t1.0
"""
        path = tmp_path / "test_many.l2.ldscore"
        path.write_text(content)
        return path

    def test_read_multi_annotation_returns_dataframe(self, ldscore_multi):
        """read_ldscore should return Polars DataFrame for multi-annotation."""
        result = read_ldscore(ldscore_multi)
        assert isinstance(result, pl.DataFrame)

    def test_read_multi_annotation_correct_columns(self, ldscore_multi):
        """Result should have CHR, SNP, BP, and L2_* columns."""
        result = read_ldscore(ldscore_multi)
        assert "CHR" in result.columns
        assert "SNP" in result.columns
        assert "BP" in result.columns
        assert "L2_0" in result.columns
        assert "L2_1" in result.columns

    def test_read_multi_annotation_l2_0_values(self, ldscore_multi):
        """L2_0 column should have correct values."""
        result = read_ldscore(ldscore_multi)
        expected_l2_0 = np.array([5.5, 8.2, 3.1])
        np.testing.assert_allclose(
            result["L2_0"].to_numpy(),
            expected_l2_0,
            rtol=1e-6
        )

    def test_read_multi_annotation_l2_1_values(self, ldscore_multi):
        """L2_1 column should have correct values."""
        result = read_ldscore(ldscore_multi)
        expected_l2_1 = np.array([2.1, 3.4, 1.5])
        np.testing.assert_allclose(
            result["L2_1"].to_numpy(),
            expected_l2_1,
            rtol=1e-6
        )

    def test_read_gzipped_multi(self, ldscore_multi_gz):
        """Should read gzipped multi-annotation ldscore files."""
        result = read_ldscore(ldscore_multi_gz)
        assert "L2_0" in result.columns
        assert "L2_1" in result.columns

    def test_read_many_annotations(self, ldscore_many_annotations):
        """Should handle files with many annotation columns."""
        result = read_ldscore(ldscore_many_annotations)
        assert "L2_0" in result.columns
        assert "L2_1" in result.columns
        assert "L2_2" in result.columns
        assert "L2_3" in result.columns


class TestValidation:
    """Test required column validation."""

    @pytest.fixture
    def ldscore_missing_chr(self, tmp_path):
        """Create ldscore file missing CHR column."""
        content = """SNP\tBP\tL2
rs1\t100\t5.5
rs2\t200\t8.2
"""
        path = tmp_path / "test_no_chr.l2.ldscore"
        path.write_text(content)
        return path

    @pytest.fixture
    def ldscore_missing_snp(self, tmp_path):
        """Create ldscore file missing SNP column."""
        content = """CHR\tBP\tL2
1\t100\t5.5
1\t200\t8.2
"""
        path = tmp_path / "test_no_snp.l2.ldscore"
        path.write_text(content)
        return path

    @pytest.fixture
    def ldscore_missing_bp(self, tmp_path):
        """Create ldscore file missing BP column."""
        content = """CHR\tSNP\tL2
1\trs1\t5.5
1\trs2\t8.2
"""
        path = tmp_path / "test_no_bp.l2.ldscore"
        path.write_text(content)
        return path

    @pytest.fixture
    def ldscore_missing_l2(self, tmp_path):
        """Create ldscore file missing L2/L2_* columns."""
        content = """CHR\tSNP\tBP
1\trs1\t100
1\trs2\t200
"""
        path = tmp_path / "test_no_l2.l2.ldscore"
        path.write_text(content)
        return path

    def test_missing_chr_raises_error(self, ldscore_missing_chr):
        """Should raise ValueError when CHR column is missing."""
        with pytest.raises(ValueError, match="CHR"):
            read_ldscore(ldscore_missing_chr)

    def test_missing_snp_raises_error(self, ldscore_missing_snp):
        """Should raise ValueError when SNP column is missing."""
        with pytest.raises(ValueError, match="SNP"):
            read_ldscore(ldscore_missing_snp)

    def test_missing_bp_raises_error(self, ldscore_missing_bp):
        """Should raise ValueError when BP column is missing."""
        with pytest.raises(ValueError, match="BP"):
            read_ldscore(ldscore_missing_bp)

    def test_missing_l2_raises_error(self, ldscore_missing_l2):
        """Should raise ValueError when L2/L2_* columns are missing."""
        with pytest.raises(ValueError, match="L2"):
            read_ldscore(ldscore_missing_l2)


class TestEdgeCases:
    """Test edge cases and special scenarios."""

    @pytest.fixture
    def ldscore_extra_columns(self, tmp_path):
        """Create ldscore file with extra columns."""
        content = """CHR\tSNP\tBP\tCM\tL2\tMAF
1\trs1\t100\t0.1\t5.5\t0.2
1\trs2\t200\t0.2\t8.2\t0.3
"""
        path = tmp_path / "test_extra.l2.ldscore"
        path.write_text(content)
        return path

    @pytest.fixture
    def ldscore_different_chromosomes(self, tmp_path):
        """Create ldscore file with different chromosomes."""
        content = """CHR\tSNP\tBP\tL2
1\trs1\t100\t5.5
2\trs2\t200\t8.2
22\trs3\t300\t3.1
"""
        path = tmp_path / "test_chrs.l2.ldscore"
        path.write_text(content)
        return path

    def test_preserves_extra_columns(self, ldscore_extra_columns):
        """Extra columns should be preserved in output."""
        result = read_ldscore(ldscore_extra_columns)
        # Required columns present
        assert "CHR" in result.columns
        assert "SNP" in result.columns
        assert "BP" in result.columns
        assert "L2" in result.columns
        # Extra columns also present
        assert "CM" in result.columns
        assert "MAF" in result.columns

    def test_handles_different_chromosomes(self, ldscore_different_chromosomes):
        """Should handle files with different chromosomes."""
        result = read_ldscore(ldscore_different_chromosomes)
        assert result["CHR"].to_list() == [1, 2, 22]

    def test_file_not_found_raises_error(self, tmp_path):
        """Should raise FileNotFoundError for missing file."""
        with pytest.raises(FileNotFoundError):
            read_ldscore(tmp_path / "nonexistent.l2.ldscore")


class TestColumnNameNormalization:
    """Test case-insensitive column name matching."""

    @pytest.fixture
    def ldscore_lowercase(self, tmp_path):
        """Create ldscore with lowercase column names."""
        content = """chr\tsnp\tbp\tl2
1\trs1\t100\t5.5
1\trs2\t200\t8.2
"""
        path = tmp_path / "test_lower.l2.ldscore"
        path.write_text(content)
        return path

    @pytest.fixture
    def ldscore_mixed_case(self, tmp_path):
        """Create ldscore with mixed case column names."""
        content = """Chr\tSnp\tBp\tl2
1\trs1\t100\t5.5
1\trs2\t200\t8.2
"""
        path = tmp_path / "test_mixed.l2.ldscore"
        path.write_text(content)
        return path

    def test_lowercase_columns_normalized(self, ldscore_lowercase):
        """Lowercase column names should be normalized to uppercase."""
        result = read_ldscore(ldscore_lowercase)
        # All standard columns should be uppercase
        assert "CHR" in result.columns
        assert "SNP" in result.columns
        assert "BP" in result.columns
        assert "L2" in result.columns

    def test_mixed_case_columns_normalized(self, ldscore_mixed_case):
        """Mixed case column names should be normalized."""
        result = read_ldscore(ldscore_mixed_case)
        assert "CHR" in result.columns
        assert "SNP" in result.columns
        assert "BP" in result.columns
        assert "L2" in result.columns
