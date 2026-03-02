"""Tests for GWAS summary statistics munging pipeline.

Tests verify:
1. Reading raw GWAS files with various column formats
2. Column name mapping to standard format
3. Z-score computation from BETA/SE, OR, or P
4. Filtering by INFO score and MAF
5. Removal of ambiguous SNPs (A/T or C/G)
6. Allele alignment to reference panel
7. Output of standardized .sumstats.gz format
"""

from pathlib import Path
import gzip
import tempfile

import numpy as np
import polars as pl
import pytest
from scipy import stats as scipy_stats

# Import will fail until implementation exists
from ldsc_jax.munge.munge import munge_sumstats


class TestBasicMunging:
    """Test basic munging workflow."""

    @pytest.fixture
    def raw_gwas_beta_se(self, tmp_path):
        """Create raw GWAS file with BETA/SE columns."""
        content = """rsid\teffect_allele\tother_allele\teffect\tse\tsample_size\tinfo\tmaf
rs1\tA\tG\t0.05\t0.02\t10000\t0.95\t0.3
rs2\tC\tT\t-0.036\t0.02\t10000\t0.92\t0.25
rs3\tG\tA\t0.01\t0.02\t9500\t0.98\t0.15
rs4\tA\tT\t0.02\t0.02\t10000\t0.91\t0.2
"""
        path = tmp_path / "raw_gwas.txt"
        path.write_text(content)
        return path

    def test_munge_returns_dataframe(self, raw_gwas_beta_se, tmp_path):
        """munge_sumstats should return Polars DataFrame."""
        output_path = tmp_path / "munged.sumstats.gz"
        result = munge_sumstats(
            raw_gwas_beta_se,
            output_path,
            snp_col="rsid",
            a1_col="effect_allele",
            a2_col="other_allele",
            beta_col="effect",
            se_col="se",
            n_col="sample_size",
            info_col="info",
            maf_col="maf",
        )
        assert isinstance(result, pl.DataFrame)

    def test_munge_has_standard_columns(self, raw_gwas_beta_se, tmp_path):
        """Munged output should have standardized column names."""
        output_path = tmp_path / "munged.sumstats.gz"
        result = munge_sumstats(
            raw_gwas_beta_se,
            output_path,
            snp_col="rsid",
            a1_col="effect_allele",
            a2_col="other_allele",
            beta_col="effect",
            se_col="se",
            n_col="sample_size",
            info_col="info",
            maf_col="maf",
        )
        assert "SNP" in result.columns
        assert "A1" in result.columns
        assert "A2" in result.columns
        assert "N" in result.columns
        assert "Z" in result.columns

    def test_munge_writes_output_file(self, raw_gwas_beta_se, tmp_path):
        """Munged data should be written to output file."""
        output_path = tmp_path / "munged.sumstats.gz"
        munge_sumstats(
            raw_gwas_beta_se,
            output_path,
            snp_col="rsid",
            a1_col="effect_allele",
            a2_col="other_allele",
            beta_col="effect",
            se_col="se",
            n_col="sample_size",
            info_col="info",
            maf_col="maf",
        )
        assert output_path.exists()

    def test_munge_filters_ambiguous_snps(self, raw_gwas_beta_se, tmp_path):
        """Ambiguous SNPs (A/T or C/G) should be filtered."""
        output_path = tmp_path / "munged.sumstats.gz"
        result = munge_sumstats(
            raw_gwas_beta_se,
            output_path,
            snp_col="rsid",
            a1_col="effect_allele",
            a2_col="other_allele",
            beta_col="effect",
            se_col="se",
            n_col="sample_size",
            info_col="info",
            maf_col="maf",
        )
        # rs4 has A/T alleles (ambiguous) and should be filtered
        assert "rs4" not in result["SNP"].to_list()
        assert result.shape[0] == 3

    def test_munge_z_from_beta_se(self, raw_gwas_beta_se, tmp_path):
        """Z should be computed correctly from BETA/SE."""
        output_path = tmp_path / "munged.sumstats.gz"
        result = munge_sumstats(
            raw_gwas_beta_se,
            output_path,
            snp_col="rsid",
            a1_col="effect_allele",
            a2_col="other_allele",
            beta_col="effect",
            se_col="se",
            n_col="sample_size",
            info_col="info",
            maf_col="maf",
        )
        # Z = BETA / SE
        # rs1: 0.05 / 0.02 = 2.5
        # rs2: -0.036 / 0.02 = -1.8
        # rs3: 0.01 / 0.02 = 0.5
        expected_z = np.array([2.5, -1.8, 0.5])
        np.testing.assert_allclose(
            result["Z"].to_numpy(),
            expected_z,
            rtol=1e-6
        )


class TestZScoreComputation:
    """Test Z-score computation from various input formats."""

    @pytest.fixture
    def gwas_with_or(self, tmp_path):
        """Create GWAS file with OR (odds ratio) instead of BETA."""
        # OR = exp(BETA), so BETA = log(OR)
        # Z = log(OR) / SE
        # Note: Using non-ambiguous alleles (not A/T or C/G)
        content = """SNP\tA1\tA2\tOR\tSE\tN
rs1\tA\tG\t1.5\t0.2\t10000
rs2\tC\tT\t0.8\t0.1\t10000
rs3\tG\tT\t1.2\t0.15\t9500
"""
        path = tmp_path / "gwas_or.txt"
        path.write_text(content)
        return path

    @pytest.fixture
    def gwas_with_p(self, tmp_path):
        """Create GWAS file with P-values only."""
        # Z = sign * norm.isf(p/2)
        # Note: Using non-ambiguous alleles (not A/T or C/G)
        content = """SNP\tA1\tA2\tP\tBETA\tN
rs1\tA\tG\t0.01\t0.05\t10000
rs2\tC\tT\t0.05\t-0.03\t10000
rs3\tG\tT\t0.001\t0.1\t9500
"""
        path = tmp_path / "gwas_p.txt"
        path.write_text(content)
        return path

    @pytest.fixture
    def gwas_with_z(self, tmp_path):
        """Create GWAS file with Z-scores already present."""
        # Note: Using non-ambiguous alleles (not A/T or C/G)
        content = """SNP\tA1\tA2\tZ\tN
rs1\tA\tG\t2.5\t10000
rs2\tC\tT\t-1.8\t10000
rs3\tG\tT\t0.5\t9500
"""
        path = tmp_path / "gwas_z.txt"
        path.write_text(content)
        return path

    def test_z_from_or(self, gwas_with_or, tmp_path):
        """Z should be computed from OR: Z = log(OR) / SE."""
        output_path = tmp_path / "munged.sumstats.gz"
        result = munge_sumstats(
            gwas_with_or,
            output_path,
            or_col="OR",
            se_col="SE",
        )
        # Z = log(OR) / SE
        # rs1: log(1.5) / 0.2 = 0.4055 / 0.2 = 2.027
        # rs2: log(0.8) / 0.1 = -0.2231 / 0.1 = -2.231
        expected_z = np.array([
            np.log(1.5) / 0.2,
            np.log(0.8) / 0.1,
            np.log(1.2) / 0.15,
        ])
        np.testing.assert_allclose(
            result["Z"].to_numpy(),
            expected_z,
            rtol=1e-5
        )

    def test_z_from_p_value(self, gwas_with_p, tmp_path):
        """Z should be computed from P: Z = sign(BETA) * norm.isf(p/2)."""
        output_path = tmp_path / "munged.sumstats.gz"
        result = munge_sumstats(
            gwas_with_p,
            output_path,
            p_col="P",
            beta_col="BETA",  # Need sign from BETA
        )
        # Z = sign(BETA) * norm.isf(p/2)
        # rs1: sign(0.05) * norm.isf(0.005) = 1 * 2.576 = 2.576
        # rs2: sign(-0.03) * norm.isf(0.025) = -1 * 1.96 = -1.96
        # rs3: sign(0.1) * norm.isf(0.0005) = 1 * 3.291 = 3.291
        expected_z = np.array([
            1 * scipy_stats.norm.isf(0.01 / 2),
            -1 * scipy_stats.norm.isf(0.05 / 2),
            1 * scipy_stats.norm.isf(0.001 / 2),
        ])
        np.testing.assert_allclose(
            result["Z"].to_numpy(),
            expected_z,
            rtol=1e-4
        )

    def test_z_passthrough(self, gwas_with_z, tmp_path):
        """Z should be used directly when present."""
        output_path = tmp_path / "munged.sumstats.gz"
        result = munge_sumstats(
            gwas_with_z,
            output_path,
            z_col="Z",
        )
        expected_z = np.array([2.5, -1.8, 0.5])
        np.testing.assert_allclose(
            result["Z"].to_numpy(),
            expected_z,
            rtol=1e-6
        )


class TestFiltering:
    """Test SNP filtering based on INFO, MAF, and alleles."""

    @pytest.fixture
    def gwas_with_low_info(self, tmp_path):
        """Create GWAS with varying INFO scores."""
        # Note: Using non-ambiguous alleles (not A/T or C/G)
        content = """SNP\tA1\tA2\tZ\tN\tINFO
rs1\tA\tG\t2.5\t10000\t0.95
rs2\tC\tT\t-1.8\t10000\t0.85
rs3\tG\tT\t0.5\t9500\t0.92
rs4\tA\tC\t1.2\t10000\t0.70
"""
        path = tmp_path / "gwas_info.txt"
        path.write_text(content)
        return path

    @pytest.fixture
    def gwas_with_low_maf(self, tmp_path):
        """Create GWAS with varying MAF values."""
        # Note: Using non-ambiguous alleles (not A/T or C/G)
        content = """SNP\tA1\tA2\tZ\tN\tMAF
rs1\tA\tG\t2.5\t10000\t0.30
rs2\tC\tT\t-1.8\t10000\t0.005
rs3\tG\tT\t0.5\t9500\t0.15
rs4\tA\tC\t1.2\t10000\t0.008
"""
        path = tmp_path / "gwas_maf.txt"
        path.write_text(content)
        return path

    @pytest.fixture
    def gwas_with_ambiguous_alleles(self, tmp_path):
        """Create GWAS with ambiguous allele pairs."""
        content = """SNP\tA1\tA2\tZ\tN
rs1\tA\tG\t2.5\t10000
rs2\tA\tT\t-1.8\t10000
rs3\tC\tG\t0.5\t9500
rs4\tC\tT\t1.2\t10000
rs5\tG\tC\t0.3\t10000
"""
        # rs2 (A/T) and rs3 (C/G) and rs5 (G/C) are ambiguous
        path = tmp_path / "gwas_ambig.txt"
        path.write_text(content)
        return path

    def test_filter_by_info(self, gwas_with_low_info, tmp_path):
        """SNPs with INFO < info_min should be filtered."""
        output_path = tmp_path / "munged.sumstats.gz"
        result = munge_sumstats(
            gwas_with_low_info,
            output_path,
            z_col="Z",
            info_col="INFO",
            info_min=0.9,
        )
        # rs2 (INFO=0.85) and rs4 (INFO=0.70) should be filtered
        assert "rs2" not in result["SNP"].to_list()
        assert "rs4" not in result["SNP"].to_list()
        assert result.shape[0] == 2

    def test_filter_by_maf(self, gwas_with_low_maf, tmp_path):
        """SNPs with MAF < maf_min should be filtered."""
        output_path = tmp_path / "munged.sumstats.gz"
        result = munge_sumstats(
            gwas_with_low_maf,
            output_path,
            z_col="Z",
            maf_col="MAF",
            maf_min=0.01,
        )
        # rs2 (MAF=0.005) and rs4 (MAF=0.008) should be filtered
        assert "rs2" not in result["SNP"].to_list()
        assert "rs4" not in result["SNP"].to_list()
        assert result.shape[0] == 2

    def test_filter_ambiguous_alleles(self, gwas_with_ambiguous_alleles, tmp_path):
        """Ambiguous SNPs (A/T, T/A, C/G, G/C) should be filtered."""
        output_path = tmp_path / "munged.sumstats.gz"
        result = munge_sumstats(
            gwas_with_ambiguous_alleles,
            output_path,
            z_col="Z",
        )
        # rs2 (A/T), rs3 (C/G), rs5 (G/C) are ambiguous
        assert "rs2" not in result["SNP"].to_list()
        assert "rs3" not in result["SNP"].to_list()
        assert "rs5" not in result["SNP"].to_list()
        # rs1 (A/G) and rs4 (C/T) should remain
        assert "rs1" in result["SNP"].to_list()
        assert "rs4" in result["SNP"].to_list()
        assert result.shape[0] == 2


class TestAlleleAlignment:
    """Test allele alignment to reference panel."""

    @pytest.fixture
    def gwas_for_alignment(self, tmp_path):
        """Create GWAS that needs allele alignment."""
        content = """SNP\tA1\tA2\tZ\tN
rs1\tA\tG\t2.5\t10000
rs2\tT\tC\t-1.8\t10000
rs3\tG\tA\t0.5\t9500
"""
        path = tmp_path / "gwas_align.txt"
        path.write_text(content)
        return path

    @pytest.fixture
    def reference_alleles(self):
        """Create reference panel for allele alignment."""
        # Reference: rs1 has A1=G, A2=A (flipped from GWAS)
        # rs2 has A1=C, A2=T (flipped from GWAS)
        # rs3 has A1=G, A2=A (same as GWAS)
        return pl.DataFrame({
            "SNP": ["rs1", "rs2", "rs3", "rs4"],
            "A1": ["G", "C", "G", "A"],
            "A2": ["A", "T", "A", "G"],
        })

    def test_allele_alignment_flips_z(self, gwas_for_alignment, reference_alleles, tmp_path):
        """Z-scores should be flipped when alleles are swapped."""
        output_path = tmp_path / "munged.sumstats.gz"
        result = munge_sumstats(
            gwas_for_alignment,
            output_path,
            z_col="Z",
            merge_alleles=reference_alleles,
        )
        # rs1: GWAS A1=A, ref A1=G -> flip Z: -2.5
        # rs2: GWAS A1=T, ref A1=C -> flip Z: 1.8
        # rs3: GWAS A1=G, ref A1=G -> same Z: 0.5
        expected_z = np.array([-2.5, 1.8, 0.5])
        np.testing.assert_allclose(
            result["Z"].to_numpy(),
            expected_z,
            rtol=1e-6
        )

    def test_allele_alignment_updates_alleles(self, gwas_for_alignment, reference_alleles, tmp_path):
        """Allele columns should be updated to match reference."""
        output_path = tmp_path / "munged.sumstats.gz"
        result = munge_sumstats(
            gwas_for_alignment,
            output_path,
            z_col="Z",
            merge_alleles=reference_alleles,
        )
        # All A1 should match reference
        assert result["A1"].to_list() == ["G", "C", "G"]
        assert result["A2"].to_list() == ["A", "T", "A"]

    def test_filters_snps_not_in_reference(self, gwas_for_alignment, tmp_path):
        """SNPs not in reference panel should be filtered."""
        # Reference with only rs1 and rs3
        reference = pl.DataFrame({
            "SNP": ["rs1", "rs3"],
            "A1": ["G", "G"],
            "A2": ["A", "A"],
        })
        output_path = tmp_path / "munged.sumstats.gz"
        result = munge_sumstats(
            gwas_for_alignment,
            output_path,
            z_col="Z",
            merge_alleles=reference,
        )
        # rs2 should be filtered (not in reference)
        assert "rs2" not in result["SNP"].to_list()
        assert result.shape[0] == 2


class TestFixedN:
    """Test fixed sample size when N column not present."""

    @pytest.fixture
    def gwas_without_n(self, tmp_path):
        """Create GWAS without N column."""
        content = """SNP\tA1\tA2\tZ
rs1\tA\tG\t2.5
rs2\tC\tT\t-1.8
rs3\tG\tC\t0.5
"""
        path = tmp_path / "gwas_no_n.txt"
        path.write_text(content)
        return path

    def test_fixed_n_value(self, gwas_without_n, tmp_path):
        """Fixed N should be used when n_value is provided."""
        output_path = tmp_path / "munged.sumstats.gz"
        result = munge_sumstats(
            gwas_without_n,
            output_path,
            z_col="Z",
            n_col=None,
            n_value=50000,
        )
        assert "N" in result.columns
        assert all(result["N"].to_numpy() == 50000)


class TestOutputFormat:
    """Test output file format."""

    @pytest.fixture
    def simple_gwas(self, tmp_path):
        """Create simple GWAS file."""
        content = """SNP\tA1\tA2\tZ\tN
rs1\tA\tG\t2.5\t10000
rs2\tC\tT\t-1.8\t10000
"""
        path = tmp_path / "simple.txt"
        path.write_text(content)
        return path

    def test_output_is_gzipped(self, simple_gwas, tmp_path):
        """Output file should be gzipped."""
        output_path = tmp_path / "munged.sumstats.gz"
        munge_sumstats(simple_gwas, output_path, z_col="Z")

        # Should be readable as gzip
        with gzip.open(output_path, "rt") as f:
            content = f.read()
        assert "SNP" in content

    def test_output_is_tab_separated(self, simple_gwas, tmp_path):
        """Output should be tab-separated."""
        output_path = tmp_path / "munged.sumstats.gz"
        munge_sumstats(simple_gwas, output_path, z_col="Z")

        with gzip.open(output_path, "rt") as f:
            first_line = f.readline()
        assert "\t" in first_line

    def test_output_readable_by_read_sumstats(self, simple_gwas, tmp_path):
        """Output should be readable by existing read_sumstats function."""
        from ldsc_jax.ingress.sumstats import read_sumstats

        output_path = tmp_path / "munged.sumstats.gz"
        munge_sumstats(simple_gwas, output_path, z_col="Z")

        # Should be readable without error
        result = read_sumstats(output_path)
        assert isinstance(result, pl.DataFrame)
        assert "Z" in result.columns


class TestEdgeCases:
    """Test edge cases and error handling."""

    @pytest.fixture
    def gwas_with_na(self, tmp_path):
        """Create GWAS with missing values."""
        content = """SNP\tA1\tA2\tBETA\tSE\tN
rs1\tA\tG\t0.05\t0.02\t10000
rs2\tC\tT\tNA\t0.02\t10000
rs3\tG\tC\t0.01\t0.02\t9500
"""
        path = tmp_path / "gwas_na.txt"
        path.write_text(content)
        return path

    def test_missing_input_file_raises_error(self, tmp_path):
        """Should raise error for missing input file."""
        with pytest.raises(FileNotFoundError):
            munge_sumstats(
                tmp_path / "nonexistent.txt",
                tmp_path / "output.sumstats.gz",
            )

    def test_missing_required_columns_raises_error(self, tmp_path):
        """Should raise error when required columns are missing."""
        content = """COL1\tCOL2
val1\tval2
"""
        path = tmp_path / "bad.txt"
        path.write_text(content)

        with pytest.raises(ValueError, match="SNP|column"):
            munge_sumstats(path, tmp_path / "out.sumstats.gz")

    def test_handles_na_values(self, gwas_with_na, tmp_path):
        """Should handle NA/missing values by filtering."""
        output_path = tmp_path / "munged.sumstats.gz"
        result = munge_sumstats(
            gwas_with_na,
            output_path,
            beta_col="BETA",
            se_col="SE",
        )
        # rs2 has NA BETA and should be filtered
        assert "rs2" not in result["SNP"].to_list()

    def test_accepts_path_object(self, tmp_path):
        """Should accept Path objects."""
        content = """SNP\tA1\tA2\tZ\tN
rs1\tA\tG\t2.5\t10000
"""
        input_path = tmp_path / "test.txt"
        input_path.write_text(content)
        output_path = tmp_path / "out.sumstats.gz"

        result = munge_sumstats(Path(input_path), Path(output_path), z_col="Z")
        assert isinstance(result, pl.DataFrame)

    def test_accepts_string_path(self, tmp_path):
        """Should accept string paths."""
        content = """SNP\tA1\tA2\tZ\tN
rs1\tA\tG\t2.5\t10000
"""
        input_path = tmp_path / "test.txt"
        input_path.write_text(content)
        output_path = tmp_path / "out.sumstats.gz"

        result = munge_sumstats(str(input_path), str(output_path), z_col="Z")
        assert isinstance(result, pl.DataFrame)


class TestIntegrationWithExpectedOutput:
    """Integration test verifying exact expected output."""

    @pytest.fixture
    def full_raw_gwas(self, tmp_path):
        """Create the full test case from task spec."""
        content = """rsid\teffect_allele\tother_allele\teffect\tse\tsample_size\tinfo\tmaf
rs1\tA\tG\t0.05\t0.02\t10000\t0.95\t0.3
rs2\tC\tT\t-0.036\t0.02\t10000\t0.92\t0.25
rs3\tG\tA\t0.01\t0.02\t9500\t0.98\t0.15
rs4\tA\tT\t0.02\t0.02\t10000\t0.91\t0.2
"""
        path = tmp_path / "raw_gwas.txt"
        path.write_text(content)
        return path

    def test_full_munging_pipeline(self, full_raw_gwas, tmp_path):
        """Full pipeline should produce expected output."""
        output_path = tmp_path / "munged.sumstats.gz"
        result = munge_sumstats(
            full_raw_gwas,
            output_path,
            snp_col="rsid",
            a1_col="effect_allele",
            a2_col="other_allele",
            beta_col="effect",
            se_col="se",
            n_col="sample_size",
            info_col="info",
            maf_col="maf",
        )

        # Expected: rs4 filtered (ambiguous A/T alleles)
        assert result.shape[0] == 3
        assert result["SNP"].to_list() == ["rs1", "rs2", "rs3"]

        # Z = BETA / SE
        expected_z = np.array([2.5, -1.8, 0.5])
        np.testing.assert_allclose(result["Z"].to_numpy(), expected_z, rtol=1e-6)

        # N values preserved
        expected_n = np.array([10000, 10000, 9500])
        np.testing.assert_array_equal(result["N"].to_numpy(), expected_n)

        # Alleles preserved
        assert result["A1"].to_list() == ["A", "C", "G"]
        assert result["A2"].to_list() == ["G", "T", "A"]
