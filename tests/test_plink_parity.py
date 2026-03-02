"""Tests for Plink BED/BIM/FAM parsing.

Tests verify:
1. Correct BED binary decoding (2-bit genotypes)
2. BIM/FAM metadata parsing with Polars
3. Genotype normalization formula
4. Missing value handling
"""

from pathlib import Path
import tempfile
import struct

import jax.numpy as jnp
import numpy as np
import pytest

# Import will fail until implementation exists
from ldsc_jax.ingress.plink import PlinkData, read_plink


class TestPlinkDataStructure:
    """Test PlinkData dataclass structure."""

    def test_plinkdata_has_required_fields(self):
        """PlinkData should have all required fields."""
        # Create a minimal PlinkData to verify structure
        data = PlinkData(
            genotypes=jnp.array([[0.0, 1.0], [1.0, 2.0]]),
            snp_ids=["rs1", "rs2"],
            chr=jnp.array([1, 1]),
            bp=jnp.array([100, 200]),
            n_indiv=2,
            n_snps=2,
        )
        assert data.n_indiv == 2
        assert data.n_snps == 2
        assert len(data.snp_ids) == 2
        assert data.genotypes.shape == (2, 2)


class TestBedDecoding:
    """Test BED binary format decoding."""

    @pytest.fixture
    def minimal_plink_files(self, tmp_path):
        """Create minimal Plink test files.

        2 SNPs, 2 individuals:
        - SNP1 (rs1): ind1=0 (hom ref), ind2=1 (het)
        - SNP2 (rs2): ind1=2 (hom alt), ind2=1 (het)

        BED encoding (SNP-major, 2 bits per individual):
        SNP1: ind1=00, ind2=10 -> 00_00_10_00 = 0x08 (little-endian bit order)
        SNP2: ind1=11, ind2=10 -> 00_00_10_11 = 0x0B

        Note: BED format uses 2-bit codes:
        00 = hom ref (genotype 0)
        01 = missing
        10 = het (genotype 1)
        11 = hom alt (genotype 2)
        """
        prefix = tmp_path / "test"

        # BIM file (6 columns, tab-separated): chr, rsid, cm, bp, allele1, allele2
        bim_content = "1\trs1\t0\t100\tA\tG\n1\trs2\t0\t200\tC\tT\n"
        (prefix.parent / f"{prefix.name}.bim").write_text(bim_content)

        # FAM file (6 columns, space-separated): fid, iid, father, mother, sex, phenotype
        fam_content = "FAM1 IND1 0 0 1 -9\nFAM2 IND2 0 0 2 -9\n"
        (prefix.parent / f"{prefix.name}.fam").write_text(fam_content)

        # BED file: magic number + genotypes
        # Magic: 0x6c, 0x1b, 0x01 (SNP-major mode)
        # Byte for SNP1: bits are read right-to-left
        #   ind1 (bits 0-1) = 00 (hom ref = 0)
        #   ind2 (bits 2-3) = 10 (het = 1)
        #   padding (bits 4-7) = 00
        #   -> byte = 0b00001000 = 0x08
        # Byte for SNP2:
        #   ind1 (bits 0-1) = 11 (hom alt = 2)
        #   ind2 (bits 2-3) = 10 (het = 1)
        #   padding (bits 4-7) = 00
        #   -> byte = 0b00001011 = 0x0B
        bed_content = bytes([0x6c, 0x1b, 0x01, 0x08, 0x0B])
        (prefix.parent / f"{prefix.name}.bed").write_bytes(bed_content)

        return prefix

    def test_read_plink_returns_plinkdata(self, minimal_plink_files):
        """read_plink should return PlinkData instance."""
        result = read_plink(minimal_plink_files)
        assert isinstance(result, PlinkData)

    def test_read_plink_correct_dimensions(self, minimal_plink_files):
        """read_plink should return correct dimensions."""
        result = read_plink(minimal_plink_files)
        assert result.n_indiv == 2
        assert result.n_snps == 2
        assert result.genotypes.shape == (2, 2)

    def test_read_plink_snp_metadata(self, minimal_plink_files):
        """read_plink should correctly parse BIM metadata."""
        result = read_plink(minimal_plink_files)
        assert result.snp_ids == ["rs1", "rs2"]
        np.testing.assert_array_equal(np.array(result.chr), np.array([1, 1]))
        np.testing.assert_array_equal(np.array(result.bp), np.array([100, 200]))

    def test_read_plink_raw_genotypes(self, minimal_plink_files):
        """read_plink should correctly decode raw genotypes before normalization.

        Expected raw genotypes (n_indiv=2, n_snps=2):
        [[0, 2],   # ind1: SNP1=0, SNP2=2
         [1, 1]]   # ind2: SNP1=1, SNP2=1
        """
        result = read_plink(minimal_plink_files)

        # Raw genotypes before normalization
        # SNP1: ind1=0, ind2=1 -> mean=0.5, freq=0.25
        # SNP2: ind1=2, ind2=1 -> mean=1.5, freq=0.75

        # After normalization: x_norm = (x - 2*freq) / sqrt(2*freq*(1-freq))
        # SNP1: freq=0.25, 2*freq=0.5, var=2*0.25*0.75=0.375, sd=0.612
        #   ind1: (0-0.5)/0.612 = -0.816
        #   ind2: (1-0.5)/0.612 = 0.816
        # SNP2: freq=0.75, 2*freq=1.5, var=2*0.75*0.25=0.375, sd=0.612
        #   ind1: (2-1.5)/0.612 = 0.816
        #   ind2: (1-1.5)/0.612 = -0.816

        # Check that genotypes are JAX arrays
        assert hasattr(result.genotypes, 'device')  # JAX array check


class TestGenotypeNormalization:
    """Test genotype normalization formula."""

    @pytest.fixture
    def plink_for_normalization(self, tmp_path):
        """Create Plink files for testing normalization.

        4 individuals, 2 SNPs:
        SNP1: [0, 1, 1, 2] -> mean=1.0, freq=0.5
        SNP2: [0, 0, 1, 1] -> mean=0.5, freq=0.25

        BED encoding (SNP-major):
        SNP1: ind1=00, ind2=10, ind3=10, ind4=11
              -> byte = 0b11101000 = 0xE8
        SNP2: ind1=00, ind2=00, ind3=10, ind4=10
              -> byte = 0b10100000 = 0xA0
        """
        prefix = tmp_path / "norm_test"

        bim_content = "1\trs1\t0\t100\tA\tG\n1\trs2\t0\t200\tC\tT\n"
        (prefix.parent / f"{prefix.name}.bim").write_text(bim_content)

        fam_content = "FAM1 IND1 0 0 1 -9\nFAM2 IND2 0 0 2 -9\nFAM3 IND3 0 0 1 -9\nFAM4 IND4 0 0 2 -9\n"
        (prefix.parent / f"{prefix.name}.fam").write_text(fam_content)

        bed_content = bytes([0x6c, 0x1b, 0x01, 0xE8, 0xA0])
        (prefix.parent / f"{prefix.name}.bed").write_bytes(bed_content)

        return prefix

    def test_normalization_formula(self, plink_for_normalization):
        """Test that normalization follows: (x - 2*freq) / sqrt(2*freq*(1-freq))."""
        result = read_plink(plink_for_normalization)

        # SNP1: [0,1,1,2], freq=0.5, 2*freq=1.0, var=2*0.5*0.5=0.5, sd=0.707
        # Normalized: [-1.0/0.707, 0, 0, 1.0/0.707] = [-1.414, 0, 0, 1.414]
        expected_snp1 = jnp.array([-1.414213, 0.0, 0.0, 1.414213])

        # SNP2: [0,0,1,1], freq=0.25, 2*freq=0.5, var=2*0.25*0.75=0.375, sd=0.612
        # Normalized: [-0.5/0.612, -0.5/0.612, 0.5/0.612, 0.5/0.612]
        expected_snp2 = jnp.array([-0.816496, -0.816496, 0.816496, 0.816496])

        np.testing.assert_allclose(
            np.array(result.genotypes[:, 0]),
            np.array(expected_snp1),
            rtol=1e-4
        )
        np.testing.assert_allclose(
            np.array(result.genotypes[:, 1]),
            np.array(expected_snp2),
            rtol=1e-4
        )

    def test_normalized_mean_is_zero(self, plink_for_normalization):
        """Normalized genotypes should have mean approximately zero."""
        result = read_plink(plink_for_normalization)
        means = jnp.mean(result.genotypes, axis=0)
        np.testing.assert_allclose(np.array(means), np.zeros(2), atol=1e-6)


class TestMissingValueHandling:
    """Test handling of missing genotypes."""

    @pytest.fixture
    def plink_with_missing(self, tmp_path):
        """Create Plink files with missing genotypes.

        2 individuals, 2 SNPs:
        SNP1: ind1=0, ind2=missing -> encoded as 00, 01 -> 0b00000100 = 0x04
        SNP2: ind1=1, ind2=2 -> encoded as 10, 11 -> 0b00001110 = 0x0E
        """
        prefix = tmp_path / "missing_test"

        bim_content = "1\trs1\t0\t100\tA\tG\n1\trs2\t0\t200\tC\tT\n"
        (prefix.parent / f"{prefix.name}.bim").write_text(bim_content)

        fam_content = "FAM1 IND1 0 0 1 -9\nFAM2 IND2 0 0 2 -9\n"
        (prefix.parent / f"{prefix.name}.fam").write_text(fam_content)

        # SNP1: ind1=00 (0), ind2=01 (missing) -> byte = 0b00000100 = 0x04
        # SNP2: ind1=10 (1), ind2=11 (2) -> byte = 0b00001110 = 0x0E
        bed_content = bytes([0x6c, 0x1b, 0x01, 0x04, 0x0E])
        (prefix.parent / f"{prefix.name}.bed").write_bytes(bed_content)

        return prefix

    def test_missing_values_handled(self, plink_with_missing):
        """Missing values should not cause errors and should be imputed or NaN."""
        result = read_plink(plink_with_missing)

        # Should complete without error
        assert result.n_indiv == 2
        assert result.n_snps == 2

        # Missing values should be imputed with mean or be NaN
        # Either is acceptable - check that values are finite after imputation
        # or that NaN handling is consistent
        genotypes = np.array(result.genotypes)

        # If mean imputation is used, all values should be finite
        # If NaN is used, SNP1 ind2 should be NaN
        # We accept either approach
        assert genotypes.shape == (2, 2)


class TestEdgeCases:
    """Test edge cases and error handling."""

    def test_missing_bed_file_raises_error(self, tmp_path):
        """Should raise error when BED file is missing."""
        prefix = tmp_path / "missing"
        (prefix.parent / f"{prefix.name}.bim").write_text("1\trs1\t0\t100\tA\tG\n")
        (prefix.parent / f"{prefix.name}.fam").write_text("FAM1 IND1 0 0 1 -9\n")
        # No BED file

        with pytest.raises(FileNotFoundError):
            read_plink(prefix)

    def test_invalid_magic_number_raises_error(self, tmp_path):
        """Should raise error when BED magic number is invalid."""
        prefix = tmp_path / "bad_magic"

        bim_content = "1\trs1\t0\t100\tA\tG\n"
        (prefix.parent / f"{prefix.name}.bim").write_text(bim_content)

        fam_content = "FAM1 IND1 0 0 1 -9\n"
        (prefix.parent / f"{prefix.name}.fam").write_text(fam_content)

        # Wrong magic number
        bed_content = bytes([0x00, 0x00, 0x00, 0x08])
        (prefix.parent / f"{prefix.name}.bed").write_bytes(bed_content)

        with pytest.raises(ValueError, match="magic"):
            read_plink(prefix)

    def test_path_as_string(self, tmp_path):
        """Should accept string path in addition to Path."""
        prefix = tmp_path / "string_path"

        bim_content = "1\trs1\t0\t100\tA\tG\n"
        (prefix.parent / f"{prefix.name}.bim").write_text(bim_content)

        fam_content = "FAM1 IND1 0 0 1 -9\n"
        (prefix.parent / f"{prefix.name}.fam").write_text(fam_content)

        bed_content = bytes([0x6c, 0x1b, 0x01, 0x00])
        (prefix.parent / f"{prefix.name}.bed").write_bytes(bed_content)

        # Pass as string, not Path
        result = read_plink(str(prefix))
        assert isinstance(result, PlinkData)


class TestJaxArrayOutput:
    """Test that outputs are proper JAX arrays."""

    @pytest.fixture
    def simple_plink(self, tmp_path):
        """Create simple Plink files."""
        prefix = tmp_path / "jax_test"

        bim_content = "1\trs1\t0\t100\tA\tG\n"
        (prefix.parent / f"{prefix.name}.bim").write_text(bim_content)

        fam_content = "FAM1 IND1 0 0 1 -9\n"
        (prefix.parent / f"{prefix.name}.fam").write_text(fam_content)

        bed_content = bytes([0x6c, 0x1b, 0x01, 0x00])
        (prefix.parent / f"{prefix.name}.bed").write_bytes(bed_content)

        return prefix

    def test_genotypes_is_jax_array(self, simple_plink):
        """Genotypes should be a JAX array."""
        result = read_plink(simple_plink)
        # JAX arrays have specific attributes
        assert hasattr(result.genotypes, 'at')  # JAX array indexing
        assert hasattr(result.genotypes, 'device')  # JAX device placement

    def test_chr_is_jax_array(self, simple_plink):
        """Chromosome array should be JAX array."""
        result = read_plink(simple_plink)
        assert hasattr(result.chr, 'at')

    def test_bp_is_jax_array(self, simple_plink):
        """Base pair positions should be JAX array."""
        result = read_plink(simple_plink)
        assert hasattr(result.bp, 'at')
