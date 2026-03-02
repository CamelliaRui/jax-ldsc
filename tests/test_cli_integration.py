"""Tests for ldsc-jax CLI integration.

Tests verify:
1. munge subcommand produces .sumstats.gz
2. ldscore subcommand produces .l2.ldscore.gz
3. h2 subcommand outputs heritability estimate
4. rg subcommand outputs genetic correlation
5. Invalid input produces clear error message
6. Missing args shows help
"""

import gzip
import os
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from ldsc_jax.cli.main import app


runner = CliRunner()


class TestMungeSubcommand:
    """Test munge subcommand."""

    @pytest.fixture
    def raw_gwas_file(self, tmp_path):
        """Create a raw GWAS summary statistics file."""
        content = """SNP\tA1\tA2\tBETA\tSE\tN
rs1\tA\tG\t0.05\t0.02\t10000
rs2\tC\tT\t-0.036\t0.02\t10000
rs3\tG\tA\t0.01\t0.02\t9500
rs4\tA\tT\t0.02\t0.02\t10000
"""
        path = tmp_path / "raw_gwas.txt"
        path.write_text(content)
        return path

    def test_munge_subcommand(self, raw_gwas_file, tmp_path):
        """Test munge produces .sumstats.gz file."""
        output_prefix = str(tmp_path / "munged")

        result = runner.invoke(
            app,
            [
                "munge",
                "--sumstats", str(raw_gwas_file),
                "--out", output_prefix,
                "--beta-col", "BETA",
                "--se-col", "SE",
            ],
        )

        # Check exit code
        assert result.exit_code == 0, f"Command failed with: {result.output}"

        # Check output file exists
        output_file = Path(output_prefix + ".sumstats.gz")
        assert output_file.exists(), f"Expected {output_file} to exist"

        # Verify it's a valid gzipped file with expected content
        with gzip.open(output_file, "rt") as f:
            content = f.read()
        assert "SNP" in content
        assert "Z" in content
        # rs4 should be filtered (A/T is ambiguous)
        assert "rs4" not in content


class TestLdscoreSubcommand:
    """Test ldscore subcommand."""

    @pytest.fixture
    def plink_files(self, tmp_path):
        """Create minimal plink BED/BIM/FAM files."""
        # BIM file: chr, rsid, cm, bp, allele1, allele2
        bim_content = """1\trs1\t0\t1000\tA\tG
1\trs2\t0\t2000\tC\tT
1\trs3\t0\t3000\tG\tA
"""
        (tmp_path / "test.bim").write_text(bim_content)

        # FAM file: fid, iid, father, mother, sex, phenotype
        fam_content = """FAM1 IND1 0 0 1 -9
FAM2 IND2 0 0 2 -9
FAM3 IND3 0 0 1 -9
"""
        (tmp_path / "test.fam").write_text(fam_content)

        # BED file: magic number + genotype data
        # Magic number: 0x6c, 0x1b, 0x01 (SNP-major mode)
        # Each SNP: ceil(3/4) = 1 byte per SNP
        # Genotypes: 00=hom ref, 01=missing, 10=het, 11=hom alt
        # SNP1: IND1=0, IND2=1, IND3=2 -> 00 10 11 (pad 00) -> 0b00111000 = 0x38
        # SNP2: IND1=1, IND2=1, IND3=0 -> 10 10 00 (pad 00) -> 0b00001010 = 0x0A
        # SNP3: IND1=2, IND2=0, IND3=1 -> 11 00 10 (pad 00) -> 0b00100011 = 0x23
        bed_data = bytes([0x6c, 0x1b, 0x01, 0x38, 0x0A, 0x23])
        (tmp_path / "test.bed").write_bytes(bed_data)

        return tmp_path / "test"

    def test_ldscore_subcommand(self, plink_files, tmp_path):
        """Test ldscore produces .l2.ldscore.gz file."""
        output_prefix = str(tmp_path / "ld")

        result = runner.invoke(
            app,
            [
                "ldscore",
                "--bfile", str(plink_files),
                "--out", output_prefix,
            ],
        )

        # Check exit code
        assert result.exit_code == 0, f"Command failed with: {result.output}"

        # Check output file exists
        output_file = Path(output_prefix + ".l2.ldscore.gz")
        assert output_file.exists(), f"Expected {output_file} to exist"

        # Verify it's a valid gzipped file with expected columns
        with gzip.open(output_file, "rt") as f:
            header = f.readline()
        assert "CHR" in header
        assert "SNP" in header
        assert "BP" in header
        assert "L2" in header


class TestH2Subcommand:
    """Test h2 subcommand."""

    @pytest.fixture
    def sumstats_file(self, tmp_path):
        """Create a munged sumstats file."""
        # Generate some realistic chi-squared values
        # Using Z-scores that give reasonable chi-squared
        content = """SNP\tA1\tA2\tN\tZ
rs1\tA\tG\t10000\t2.5
rs2\tC\tT\t10000\t-1.8
rs3\tG\tA\t10000\t0.5
rs4\tA\tC\t10000\t1.2
rs5\tG\tT\t10000\t-0.8
"""
        path = tmp_path / "trait.sumstats.gz"
        with gzip.open(path, "wt") as f:
            f.write(content)
        return path

    @pytest.fixture
    def ldscore_file(self, tmp_path):
        """Create an LD score file."""
        content = """CHR\tSNP\tBP\tL2
1\trs1\t1000\t50.0
1\trs2\t2000\t45.0
1\trs3\t3000\t55.0
1\trs4\t4000\t48.0
1\trs5\t5000\t52.0
"""
        path = tmp_path / "ref.l2.ldscore.gz"
        with gzip.open(path, "wt") as f:
            f.write(content)
        return path

    def test_h2_subcommand(self, sumstats_file, ldscore_file, tmp_path):
        """Test h2 outputs heritability estimate."""
        output_prefix = str(tmp_path / "h2_result")

        result = runner.invoke(
            app,
            [
                "h2",
                "--h2", str(sumstats_file),
                "--ref-ld", str(ldscore_file),
                "--out", output_prefix,
            ],
        )

        # Check exit code
        assert result.exit_code == 0, f"Command failed with: {result.output}"

        # Check that heritability estimate is in output
        assert "h2" in result.output.lower() or "heritability" in result.output.lower()

        # Check output file exists
        output_file = Path(output_prefix + ".h2.log")
        assert output_file.exists(), f"Expected {output_file} to exist"


class TestRGSubcommand:
    """Test rg subcommand."""

    @pytest.fixture
    def sumstats_files(self, tmp_path):
        """Create two munged sumstats files for genetic correlation."""
        # Trait 1
        content1 = """SNP\tA1\tA2\tN\tZ
rs1\tA\tG\t10000\t2.5
rs2\tC\tT\t10000\t-1.8
rs3\tG\tA\t10000\t0.5
rs4\tA\tC\t10000\t1.2
rs5\tG\tT\t10000\t-0.8
"""
        path1 = tmp_path / "trait1.sumstats.gz"
        with gzip.open(path1, "wt") as f:
            f.write(content1)

        # Trait 2 (correlated with trait 1)
        content2 = """SNP\tA1\tA2\tN\tZ
rs1\tA\tG\t8000\t2.0
rs2\tC\tT\t8000\t-1.5
rs3\tG\tA\t8000\t0.3
rs4\tA\tC\t8000\t1.0
rs5\tG\tT\t8000\t-0.6
"""
        path2 = tmp_path / "trait2.sumstats.gz"
        with gzip.open(path2, "wt") as f:
            f.write(content2)

        return path1, path2

    @pytest.fixture
    def ldscore_file(self, tmp_path):
        """Create an LD score file."""
        content = """CHR\tSNP\tBP\tL2
1\trs1\t1000\t50.0
1\trs2\t2000\t45.0
1\trs3\t3000\t55.0
1\trs4\t4000\t48.0
1\trs5\t5000\t52.0
"""
        path = tmp_path / "ref.l2.ldscore.gz"
        with gzip.open(path, "wt") as f:
            f.write(content)
        return path

    def test_rg_subcommand(self, sumstats_files, ldscore_file, tmp_path):
        """Test rg outputs genetic correlation."""
        path1, path2 = sumstats_files
        output_prefix = str(tmp_path / "rg_result")

        result = runner.invoke(
            app,
            [
                "rg",
                "--rg", f"{path1},{path2}",
                "--ref-ld", str(ldscore_file),
                "--out", output_prefix,
            ],
        )

        # Check exit code
        assert result.exit_code == 0, f"Command failed with: {result.output}"

        # Check that genetic correlation is in output
        assert "rg" in result.output.lower() or "genetic correlation" in result.output.lower()

        # Check output file exists
        output_file = Path(output_prefix + ".rg.log")
        assert output_file.exists(), f"Expected {output_file} to exist"


class TestInvalidInputError:
    """Test error handling for invalid inputs."""

    def test_invalid_input_error(self, tmp_path):
        """Test clear error message for invalid input file."""
        nonexistent_file = str(tmp_path / "nonexistent.txt")
        output_prefix = str(tmp_path / "output")

        result = runner.invoke(
            app,
            [
                "munge",
                "--sumstats", nonexistent_file,
                "--out", output_prefix,
            ],
        )

        # Should exit with error code
        assert result.exit_code != 0

        # Should show user-friendly error message (not raw traceback)
        output_lower = result.output.lower()
        assert "error" in output_lower or "not found" in output_lower
        # Should NOT have raw Python traceback
        assert "traceback" not in output_lower


class TestMissingArgsHelp:
    """Test help shown for missing arguments."""

    def test_missing_args_help(self):
        """Test help shown when required args are missing."""
        result = runner.invoke(app, ["munge"])

        # Should indicate missing required options
        output_lower = result.output.lower()
        assert "sumstats" in output_lower or "missing" in output_lower or "required" in output_lower

    def test_help_flag(self):
        """Test --help shows usage information."""
        result = runner.invoke(app, ["--help"])

        assert result.exit_code == 0
        output_lower = result.output.lower()
        assert "munge" in output_lower
        assert "ldscore" in output_lower
        assert "h2" in output_lower
        assert "rg" in output_lower

    def test_subcommand_help(self):
        """Test subcommand --help shows options."""
        result = runner.invoke(app, ["munge", "--help"])

        assert result.exit_code == 0
        output_lower = result.output.lower()
        assert "sumstats" in output_lower
        assert "out" in output_lower
