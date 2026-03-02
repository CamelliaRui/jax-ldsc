"""Plink BED/BIM/FAM file parsing for ldsc_jax.

This module provides functionality to read Plink binary genotype files
and convert them to normalized JAX arrays suitable for LD score calculations.

Plink BED format specification:
- First 3 bytes: magic number (0x6c, 0x1b, 0x01 for SNP-major mode)
- Remaining bytes: 2-bit encoded genotypes
- Encoding: 00 = hom ref (0), 01 = missing, 10 = het (1), 11 = hom alt (2)
- SNP-major: each SNP's genotypes are contiguous

BIM file (tab-separated): chr, rsid, cm, bp, allele1, allele2
FAM file (space/tab-separated): fid, iid, father, mother, sex, phenotype
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Union

import jax.numpy as jnp
import numpy as np
import polars as pl
from jaxtyping import Array


@dataclass
class PlinkData:
    """Container for Plink genotype data.

    Attributes:
        genotypes: (n_indiv, n_snps) normalized genotypes as JAX array.
            Normalization: x_norm = (x - 2*freq) / sqrt(2*freq*(1-freq))
        snp_ids: SNP identifiers from BIM file (rsid column).
        chr: Chromosome numbers as JAX array.
        bp: Base pair positions as JAX array.
        n_indiv: Number of individuals.
        n_snps: Number of SNPs.
    """

    genotypes: Array  # (n_indiv, n_snps) normalized genotypes
    snp_ids: list[str]  # SNP identifiers from BIM
    chr: Array  # chromosome numbers
    bp: Array  # base pair positions
    n_indiv: int
    n_snps: int


# BED magic number for SNP-major mode
_BED_MAGIC = bytes([0x6c, 0x1b, 0x01])

# Lookup table for 2-bit genotype decoding
# 00 -> 0 (hom ref)
# 01 -> NaN (missing)
# 10 -> 1 (het)
# 11 -> 2 (hom alt)
_GENOTYPE_DECODE = np.array([0.0, np.nan, 1.0, 2.0], dtype=np.float64)


def _read_bim(bim_path: Path) -> pl.DataFrame:
    """Read BIM file using Polars.

    BIM format (tab-separated):
    - Column 0: chromosome
    - Column 1: rsid (SNP identifier)
    - Column 2: genetic distance (cM)
    - Column 3: base pair position
    - Column 4: allele 1
    - Column 5: allele 2

    Args:
        bim_path: Path to .bim file.

    Returns:
        Polars DataFrame with BIM data.
    """
    return pl.read_csv(
        bim_path,
        separator="\t",
        has_header=False,
        new_columns=["chr", "rsid", "cm", "bp", "allele1", "allele2"],
    )


def _read_fam(fam_path: Path) -> pl.DataFrame:
    """Read FAM file using Polars.

    FAM format (space or tab-separated):
    - Column 0: family ID
    - Column 1: individual ID
    - Column 2: father ID
    - Column 3: mother ID
    - Column 4: sex (1=male, 2=female)
    - Column 5: phenotype

    Args:
        fam_path: Path to .fam file.

    Returns:
        Polars DataFrame with FAM data.
    """
    return pl.read_csv(
        fam_path,
        separator=" ",
        has_header=False,
        new_columns=["fid", "iid", "father", "mother", "sex", "phenotype"],
    )


def _decode_bed_byte(byte_val: int, n_geno: int) -> np.ndarray:
    """Decode a single BED byte into genotypes.

    Each byte contains up to 4 genotypes (2 bits each).
    Bits are read in order: bits 0-1, bits 2-3, bits 4-5, bits 6-7.

    Args:
        byte_val: Single byte value (0-255).
        n_geno: Number of genotypes to extract (1-4).

    Returns:
        Array of genotype values (0, 1, 2, or NaN for missing).
    """
    genotypes = np.empty(n_geno, dtype=np.float64)
    for i in range(n_geno):
        # Extract 2 bits for individual i
        code = (byte_val >> (2 * i)) & 0b11
        genotypes[i] = _GENOTYPE_DECODE[code]
    return genotypes


def _read_bed(bed_path: Path, n_indiv: int, n_snps: int) -> np.ndarray:
    """Read BED file and decode genotypes.

    BED format (SNP-major):
    - First 3 bytes: magic number
    - Each SNP occupies ceil(n_indiv/4) bytes
    - Genotypes for each SNP are stored contiguously

    Args:
        bed_path: Path to .bed file.
        n_indiv: Number of individuals (from FAM file).
        n_snps: Number of SNPs (from BIM file).

    Returns:
        Raw genotype matrix (n_indiv, n_snps) with 0, 1, 2, or NaN.

    Raises:
        ValueError: If magic number is invalid or file is malformed.
    """
    with open(bed_path, "rb") as f:
        # Read and verify magic number
        magic = f.read(3)
        if magic != _BED_MAGIC:
            raise ValueError(
                f"Invalid BED magic number. Expected {_BED_MAGIC!r}, got {magic!r}. "
                "Only SNP-major mode is supported."
            )

        # Calculate bytes per SNP (ceil division)
        bytes_per_snp = (n_indiv + 3) // 4

        # Read all genotype data
        geno_data = f.read()

    expected_bytes = bytes_per_snp * n_snps
    if len(geno_data) < expected_bytes:
        raise ValueError(
            f"BED file too short. Expected {expected_bytes} bytes, got {len(geno_data)}."
        )

    # Decode genotypes
    genotypes = np.empty((n_indiv, n_snps), dtype=np.float64)

    for snp_idx in range(n_snps):
        snp_start = snp_idx * bytes_per_snp
        indiv_idx = 0

        for byte_offset in range(bytes_per_snp):
            byte_val = geno_data[snp_start + byte_offset]
            n_geno = min(4, n_indiv - indiv_idx)
            decoded = _decode_bed_byte(byte_val, n_geno)
            genotypes[indiv_idx : indiv_idx + n_geno, snp_idx] = decoded
            indiv_idx += n_geno

    return genotypes


def _normalize_genotypes(genotypes: np.ndarray) -> np.ndarray:
    """Normalize genotypes using allele frequency standardization.

    Normalization formula:
        x_norm = (x - 2*freq) / sqrt(2*freq*(1-freq))

    where freq is the allele frequency estimated as mean(x) / 2.

    Missing values (NaN) are imputed with the mean (2*freq) before normalization,
    resulting in normalized value of 0 for missing genotypes.

    Args:
        genotypes: Raw genotype matrix (n_indiv, n_snps) with 0, 1, 2, or NaN.

    Returns:
        Normalized genotype matrix (n_indiv, n_snps).
    """
    n_indiv, n_snps = genotypes.shape
    normalized = np.empty_like(genotypes)

    for snp_idx in range(n_snps):
        col = genotypes[:, snp_idx]

        # Calculate allele frequency, ignoring NaN
        valid_mask = ~np.isnan(col)
        if np.sum(valid_mask) == 0:
            # All missing - set to 0
            normalized[:, snp_idx] = 0.0
            continue

        mean_geno = np.nanmean(col)
        freq = mean_geno / 2.0

        # Handle edge cases (freq = 0 or 1)
        if freq <= 0 or freq >= 1:
            normalized[:, snp_idx] = 0.0
            continue

        # Variance and standard deviation
        var = 2.0 * freq * (1.0 - freq)
        sd = np.sqrt(var)

        # Impute missing with mean and normalize
        col_imputed = np.where(np.isnan(col), mean_geno, col)
        normalized[:, snp_idx] = (col_imputed - mean_geno) / sd

    return normalized


def read_plink(bed_path: Union[str, Path]) -> PlinkData:
    """Read Plink BED/BIM/FAM files and return normalized genotypes.

    Expects .bed, .bim, .fam files with the same prefix.
    Normalizes genotypes using: x_norm = (x - 2*freq) / sqrt(2*freq*(1-freq))

    Args:
        bed_path: Path to BED file or prefix (without extension).
            If the path ends with .bed, the prefix is extracted.
            Otherwise, the path is treated as the prefix.

    Returns:
        PlinkData with normalized genotypes as JAX array.

    Raises:
        FileNotFoundError: If any of the BED/BIM/FAM files are missing.
        ValueError: If BED magic number is invalid.

    Example:
        >>> data = read_plink("/path/to/genotypes")  # or "genotypes.bed"
        >>> print(data.genotypes.shape)  # (n_indiv, n_snps)
        >>> print(data.snp_ids[:5])  # First 5 SNP IDs
    """
    # Handle path
    bed_path = Path(bed_path)
    if bed_path.suffix == ".bed":
        prefix = bed_path.with_suffix("")
    else:
        prefix = bed_path

    # Define file paths
    bed_file = prefix.with_suffix(".bed")
    bim_file = prefix.with_suffix(".bim")
    fam_file = prefix.with_suffix(".fam")

    # Check files exist
    for path, name in [(bed_file, "BED"), (bim_file, "BIM"), (fam_file, "FAM")]:
        if not path.exists():
            raise FileNotFoundError(f"{name} file not found: {path}")

    # Read metadata with Polars
    bim_df = _read_bim(bim_file)
    fam_df = _read_fam(fam_file)

    n_snps = len(bim_df)
    n_indiv = len(fam_df)

    # Read and decode BED file
    raw_genotypes = _read_bed(bed_file, n_indiv, n_snps)

    # Normalize genotypes
    normalized = _normalize_genotypes(raw_genotypes)

    # Convert to JAX arrays at the boundary
    return PlinkData(
        genotypes=jnp.array(normalized),
        snp_ids=bim_df["rsid"].to_list(),
        chr=jnp.array(bim_df["chr"].to_numpy()),
        bp=jnp.array(bim_df["bp"].to_numpy()),
        n_indiv=n_indiv,
        n_snps=n_snps,
    )
