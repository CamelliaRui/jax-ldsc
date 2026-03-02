"""GWAS summary statistics munging pipeline for ldsc_jax.

This module provides functionality to preprocess raw GWAS summary statistics
into the standardized LDSC format (.sumstats.gz).

The munging pipeline:
1. Reads input file (various formats)
2. Maps column names to standard format (SNP, A1, A2, N, Z)
3. Filters SNPs (removes ambiguous alleles, low MAF, low INFO)
4. Computes Z-scores from BETA/SE, OR, or P-values
5. Applies allele alignment to reference panel
6. Outputs standardized .sumstats.gz format

Reference: LDSC munge_sumstats.py
"""

from pathlib import Path
from typing import Union

import numpy as np
import polars as pl
from scipy import stats as scipy_stats


# Ambiguous allele pairs (strand ambiguous)
_AMBIGUOUS_PAIRS = {
    frozenset({"A", "T"}),
    frozenset({"T", "A"}),
    frozenset({"C", "G"}),
    frozenset({"G", "C"}),
}


def _is_ambiguous(a1: str, a2: str) -> bool:
    """Check if allele pair is strand ambiguous.

    Ambiguous pairs are A/T, T/A, C/G, G/C which cannot be
    unambiguously aligned across strands.

    Args:
        a1: Effect allele.
        a2: Other allele.

    Returns:
        True if the allele pair is ambiguous.
    """
    return frozenset({a1.upper(), a2.upper()}) in _AMBIGUOUS_PAIRS


def _compute_z_from_beta_se(beta: pl.Series, se: pl.Series) -> pl.Series:
    """Compute Z-score from BETA and SE.

    Z = BETA / SE

    Args:
        beta: Effect size estimates.
        se: Standard errors.

    Returns:
        Z-scores.
    """
    return beta / se


def _compute_z_from_or_se(odds_ratio: pl.Series, se: pl.Series) -> pl.Series:
    """Compute Z-score from odds ratio and SE.

    Z = log(OR) / SE

    Args:
        odds_ratio: Odds ratios.
        se: Standard errors (on log scale).

    Returns:
        Z-scores.
    """
    return odds_ratio.log() / se


def _compute_z_from_p_and_sign(
    p_values: pl.Series, sign_col: pl.Series
) -> pl.Series:
    """Compute Z-score from P-values with direction from sign column.

    Z = sign(BETA) * norm.isf(p/2)

    Args:
        p_values: Two-sided P-values.
        sign_col: Column to determine sign (typically BETA).

    Returns:
        Z-scores.
    """
    # Get signs from the sign column
    signs = sign_col.sign()

    # Compute |Z| from P using inverse survival function
    # norm.isf(p/2) gives the Z-score for a two-sided test
    p_np = p_values.to_numpy()
    z_abs = scipy_stats.norm.isf(p_np / 2)

    # Apply signs
    z_scores = signs.to_numpy() * z_abs

    return pl.Series("Z", z_scores)


def munge_sumstats(
    input_path: Union[str, Path],
    output_path: Union[str, Path],
    *,
    snp_col: str = "SNP",
    a1_col: str = "A1",
    a2_col: str = "A2",
    n_col: Union[str, None] = "N",
    n_value: Union[int, None] = None,
    z_col: Union[str, None] = None,
    beta_col: Union[str, None] = None,
    se_col: Union[str, None] = None,
    or_col: Union[str, None] = None,
    p_col: Union[str, None] = None,
    info_col: Union[str, None] = None,
    info_min: float = 0.9,
    maf_col: Union[str, None] = None,
    maf_min: float = 0.01,
    merge_alleles: Union[pl.DataFrame, None] = None,
) -> pl.DataFrame:
    """Munge GWAS summary statistics into LDSC format.

    Steps:
    1. Read input file
    2. Rename columns to standard names
    3. Compute Z from BETA/SE, OR, or P
    4. Filter by INFO and MAF if columns present
    5. Remove ambiguous SNPs (A/T or C/G)
    6. Align to reference alleles if provided
    7. Write output to .sumstats.gz

    Args:
        input_path: Raw GWAS summary statistics file.
        output_path: Output path for munged file.
        snp_col: Column name for SNP identifiers.
        a1_col: Column name for effect allele.
        a2_col: Column name for other allele.
        n_col: Column name for sample size (None if using n_value).
        n_value: Fixed sample size if n_col not present.
        z_col: Column name for Z-scores (if present).
        beta_col: Column name for effect sizes.
        se_col: Column name for standard errors.
        or_col: Column name for odds ratios.
        p_col: Column name for P-values.
        info_col: Column name for imputation INFO scores.
        info_min: Minimum INFO score (default 0.9).
        maf_col: Column name for minor allele frequency.
        maf_min: Minimum MAF (default 0.01).
        merge_alleles: Reference alleles DataFrame for alignment.
            Must have columns: SNP, A1, A2.

    Returns:
        Munged DataFrame with columns: SNP, A1, A2, N, Z.
        Also written to output_path as .sumstats.gz.

    Raises:
        FileNotFoundError: If input file does not exist.
        ValueError: If required columns are missing or Z cannot be computed.
    """
    input_path = Path(input_path)
    output_path = Path(output_path)

    # Step 1: Read input file
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    df = pl.read_csv(input_path, separator="\t", null_values=["NA", "na", ".", ""])

    # Step 2: Rename columns to standard names
    rename_map = {
        snp_col: "SNP",
        a1_col: "A1",
        a2_col: "A2",
    }

    # Only add n_col to rename map if it exists
    if n_col is not None and n_col in df.columns:
        rename_map[n_col] = "N"

    # Apply renames for columns that exist
    existing_renames = {k: v for k, v in rename_map.items() if k in df.columns}
    df = df.rename(existing_renames)

    # Validate required columns
    required = {"SNP", "A1", "A2"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}. "
            f"Available columns: {df.columns}"
        )

    # Handle N column
    if "N" not in df.columns:
        if n_value is not None:
            df = df.with_columns(pl.lit(n_value).alias("N"))
        else:
            raise ValueError(
                "Sample size not available. Provide either n_col or n_value."
            )

    # Step 3: Compute Z-scores
    if z_col is not None and z_col in df.columns:
        # Use existing Z column
        df = df.rename({z_col: "Z"})
    elif or_col is not None and or_col in df.columns and se_col is not None:
        # Compute Z from OR and SE: Z = log(OR) / SE
        df = df.with_columns(
            _compute_z_from_or_se(df[or_col], df[se_col]).alias("Z")
        )
    elif p_col is not None and p_col in df.columns and beta_col is not None:
        # Compute Z from P-value with sign from BETA
        z_series = _compute_z_from_p_and_sign(df[p_col], df[beta_col])
        df = df.with_columns(z_series)
    elif beta_col is not None and se_col is not None:
        # Compute Z from BETA and SE
        beta_series = df[beta_col] if beta_col in df.columns else df["BETA"]
        se_series = df[se_col] if se_col in df.columns else df["SE"]
        df = df.with_columns(
            _compute_z_from_beta_se(beta_series, se_series).alias("Z")
        )
    else:
        raise ValueError(
            "Cannot compute Z-scores. Provide one of: "
            "z_col, beta_col+se_col, or_col+se_col, or p_col+beta_col"
        )

    # Step 4: Filter by INFO score if column present
    if info_col is not None and info_col in df.columns:
        df = df.filter(pl.col(info_col) >= info_min)

    # Filter by MAF if column present
    if maf_col is not None and maf_col in df.columns:
        df = df.filter(pl.col(maf_col) >= maf_min)

    # Filter out rows with null Z values (from NA in input)
    df = df.filter(pl.col("Z").is_not_null())

    # Step 5: Remove ambiguous SNPs (A/T or C/G)
    # Create mask for non-ambiguous alleles
    a1_upper = df["A1"].str.to_uppercase()
    a2_upper = df["A2"].str.to_uppercase()

    # Check if pair is ambiguous: (A/T, T/A) or (C/G, G/C)
    is_at = ((a1_upper == "A") & (a2_upper == "T")) | (
        (a1_upper == "T") & (a2_upper == "A")
    )
    is_cg = ((a1_upper == "C") & (a2_upper == "G")) | (
        (a1_upper == "G") & (a2_upper == "C")
    )
    is_ambiguous = is_at | is_cg

    df = df.filter(~is_ambiguous)

    # Step 6: Align to reference alleles if provided
    if merge_alleles is not None:
        # Ensure reference has required columns
        ref_cols = {"SNP", "A1", "A2"}
        if not ref_cols.issubset(set(merge_alleles.columns)):
            raise ValueError(
                f"merge_alleles must have columns: {ref_cols}. "
                f"Found: {merge_alleles.columns}"
            )

        # Rename reference alleles to avoid collision
        ref = merge_alleles.select([
            pl.col("SNP"),
            pl.col("A1").alias("REF_A1"),
            pl.col("A2").alias("REF_A2"),
        ])

        # Join with reference (inner join filters to SNPs in reference)
        df = df.join(ref, on="SNP", how="inner")

        # Check if alleles need flipping
        # Case 1: GWAS A1 matches REF A1 -> no flip
        # Case 2: GWAS A1 matches REF A2 -> flip Z and swap alleles
        gwas_a1_upper = df["A1"].str.to_uppercase()
        ref_a1_upper = df["REF_A1"].str.to_uppercase()
        ref_a2_upper = df["REF_A2"].str.to_uppercase()

        # Determine flip condition
        needs_flip = gwas_a1_upper == ref_a2_upper

        # Apply flip: negate Z where needed
        df = df.with_columns([
            pl.when(needs_flip).then(-pl.col("Z")).otherwise(pl.col("Z")).alias("Z"),
            pl.col("REF_A1").alias("A1"),
            pl.col("REF_A2").alias("A2"),
        ])

        # Remove temporary reference columns
        df = df.drop(["REF_A1", "REF_A2"])

    # Step 7: Select final columns and write output
    output_cols = ["SNP", "A1", "A2", "N", "Z"]
    df = df.select(output_cols)

    # Ensure N is integer type for clean output
    df = df.with_columns(pl.col("N").cast(pl.Int64))

    # Write to gzipped TSV
    # Use gzip compression for .gz files
    output_str = str(output_path)
    if output_str.endswith(".gz"):
        import gzip
        from io import StringIO

        # Write to string buffer first, then gzip
        buffer = StringIO()
        df.write_csv(buffer, separator="\t")
        with gzip.open(output_path, "wt") as f:
            f.write(buffer.getvalue())
    else:
        df.write_csv(output_path, separator="\t")

    return df
