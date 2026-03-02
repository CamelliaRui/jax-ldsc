"""LDSC sumstats file parsing for ldsc_jax.

This module provides functionality to read LDSC summary statistics files
in .sumstats.gz or .sumstats format and return standardized Polars DataFrames.

LDSC sumstats format specification:
- Tab-separated values (TSV)
- Required columns: SNP, A1, A2, N, Z (or BETA/SE to compute Z)
- Optional: can be gzipped (.sumstats.gz)
"""

from pathlib import Path
from typing import Union

import polars as pl


# Standard column names (uppercase)
_REQUIRED_COLS = {"SNP", "A1", "A2", "N"}
_Z_COL = "Z"
_BETA_COL = "BETA"
_SE_COL = "SE"


def _normalize_column_names(df: pl.DataFrame) -> pl.DataFrame:
    """Normalize column names to uppercase for case-insensitive matching.

    Args:
        df: Input DataFrame with potentially mixed-case column names.

    Returns:
        DataFrame with all column names uppercased.
    """
    return df.rename({col: col.upper() for col in df.columns})


def _has_column(df: pl.DataFrame, col_name: str) -> bool:
    """Check if DataFrame has column (case-insensitive).

    Args:
        df: DataFrame with normalized (uppercase) column names.
        col_name: Column name to check (will be uppercased).

    Returns:
        True if column exists.
    """
    return col_name.upper() in df.columns


def _validate_required_columns(df: pl.DataFrame) -> None:
    """Validate that required columns are present.

    Args:
        df: DataFrame with normalized column names.

    Raises:
        ValueError: If required columns are missing.
    """
    missing = _REQUIRED_COLS - set(df.columns)
    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}. "
            f"Available columns: {df.columns}"
        )

    # Check for Z or BETA/SE
    has_z = _Z_COL in df.columns
    has_beta = _BETA_COL in df.columns
    has_se = _SE_COL in df.columns

    if not has_z and not (has_beta and has_se):
        raise ValueError(
            "Missing Z column and cannot compute Z from BETA/SE. "
            f"Need either Z column or both BETA and SE columns. "
            f"Available columns: {df.columns}"
        )


def _compute_z_from_beta_se(df: pl.DataFrame) -> pl.DataFrame:
    """Compute Z-score from BETA and SE if Z is not present.

    Z = BETA / SE

    Args:
        df: DataFrame with normalized column names.

    Returns:
        DataFrame with Z column added (or unchanged if Z already exists).
    """
    if _Z_COL in df.columns:
        # Z already exists, no computation needed
        return df

    if _BETA_COL in df.columns and _SE_COL in df.columns:
        # Compute Z = BETA / SE
        return df.with_columns(
            (pl.col(_BETA_COL) / pl.col(_SE_COL)).alias(_Z_COL)
        )

    # This shouldn't be reached if validation passed
    raise ValueError("Cannot compute Z: neither Z nor BETA/SE columns found")


def read_sumstats(path: Union[str, Path]) -> pl.DataFrame:
    """Read LDSC sumstats file (.sumstats.gz or .sumstats).

    Validates required columns: SNP, A1, A2, N, Z
    If Z is missing but BETA and SE are present, computes Z = BETA / SE

    Args:
        path: Path to sumstats file (can be gzipped).

    Returns:
        Polars DataFrame with standardized columns:
        - SNP: rs identifier
        - A1: effect allele
        - A2: other allele
        - N: sample size
        - Z: Z-score (computed from BETA/SE if not present)
        - Any additional columns from the file

    Raises:
        FileNotFoundError: If file does not exist.
        ValueError: If required columns are missing.

    Example:
        >>> df = read_sumstats("/path/to/gwas.sumstats.gz")
        >>> print(df.columns)  # ['SNP', 'A1', 'A2', 'N', 'Z', ...]
        >>> print(df["Z"].to_numpy())  # Z-scores
    """
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Sumstats file not found: {path}")

    # Polars handles gzipped files automatically based on extension
    df = pl.read_csv(
        path,
        separator="\t",
        has_header=True,
    )

    # Normalize column names to uppercase
    df = _normalize_column_names(df)

    # Validate required columns
    _validate_required_columns(df)

    # Compute Z from BETA/SE if needed
    df = _compute_z_from_beta_se(df)

    return df
