"""LDSC LD score file parsing for ldsc_jax.

This module provides functionality to read LDSC LD score files
in .l2.ldscore.gz or .l2.ldscore format and return Polars DataFrames.

LDSC ldscore format specification:
- Tab-separated values (TSV)
- Required columns: CHR, SNP, BP
- LD score columns: L2 (single annotation) or L2_0, L2_1, ... (multiple annotations)
- Optional: can be gzipped (.l2.ldscore.gz)
"""

from pathlib import Path
from typing import Union

import polars as pl


# Required base columns
_REQUIRED_BASE_COLS = {"CHR", "SNP", "BP"}


def _normalize_column_names(df: pl.DataFrame) -> pl.DataFrame:
    """Normalize column names to uppercase for case-insensitive matching.

    Args:
        df: Input DataFrame with potentially mixed-case column names.

    Returns:
        DataFrame with all column names uppercased.
    """
    return df.rename({col: col.upper() for col in df.columns})


def _has_l2_columns(df: pl.DataFrame) -> bool:
    """Check if DataFrame has L2 or L2_* columns.

    Args:
        df: DataFrame with normalized (uppercase) column names.

    Returns:
        True if L2 or any L2_* column exists.
    """
    for col in df.columns:
        if col == "L2" or col.startswith("L2_"):
            return True
    return False


def _validate_required_columns(df: pl.DataFrame) -> None:
    """Validate that required columns are present.

    Args:
        df: DataFrame with normalized column names.

    Raises:
        ValueError: If required columns are missing.
    """
    # Check base columns
    missing_base = _REQUIRED_BASE_COLS - set(df.columns)
    if missing_base:
        raise ValueError(
            f"Missing required columns: {sorted(missing_base)}. "
            f"Available columns: {df.columns}"
        )

    # Check for L2 or L2_* columns
    if not _has_l2_columns(df):
        raise ValueError(
            "Missing L2 score columns. Expected 'L2' column for single annotation "
            "or 'L2_0', 'L2_1', ... columns for multiple annotations. "
            f"Available columns: {df.columns}"
        )


def read_ldscore(path: Union[str, Path]) -> pl.DataFrame:
    """Read LDSC LD score file (.l2.ldscore.gz or .l2.ldscore).

    Args:
        path: Path to ldscore file (can be gzipped).

    Returns:
        Polars DataFrame with CHR, SNP, BP, and L2 (or L2_*) columns.
        Column names are normalized to uppercase.

    Raises:
        FileNotFoundError: If file does not exist.
        ValueError: If required columns (CHR, SNP, BP, L2/L2_*) are missing.

    Example:
        >>> df = read_ldscore("/path/to/scores.l2.ldscore.gz")
        >>> print(df.columns)  # ['CHR', 'SNP', 'BP', 'L2'] or ['CHR', 'SNP', 'BP', 'L2_0', 'L2_1', ...]
        >>> print(df["L2"].to_numpy())  # LD scores for single annotation
    """
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"LD score file not found: {path}")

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

    return df
