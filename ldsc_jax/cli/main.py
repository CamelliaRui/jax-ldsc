"""Command-line interface for ldsc_jax.

This module provides the CLI entry point for ldsc_jax operations including:
- munge: Munge summary statistics into LDSC format
- ldscore: Compute LD scores from genotype data
- h2: Estimate SNP heritability from summary statistics
- rg: Estimate genetic correlation between traits
"""

from __future__ import annotations

import gzip
import sys
from io import StringIO
from pathlib import Path
from typing import Optional

import jax.numpy as jnp
import polars as pl
import typer

from ldsc_jax.munge import munge_sumstats
from ldsc_jax.ingress.plink import read_plink
from ldsc_jax.ingress.sumstats import read_sumstats
from ldsc_jax.ingress.ldscore import read_ldscore
from ldsc_jax.core.ldscore import compute_ld_scores
from ldsc_jax.core.regression import estimate_h2, estimate_rg
from ldsc_jax.core.weights import hsq_weights


app = typer.Typer(
    name="ldsc-jax",
    help="LD Score Regression in JAX",
    add_completion=False,
)


def _error_exit(message: str) -> None:
    """Print error message and exit with code 1."""
    typer.secho(f"Error: {message}", fg=typer.colors.RED, err=True)
    raise typer.Exit(code=1)


@app.command()
def munge(
    sumstats: str = typer.Option(..., "--sumstats", help="Input summary statistics file"),
    out: str = typer.Option(..., "--out", help="Output file prefix"),
    merge_alleles: Optional[str] = typer.Option(
        None, "--merge-alleles", help="Reference panel for allele alignment"
    ),
    n: Optional[int] = typer.Option(None, "--n", help="Fixed sample size"),
    snp: str = typer.Option("SNP", "--snp", help="SNP column name"),
    a1: str = typer.Option("A1", "--a1", help="Effect allele column"),
    a2: str = typer.Option("A2", "--a2", help="Other allele column"),
    n_col: str = typer.Option("N", "--n-col", help="Sample size column name"),
    z_col: Optional[str] = typer.Option(None, "--z-col", help="Z-score column name"),
    beta_col: Optional[str] = typer.Option(None, "--beta-col", help="Beta/effect column name"),
    se_col: Optional[str] = typer.Option(None, "--se-col", help="Standard error column name"),
    p_col: Optional[str] = typer.Option(None, "--p-col", help="P-value column name"),
    or_col: Optional[str] = typer.Option(None, "--or-col", help="Odds ratio column name"),
    info_col: Optional[str] = typer.Option(None, "--info-col", help="INFO score column name"),
    maf_col: Optional[str] = typer.Option(None, "--maf-col", help="MAF column name"),
) -> None:
    """Munge summary statistics into LDSC format."""
    try:
        # Check input file exists
        input_path = Path(sumstats)
        if not input_path.exists():
            _error_exit(f"Input file not found: {sumstats}")

        # Load reference alleles if provided
        ref_alleles = None
        if merge_alleles is not None:
            merge_path = Path(merge_alleles)
            if not merge_path.exists():
                _error_exit(f"Reference alleles file not found: {merge_alleles}")
            ref_alleles = pl.read_csv(merge_path, separator="\t")

        # Build output path
        output_path = Path(f"{out}.sumstats.gz")

        # Run munging
        result = munge_sumstats(
            input_path,
            output_path,
            snp_col=snp,
            a1_col=a1,
            a2_col=a2,
            n_col=n_col if n is None else None,
            n_value=n,
            z_col=z_col,
            beta_col=beta_col,
            se_col=se_col,
            p_col=p_col,
            or_col=or_col,
            info_col=info_col,
            maf_col=maf_col,
            merge_alleles=ref_alleles,
        )

        typer.echo(f"Munged {len(result)} SNPs")
        typer.echo(f"Output written to: {output_path}")

    except FileNotFoundError as e:
        _error_exit(str(e))
    except ValueError as e:
        _error_exit(str(e))
    except Exception as e:
        _error_exit(f"Unexpected error: {e}")


@app.command()
def ldscore(
    bfile: str = typer.Option(..., "--bfile", help="Plink file prefix"),
    out: str = typer.Option(..., "--out", help="Output file prefix"),
    ld_wind_kb: int = typer.Option(1000, "--ld-wind-kb", help="LD window in kb"),
) -> None:
    """Compute LD scores from genotype data."""
    try:
        # Check plink files exist
        bed_path = Path(f"{bfile}.bed")
        bim_path = Path(f"{bfile}.bim")
        fam_path = Path(f"{bfile}.fam")

        if not bed_path.exists():
            _error_exit(f"BED file not found: {bed_path}")
        if not bim_path.exists():
            _error_exit(f"BIM file not found: {bim_path}")
        if not fam_path.exists():
            _error_exit(f"FAM file not found: {fam_path}")

        # Read plink data
        plink_data = read_plink(bfile)

        # Compute block_left indices based on LD window
        # Each SNP j gets block_left[j] = leftmost SNP within ld_wind_kb
        bp = plink_data.bp
        n_snps = plink_data.n_snps

        # Convert kb to bp
        window_bp = ld_wind_kb * 1000

        # Compute block_left for each SNP
        block_left = jnp.zeros(n_snps, dtype=jnp.int32)
        for j in range(n_snps):
            # Find leftmost SNP within window
            left = j
            while left > 0 and bp[j] - bp[left - 1] <= window_bp:
                left -= 1
            block_left = block_left.at[j].set(left)

        # Compute LD scores
        ld_scores = compute_ld_scores(
            plink_data.genotypes,
            block_left,
            chunk_size=50,
        )

        # Create output DataFrame
        output_df = pl.DataFrame({
            "CHR": plink_data.chr.tolist(),
            "SNP": plink_data.snp_ids,
            "BP": plink_data.bp.tolist(),
            "L2": ld_scores.tolist(),
        })

        # Write output
        output_path = Path(f"{out}.l2.ldscore.gz")
        buffer = StringIO()
        output_df.write_csv(buffer, separator="\t")
        with gzip.open(output_path, "wt") as f:
            f.write(buffer.getvalue())

        typer.echo(f"Computed LD scores for {n_snps} SNPs")
        typer.echo(f"Output written to: {output_path}")

    except FileNotFoundError as e:
        _error_exit(str(e))
    except ValueError as e:
        _error_exit(str(e))
    except Exception as e:
        _error_exit(f"Unexpected error: {e}")


@app.command()
def h2(
    h2_file: str = typer.Option(..., "--h2", help="Summary statistics file"),
    ref_ld: str = typer.Option(..., "--ref-ld", help="Reference LD scores"),
    w_ld: Optional[str] = typer.Option(None, "--w-ld", help="Regression weight LD scores"),
    out: Optional[str] = typer.Option(None, "--out", help="Output file prefix"),
    n_blocks: int = typer.Option(200, "--n-blocks", help="Number of jackknife blocks"),
) -> None:
    """Estimate SNP heritability from summary statistics."""
    try:
        # Check input files exist
        sumstats_path = Path(h2_file)
        if not sumstats_path.exists():
            _error_exit(f"Summary statistics file not found: {h2_file}")

        ref_ld_path = Path(ref_ld)
        if not ref_ld_path.exists():
            _error_exit(f"Reference LD score file not found: {ref_ld}")

        # Read summary statistics
        sumstats_df = read_sumstats(sumstats_path)

        # Read LD scores
        ldscore_df = read_ldscore(ref_ld_path)

        # Merge on SNP
        merged = sumstats_df.join(ldscore_df, on="SNP", how="inner")

        if len(merged) == 0:
            _error_exit("No overlapping SNPs between sumstats and LD scores")

        # Extract arrays
        z = jnp.array(merged["Z"].to_numpy()).reshape(-1, 1)
        chisq = z ** 2
        n = jnp.array(merged["N"].to_numpy()).reshape(-1, 1)

        # Get LD score columns (L2 or L2_*)
        l2_cols = [c for c in merged.columns if c == "L2" or c.startswith("L2_")]
        ld_scores = jnp.array(merged.select(l2_cols).to_numpy())
        if ld_scores.ndim == 1:
            ld_scores = ld_scores.reshape(-1, 1)

        n_snps, n_annot = ld_scores.shape
        m_annot = jnp.array([[n_snps] * n_annot])

        # Compute weights
        weights = hsq_weights(ld_scores, n, m_annot)

        # Adjust n_blocks if needed
        actual_n_blocks = min(n_blocks, n_snps)
        if actual_n_blocks < 2:
            actual_n_blocks = 2

        # Run h2 estimation
        result = estimate_h2(
            chisq=chisq,
            ld_scores=ld_scores,
            weights=weights,
            sample_sizes=n,
            m_annot=m_annot,
            n_blocks=actual_n_blocks,
        )

        # Format output
        output_lines = [
            "Heritability Analysis",
            "=" * 40,
            f"SNPs analyzed: {n_snps}",
            f"h2: {result.h2:.4f} (SE: {result.h2_se:.4f})",
            f"Intercept: {result.intercept:.4f} (SE: {result.intercept_se:.4f})",
            f"Lambda GC: {result.lambda_gc:.4f}",
            f"Mean Chi-squared: {result.mean_chisq:.4f}",
            "",
        ]

        output_text = "\n".join(output_lines)
        typer.echo(output_text)

        # Write to file if output prefix provided
        if out is not None:
            output_path = Path(f"{out}.h2.log")
            output_path.write_text(output_text)
            typer.echo(f"Results written to: {output_path}")

    except FileNotFoundError as e:
        _error_exit(str(e))
    except ValueError as e:
        _error_exit(str(e))
    except Exception as e:
        _error_exit(f"Unexpected error: {e}")


@app.command()
def rg(
    rg_files: str = typer.Option(..., "--rg", help="Comma-separated sumstats files"),
    ref_ld: str = typer.Option(..., "--ref-ld", help="Reference LD scores"),
    w_ld: Optional[str] = typer.Option(None, "--w-ld", help="Regression weight LD scores"),
    out: Optional[str] = typer.Option(None, "--out", help="Output file prefix"),
) -> None:
    """Estimate genetic correlation between traits."""
    try:
        # Parse sumstats files
        sumstats_paths = [p.strip() for p in rg_files.split(",")]
        if len(sumstats_paths) != 2:
            _error_exit("--rg requires exactly 2 comma-separated sumstats files")

        # Check files exist
        for path_str in sumstats_paths:
            if not Path(path_str).exists():
                _error_exit(f"Summary statistics file not found: {path_str}")

        ref_ld_path = Path(ref_ld)
        if not ref_ld_path.exists():
            _error_exit(f"Reference LD score file not found: {ref_ld}")

        # Read summary statistics
        sumstats1 = read_sumstats(sumstats_paths[0])
        sumstats2 = read_sumstats(sumstats_paths[1])

        # Read LD scores
        ldscore_df = read_ldscore(ref_ld_path)

        # Merge all three on SNP
        merged = (
            sumstats1.select(["SNP", "Z", "N"])
            .rename({"Z": "Z1", "N": "N1"})
            .join(
                sumstats2.select(["SNP", "Z", "N"]).rename({"Z": "Z2", "N": "N2"}),
                on="SNP",
                how="inner",
            )
            .join(ldscore_df, on="SNP", how="inner")
        )

        if len(merged) == 0:
            _error_exit("No overlapping SNPs between sumstats files and LD scores")

        # Extract arrays
        z1 = jnp.array(merged["Z1"].to_numpy()).reshape(-1, 1)
        z2 = jnp.array(merged["Z2"].to_numpy()).reshape(-1, 1)
        n1 = jnp.array(merged["N1"].to_numpy()).reshape(-1, 1)
        n2 = jnp.array(merged["N2"].to_numpy()).reshape(-1, 1)

        # Get LD score columns
        l2_cols = [c for c in merged.columns if c == "L2" or c.startswith("L2_")]
        ld_scores = jnp.array(merged.select(l2_cols).to_numpy())
        if ld_scores.ndim == 1:
            ld_scores = ld_scores.reshape(-1, 1)

        n_snps, n_annot = ld_scores.shape
        m_annot = jnp.array([[n_snps] * n_annot])

        # Adjust n_blocks if needed
        n_blocks = min(200, n_snps)
        if n_blocks < 2:
            n_blocks = 2

        # Run rg estimation
        result = estimate_rg(
            z1=z1,
            z2=z2,
            ld_scores=ld_scores,
            n1=n1,
            n2=n2,
            m_annot=m_annot,
            n_blocks=n_blocks,
        )

        # Format output
        output_lines = [
            "Genetic Correlation Analysis",
            "=" * 40,
            f"SNPs analyzed: {n_snps}",
            "",
            "Trait 1:",
            f"  h2: {result.hsq1.h2:.4f} (SE: {result.hsq1.h2_se:.4f})",
            "",
            "Trait 2:",
            f"  h2: {result.hsq2.h2:.4f} (SE: {result.hsq2.h2_se:.4f})",
            "",
            "Genetic Correlation:",
            f"  rg: {result.rg:.4f} (SE: {result.rg_se:.4f})",
            f"  z: {result.z:.4f}",
            f"  p: {result.p:.4e}",
            "",
        ]

        output_text = "\n".join(output_lines)
        typer.echo(output_text)

        # Write to file if output prefix provided
        if out is not None:
            output_path = Path(f"{out}.rg.log")
            output_path.write_text(output_text)
            typer.echo(f"Results written to: {output_path}")

    except FileNotFoundError as e:
        _error_exit(str(e))
    except ValueError as e:
        _error_exit(str(e))
    except Exception as e:
        _error_exit(f"Unexpected error: {e}")


@app.callback()
def main() -> None:
    """ldsc-jax: JAX-based implementation of LD Score Regression."""
    pass


if __name__ == "__main__":
    app()
