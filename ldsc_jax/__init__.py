"""ldsc_jax: JAX-based implementation of LD Score Regression.

This package provides a modern, JAX-based implementation of LD Score Regression
for estimating genetic correlations and heritability from GWAS summary statistics.

Subpackages:
    core: Core numerical routines and data structures
    ingress: Data loading and format conversion
    munge: Summary statistics munging and QC
    sim: Simulation utilities for testing
    cli: Command-line interface
"""

# Enable float64 support in JAX (required for numerical precision in LDSC)
# This must be set before any JAX operations
import jax

jax.config.update("jax_enable_x64", True)

__version__ = "0.1.0"
