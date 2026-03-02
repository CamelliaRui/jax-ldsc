"""Core numerical routines and data structures for ldsc_jax."""

from ldsc_jax.core.types import (
    GencovResult,
    HsqResult,
    IRWLSResult,
    JackknifeResult,
    RGResult,
)
from ldsc_jax.core.stats import chi2_sf, norm_isf
from ldsc_jax.core.jackknife import block_jackknife, ratio_jackknife
from ldsc_jax.core.irwls import irwls
from ldsc_jax.core.weights import hsq_weights, gencov_weights
from ldsc_jax.core.regression import estimate_h2, estimate_gencov, estimate_rg
from ldsc_jax.core.ldscore import compute_ld_scores

__all__ = [
    "GencovResult",
    "HsqResult",
    "IRWLSResult",
    "JackknifeResult",
    "RGResult",
    "chi2_sf",
    "norm_isf",
    "block_jackknife",
    "ratio_jackknife",
    "irwls",
    "hsq_weights",
    "gencov_weights",
    "estimate_h2",
    "estimate_gencov",
    "estimate_rg",
    "compute_ld_scores",
]
