"""Statistical functions for ldsc_jax.

This module provides JAX-compatible implementations of common statistical
functions used in LD Score Regression analyses.
"""

import jax.numpy as jnp
from jax import Array
from jax.scipy.special import ndtri
from jax.scipy.stats import chi2


def norm_isf(p: Array | float) -> Array:
    """Inverse survival function (ISF) of the standard normal distribution.

    Computes the value x such that P(X > x) = p, where X ~ N(0, 1).
    Equivalent to scipy.stats.norm.isf(p).

    Args:
        p: Probability value(s) in (0, 1).

    Returns:
        Quantile value(s) corresponding to the upper-tail probability p.
    """
    # ISF(p) = PPF(1 - p) = ndtri(1 - p)
    # ndtri is the inverse of the standard normal CDF
    return ndtri(1.0 - jnp.asarray(p))


def chi2_sf(x: Array | float, df: int | float) -> Array:
    """Survival function (SF) of the chi-squared distribution.

    Computes P(X > x) where X ~ chi2(df).
    Equivalent to scipy.stats.chi2.sf(x, df).

    Args:
        x: Value(s) at which to evaluate the survival function.
        df: Degrees of freedom.

    Returns:
        Upper-tail probability P(X > x).
    """
    # SF(x) = 1 - CDF(x)
    return 1.0 - chi2.cdf(jnp.asarray(x), df)
