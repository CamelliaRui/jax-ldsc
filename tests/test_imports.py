"""Test that ldsc_jax package can be imported and has expected structure."""

import pytest
from pathlib import Path


def test_package_install():
    """Verify that ldsc_jax package can be imported."""
    import ldsc_jax

    assert ldsc_jax is not None


def test_subpackage_imports():
    """Verify that all subpackages can be imported."""
    import ldsc_jax.core
    import ldsc_jax.ingress
    import ldsc_jax.munge
    import ldsc_jax.sim
    import ldsc_jax.cli

    assert ldsc_jax.core is not None
    assert ldsc_jax.ingress is not None
    assert ldsc_jax.munge is not None
    assert ldsc_jax.sim is not None
    assert ldsc_jax.cli is not None


def test_submodule_imports():
    """Verify that core submodules can be imported."""
    import ldsc_jax.core.types
    import ldsc_jax.core.stats

    assert ldsc_jax.core.types is not None
    assert ldsc_jax.core.stats is not None


def test_types_available():
    """Verify that all NamedTuple types can be imported from core.types."""
    from ldsc_jax.core.types import (
        HsqResult,
        RGResult,
        JackknifeResult,
        GencovResult,
    )

    # Verify they are NamedTuple types by checking for _fields attribute
    assert hasattr(HsqResult, "_fields")
    assert hasattr(RGResult, "_fields")
    assert hasattr(JackknifeResult, "_fields")
    assert hasattr(GencovResult, "_fields")

    # Verify HsqResult has expected fields
    assert "h2" in HsqResult._fields
    assert "h2_se" in HsqResult._fields
    assert "intercept" in HsqResult._fields
    assert "intercept_se" in HsqResult._fields
    assert "lambda_gc" in HsqResult._fields
    assert "mean_chisq" in HsqResult._fields
    assert "coef" in HsqResult._fields
    assert "coef_se" in HsqResult._fields
    assert "delete_values" in HsqResult._fields

    # Verify RGResult has expected fields
    assert "rg" in RGResult._fields
    assert "rg_se" in RGResult._fields
    assert "z" in RGResult._fields
    assert "p" in RGResult._fields
    assert "hsq1" in RGResult._fields
    assert "hsq2" in RGResult._fields
    assert "gencov" in RGResult._fields

    # Verify JackknifeResult has expected fields
    assert "estimate" in JackknifeResult._fields
    assert "se" in JackknifeResult._fields
    assert "delete_values" in JackknifeResult._fields

    # Verify GencovResult has expected fields
    assert "gencov" in GencovResult._fields
    assert "gencov_se" in GencovResult._fields
    assert "intercept" in GencovResult._fields
    assert "intercept_se" in GencovResult._fields


def test_stats_functions():
    """Verify that stats functions exist and are callable."""
    from ldsc_jax.core.stats import norm_isf, chi2_sf

    # Verify they are callable
    assert callable(norm_isf)
    assert callable(chi2_sf)


def test_stats_functions_behavior():
    """Verify that stats functions produce correct results."""
    import jax.numpy as jnp
    from ldsc_jax.core.stats import norm_isf, chi2_sf

    # Test norm_isf: inverse survival function of standard normal
    # norm_isf(0.5) should be 0.0 (median of standard normal)
    result = norm_isf(0.5)
    assert jnp.isclose(result, 0.0, atol=1e-10)

    # norm_isf(0.025) should be approximately 1.96 (97.5th percentile)
    result = norm_isf(0.025)
    assert jnp.isclose(result, 1.96, atol=0.01)

    # Test chi2_sf: survival function of chi-squared
    # chi2_sf(0, df=1) should be 1.0
    result = chi2_sf(0.0, df=1)
    assert jnp.isclose(result, 1.0, atol=1e-10)

    # chi2_sf with large value should be close to 0
    result = chi2_sf(100.0, df=1)
    assert result < 1e-10


def test_x64_enabled():
    """Verify that JAX float64 is enabled after importing ldsc_jax."""
    import ldsc_jax  # noqa: F401
    import jax

    # After importing ldsc_jax, x64 should be enabled
    assert jax.config.jax_enable_x64 is True


def test_py_typed_marker():
    """Verify that py.typed marker file exists for PEP 561 compliance."""
    import ldsc_jax

    # Get the package directory
    package_dir = Path(ldsc_jax.__file__).parent
    py_typed_path = package_dir / "py.typed"

    assert py_typed_path.exists(), f"py.typed marker not found at {py_typed_path}"


@pytest.mark.skip(reason="Cannot test JAX not installed in environment where JAX is present")
def test_graceful_jax_error():
    """Verify that import fails gracefully with clear error if JAX not installed.

    This test documents the expected behavior: when JAX is not installed,
    importing ldsc_jax should raise ImportError with a clear message explaining
    that JAX is required.

    AC1.4: Import fails gracefully with clear error if JAX not installed
    """
    # This test cannot run in an environment where JAX is installed
    # The expected behavior is documented here:
    # - ImportError should be raised
    # - Error message should mention JAX is required
    # - No cryptic stack traces
    pass
