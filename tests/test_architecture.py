"""Architecture compliance tests for ldsc_jax.

This module verifies that the codebase follows the FCIS (Functional Core, Imperative Shell)
architecture pattern:

1. Core modules (ldsc_jax/core/) contain only pure JAX functions:
   - No file I/O operations
   - No Polars imports
   - No pathlib, os.path, or io imports

2. File I/O is confined to the shell (ldsc_jax/ingress/ and ldsc_jax/cli/):
   - All file reading happens in ingress modules
   - CLI handles user interaction

3. Polars-to-JAX conversion happens at the ingress boundary:
   - read_plink returns JAX arrays for numerical data
   - read_sumstats returns Polars DataFrame (for downstream processing)
   - read_ldscore returns Polars DataFrame (for downstream processing)
"""

import ast
from pathlib import Path

import jax
import jax.numpy as jnp
import polars as pl
import pytest


# Path to ldsc_jax package
LDSC_JAX_ROOT = Path(__file__).parent.parent / "ldsc_jax"
CORE_DIR = LDSC_JAX_ROOT / "core"
INGRESS_DIR = LDSC_JAX_ROOT / "ingress"


class TestCoreModulesPureJax:
    """Verify core modules only use JAX (no I/O, no Polars)."""

    # Forbidden imports for core modules
    FORBIDDEN_MODULES = {
        "polars",
        "pathlib",
        "os",
        "io",
        "builtins",  # for open()
    }

    # Forbidden function calls
    FORBIDDEN_NAMES = {
        "open",
        "read",
        "write",
    }

    def _get_imports(self, source: str) -> list[tuple[str, str]]:
        """Extract all imports from source code.

        Returns:
            List of (module_name, alias_or_name) tuples.
        """
        tree = ast.parse(source)
        imports = []

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    # Full module name (e.g., "os.path")
                    imports.append((alias.name, alias.asname or alias.name))
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    # Module being imported from
                    imports.append((node.module, node.module))
                    # Individual imports
                    for alias in node.names:
                        full_name = f"{node.module}.{alias.name}"
                        imports.append((full_name, alias.asname or alias.name))

        return imports

    def _get_name_references(self, source: str) -> set[str]:
        """Extract all Name nodes from source code.

        Returns:
            Set of name strings referenced in the code.
        """
        tree = ast.parse(source)
        names = set()

        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                names.add(node.id)

        return names

    def test_core_modules_no_polars(self):
        """Verify no core module imports Polars."""
        for py_file in CORE_DIR.glob("*.py"):
            source = py_file.read_text()
            imports = self._get_imports(source)

            for module_name, _ in imports:
                # Check if any part of the import path starts with "polars"
                assert not module_name.startswith("polars"), (
                    f"{py_file.name} imports forbidden module: {module_name}. "
                    "Core modules must not import Polars."
                )

    def test_core_modules_no_pathlib(self):
        """Verify no core module imports pathlib."""
        for py_file in CORE_DIR.glob("*.py"):
            source = py_file.read_text()
            imports = self._get_imports(source)

            for module_name, _ in imports:
                assert not module_name.startswith("pathlib"), (
                    f"{py_file.name} imports forbidden module: {module_name}. "
                    "Core modules must not import pathlib."
                )

    def test_core_modules_no_os_path(self):
        """Verify no core module imports os or os.path."""
        for py_file in CORE_DIR.glob("*.py"):
            source = py_file.read_text()
            imports = self._get_imports(source)

            for module_name, _ in imports:
                # Check for os or os.path imports
                if module_name == "os" or module_name.startswith("os."):
                    pytest.fail(
                        f"{py_file.name} imports forbidden module: {module_name}. "
                        "Core modules must not import os or os.path."
                    )

    def test_core_modules_no_io_module(self):
        """Verify no core module imports the io module."""
        for py_file in CORE_DIR.glob("*.py"):
            source = py_file.read_text()
            imports = self._get_imports(source)

            for module_name, _ in imports:
                # Allow typing.IO but not the io module itself
                if module_name == "io" or module_name.startswith("io."):
                    pytest.fail(
                        f"{py_file.name} imports forbidden module: {module_name}. "
                        "Core modules must not import the io module."
                    )

    def test_core_modules_no_open_calls(self):
        """Verify no core module uses open() or file operations."""
        for py_file in CORE_DIR.glob("*.py"):
            source = py_file.read_text()
            tree = ast.parse(source)

            for node in ast.walk(tree):
                # Check for calls to open()
                if isinstance(node, ast.Call):
                    if isinstance(node.func, ast.Name):
                        if node.func.id == "open":
                            pytest.fail(
                                f"{py_file.name} calls forbidden function: open(). "
                                "Core modules must not perform file I/O."
                            )

    def test_core_modules_use_jax(self):
        """Verify core modules import and use JAX."""
        jax_modules_found = set()

        for py_file in CORE_DIR.glob("*.py"):
            if py_file.name == "__init__.py":
                continue  # __init__.py may only re-export

            source = py_file.read_text()
            imports = self._get_imports(source)

            for module_name, _ in imports:
                if module_name.startswith("jax"):
                    jax_modules_found.add(py_file.name)
                    break

        # All non-init core modules should use JAX
        core_modules = {
            f.name for f in CORE_DIR.glob("*.py") if f.name != "__init__.py"
        }

        # types.py only imports from jax, which is valid
        # All computational modules should import jax
        expected_jax_users = {"ldscore.py", "regression.py", "irwls.py",
                             "jackknife.py", "weights.py", "stats.py", "types.py"}

        for module in expected_jax_users:
            if (CORE_DIR / module).exists():
                assert module in jax_modules_found, (
                    f"Core module {module} does not import JAX. "
                    "All computational core modules should use JAX."
                )


class TestIOConfinedToShell:
    """Verify all file I/O is confined to ingress/ and cli/ modules."""

    def test_core_has_no_file_io_imports(self):
        """Cross-check: core modules have no file I/O imports."""
        io_related_imports = {"pathlib", "os", "io"}

        for py_file in CORE_DIR.glob("*.py"):
            source = py_file.read_text()
            tree = ast.parse(source)

            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        base_module = alias.name.split(".")[0]
                        assert base_module not in io_related_imports, (
                            f"{py_file.name} imports I/O module: {alias.name}. "
                            "All file I/O should be in ingress/ or cli/."
                        )
                elif isinstance(node, ast.ImportFrom):
                    if node.module:
                        base_module = node.module.split(".")[0]
                        assert base_module not in io_related_imports, (
                            f"{py_file.name} imports from I/O module: {node.module}. "
                            "All file I/O should be in ingress/ or cli/."
                        )

    def test_ingress_has_file_io(self):
        """Verify ingress modules have the expected file I/O imports."""
        # At least one ingress module should have pathlib for file handling
        has_pathlib = False
        has_polars = False

        for py_file in INGRESS_DIR.glob("*.py"):
            if py_file.name == "__init__.py":
                continue

            source = py_file.read_text()

            if "from pathlib" in source or "import pathlib" in source:
                has_pathlib = True
            if "import polars" in source:
                has_polars = True

        assert has_pathlib, (
            "Ingress modules should use pathlib for file path handling."
        )
        assert has_polars, (
            "Ingress modules should use Polars for file parsing."
        )


class TestPolarsToJaxBoundary:
    """Verify Polars to JAX conversion happens at ingress boundary."""

    def test_plink_returns_jax_arrays(self, tmp_path):
        """Verify read_plink returns JAX arrays for numerical data."""
        from ldsc_jax.ingress.plink import PlinkData, read_plink

        # Create minimal test PLINK files
        bed_path = tmp_path / "test.bed"
        bim_path = tmp_path / "test.bim"
        fam_path = tmp_path / "test.fam"

        # BED file: magic number + 1 byte for 2 individuals, 1 SNP
        # Magic: 0x6c, 0x1b, 0x01 (SNP-major mode)
        # Genotypes: 2 individuals = 1 byte needed (padded to 4)
        # Encoding: 00=0(hom ref), 10=1(het), so 0b1000 = 0x08
        bed_data = bytes([0x6c, 0x1b, 0x01, 0x08])
        bed_path.write_bytes(bed_data)

        # BIM file: chr, rsid, cm, bp, a1, a2
        bim_content = "1\trs1\t0\t100\tA\tG\n"
        bim_path.write_text(bim_content)

        # FAM file: fid, iid, father, mother, sex, phenotype
        fam_content = "fam1 ind1 0 0 1 -9\nfam2 ind2 0 0 2 -9\n"
        fam_path.write_text(fam_content)

        # Read PLINK data
        data = read_plink(bed_path)

        # Verify return type
        assert isinstance(data, PlinkData), "read_plink should return PlinkData"

        # Verify genotypes are JAX arrays
        assert isinstance(data.genotypes, jax.Array), (
            f"PlinkData.genotypes should be jax.Array, got {type(data.genotypes)}"
        )

        # Verify chr and bp are JAX arrays
        assert isinstance(data.chr, jax.Array), (
            f"PlinkData.chr should be jax.Array, got {type(data.chr)}"
        )
        assert isinstance(data.bp, jax.Array), (
            f"PlinkData.bp should be jax.Array, got {type(data.bp)}"
        )

        # Verify shape
        assert data.genotypes.shape == (2, 1), (
            f"Expected genotypes shape (2, 1), got {data.genotypes.shape}"
        )

    def test_sumstats_returns_polars_dataframe(self, tmp_path):
        """Verify read_sumstats returns Polars DataFrame."""
        from ldsc_jax.ingress.sumstats import read_sumstats

        # Create minimal sumstats file
        sumstats_path = tmp_path / "test.sumstats"
        sumstats_content = "SNP\tA1\tA2\tN\tZ\nrs1\tA\tG\t10000\t2.5\nrs2\tC\tT\t10000\t-1.2\n"
        sumstats_path.write_text(sumstats_content)

        # Read sumstats
        df = read_sumstats(sumstats_path)

        # Verify return type is Polars DataFrame
        assert isinstance(df, pl.DataFrame), (
            f"read_sumstats should return pl.DataFrame, got {type(df)}"
        )

        # Verify expected columns exist
        assert "SNP" in df.columns
        assert "Z" in df.columns
        assert "N" in df.columns

    def test_ldscore_returns_polars_dataframe(self, tmp_path):
        """Verify read_ldscore returns Polars DataFrame."""
        from ldsc_jax.ingress.ldscore import read_ldscore

        # Create minimal ldscore file
        ldscore_path = tmp_path / "test.l2.ldscore"
        ldscore_content = "CHR\tSNP\tBP\tL2\n1\trs1\t100\t50.5\n1\trs2\t200\t45.2\n"
        ldscore_path.write_text(ldscore_content)

        # Read ldscore
        df = read_ldscore(ldscore_path)

        # Verify return type is Polars DataFrame
        assert isinstance(df, pl.DataFrame), (
            f"read_ldscore should return pl.DataFrame, got {type(df)}"
        )

        # Verify expected columns exist
        assert "CHR" in df.columns
        assert "SNP" in df.columns
        assert "BP" in df.columns
        assert "L2" in df.columns


class TestModuleStructure:
    """Verify overall module structure follows FCIS pattern."""

    def test_core_directory_exists(self):
        """Verify core/ directory exists."""
        assert CORE_DIR.exists(), "ldsc_jax/core/ directory should exist"
        assert CORE_DIR.is_dir(), "ldsc_jax/core/ should be a directory"

    def test_ingress_directory_exists(self):
        """Verify ingress/ directory exists."""
        assert INGRESS_DIR.exists(), "ldsc_jax/ingress/ directory should exist"
        assert INGRESS_DIR.is_dir(), "ldsc_jax/ingress/ should be a directory"

    def test_core_modules_present(self):
        """Verify expected core modules are present."""
        expected_modules = [
            "types.py",
            "jackknife.py",
            "irwls.py",
            "weights.py",
            "regression.py",
            "ldscore.py",
            "stats.py",
            "__init__.py",
        ]

        for module in expected_modules:
            module_path = CORE_DIR / module
            assert module_path.exists(), f"Core module {module} should exist"

    def test_ingress_modules_present(self):
        """Verify expected ingress modules are present."""
        expected_modules = [
            "plink.py",
            "sumstats.py",
            "ldscore.py",
            "__init__.py",
        ]

        for module in expected_modules:
            module_path = INGRESS_DIR / module
            assert module_path.exists(), f"Ingress module {module} should exist"
