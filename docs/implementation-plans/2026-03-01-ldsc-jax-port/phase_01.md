# Phase 01: Foundation

**Goal:** Project scaffolding and core type definitions

## Scope Boundaries
- In scope:
  - `pyproject.toml` with all dependencies (JAX, Polars, Typer)
  - Package structure with all `__init__.py` files
  - Result types (HsqResult, RGResult, JackknifeResult, GencovResult)
  - Statistical helpers (`norm.isf`, `chi2.sf` in JAX)
  - Float64 precision configuration
- Out of scope:
  - Actual algorithm implementations
  - File parsing
  - CLI subcommands

## Dependencies
- Prior phases:
  - None (foundation phase)

## Review Profile
- Profile: `minimal`
- Why this profile: Scaffolding only, no numerics or API surfaces yet

## Architecture Profile
- Profile: `compact-workflow`
- Why this profile: Single CLI workflow, unified structure

## Tasks

<!-- START_TASK_1 -->
### Task 1.1: Create pyproject.toml and Package Structure
- Inputs:
  - Design plan package structure
- Deliverables:
  - `pyproject.toml` with dependencies: `jax[cpu]>=0.4`, `polars>=0.20`, `typer>=0.9`, `pytest`, `hypothesis`
  - Directory structure: `ldsc_jax/{core,ingress,munge,sim,cli}/`
  - All `__init__.py` files
- Files expected to change:
  - `pyproject.toml`
  - `ldsc_jax/__init__.py`
  - `ldsc_jax/core/__init__.py`
  - `ldsc_jax/ingress/__init__.py`
  - `ldsc_jax/munge/__init__.py`
  - `ldsc_jax/sim/__init__.py`
  - `ldsc_jax/cli/__init__.py`
- TDD requirement:
  - failing test: `test_imports.py::test_package_install` fails (package not found)
  - minimal implementation: create `pyproject.toml` and directories
  - passing test: `pip install -e .` succeeds, import works
- Verification commands:
  - `pip install -e .`
  - `python -c "import ldsc_jax"`
<!-- END_TASK_1 -->

<!-- START_TASK_2 -->
### Task 1.2: Create Core Types and Configuration
- Inputs:
  - Design plan type definitions (HsqResult, RGResult, etc.)
- Deliverables:
  - `ldsc_jax/core/types.py` with NamedTuple result types
  - `ldsc_jax/core/stats.py` with `norm_isf`, `chi2_sf` using `jax.scipy`
  - Float64 configuration in `ldsc_jax/__init__.py`
  - `py.typed` marker file
- Files expected to change:
  - `ldsc_jax/__init__.py`
  - `ldsc_jax/core/types.py`
  - `ldsc_jax/core/stats.py`
  - `ldsc_jax/py.typed`
- TDD requirement:
  - failing test: `test_imports.py::test_types_available` fails (types not defined)
  - minimal implementation: create types module with NamedTuples
  - passing test: types importable, stats functions callable
- Verification commands:
  - `python -c "from ldsc_jax.core.types import HsqResult, RGResult"`
  - `python -c "from ldsc_jax.core.stats import norm_isf, chi2_sf"`
  - `python -c "import jax; assert jax.config.jax_enable_x64"`
<!-- END_TASK_2 -->

## Phase Verification
```text
pip install -e . -> exit 0
python -c "import ldsc_jax" -> exit 0
python -c "from ldsc_jax.core.types import HsqResult, RGResult, JackknifeResult, GencovResult" -> exit 0
python -c "from ldsc_jax.core.stats import norm_isf, chi2_sf" -> exit 0
python -c "import jax; assert jax.config.jax_enable_x64" -> exit 0
ls ldsc_jax/py.typed -> exists
pytest tests/test_imports.py -v -> all pass
```

## Review Gate
1. Always run `scientific-code-reviewer` with this phase scope.
2. Apply reviewers from profile baseline:
   - `minimal`: code review only
3. Escalate reviewers when touched surfaces require them:
   - N/A for this phase (no boundary/numerics/CLI changes yet)
4. Evaluate boundary findings against `compact-workflow` architecture profile.
5. Resolve blocking findings before phase status is `completed`.

## Completion Checklist
- [ ] All task-level failing tests observed before implementation.
- [ ] All phase verification commands pass.
- [ ] Review findings resolved or explicitly accepted as non-blocking risk.
- [ ] AC and test traceability updated in implementation plan README.
