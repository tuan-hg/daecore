"""Single source of truth for the package version.

`pyproject.toml` reads `__version__` from here via
`[tool.hatch.version] path = "src/daecore/_version.py"` (regex-matched at
build time without importing the module), and `daecore.__version__` imports
the same value directly.

Bump on release; keep PEP 440 compliant.
"""
__version__ = "0.3.0rc2"
