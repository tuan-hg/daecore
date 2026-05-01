"""Single source of truth for the package version.

`pyproject.toml` reads `__version__` from here via
`[tool.hatch.version] path = "src/daecore/_version.py"` (regex-matched at
build time without importing the module), and `daecore/__init__.py` falls
back to it when running from a source tree without installed metadata.

Bump on release; keep PEP 440 compliant.
"""
__version__ = "0.1.0"
