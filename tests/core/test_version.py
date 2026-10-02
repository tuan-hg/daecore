"""The package version is one canonical PEP 440 string.

Code reads the running version as ``daecore.__version__``, while an installed
runtime's distribution metadata records the normalized form of the same value,
and the two are compared as strings. Writing the version canonically keeps
them spelled the same.
"""
from packaging.version import Version

import daecore


def test_the_version_is_written_in_canonical_pep_440_form():
    assert daecore.__version__ == str(Version(daecore.__version__))
    assert '__version__' in daecore.__all__
