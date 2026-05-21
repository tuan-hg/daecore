"""Tests for daecore.__version__ — BCS-005 (A1.12).

Verifies the public __version__ attribute exists and conforms to PEP 440.
"""
import re
import unittest

# PEP 440 public version regex (simplified — covers the patterns used in
# production: N.N.N, N.N.N.devN, N.N.NaN, N.N.NbN, N.N.NrcN, N.N.N.postN).
_PEP440_RE = re.compile(
    r"""
    ^
    v?                                      # optional "v" prefix (lenient)
    (?P<epoch>[0-9]+!)?                     # epoch
    (?P<release>[0-9]+(\.[0-9]+)*)          # release segment (e.g. 0.1.0)
    (?P<pre>                                # pre-release
        [-_\.]?
        (a|alpha|b|beta|c|rc|preview)
        [-_\.]?
        [0-9]*
    )?
    (?P<post>                               # post-release
        (\.post|[-_\.]?(post|rev|r))
        [-_\.]?
        [0-9]*
    )?
    (?P<dev>                                # dev release
        [-_\.]?dev
        [-_\.]?
        [0-9]*
    )?
    (?P<local>                              # local label
        \+[a-zA-Z0-9]([a-zA-Z0-9\.]*[a-zA-Z0-9])?
    )?
    $
    """,
    re.VERBOSE | re.IGNORECASE,
)


class VersionTests(unittest.TestCase):
    """daecore.__version__ shape and reachability checks."""

    def test_version_attribute_exists(self) -> None:
        """daecore.__version__ must be importable."""
        import daecore
        self.assertTrue(hasattr(daecore, "__version__"))

    def test_version_is_nonempty_str(self) -> None:
        import daecore
        self.assertIsInstance(daecore.__version__, str)
        self.assertTrue(len(daecore.__version__) > 0, "__version__ must not be empty")

    def test_version_matches_pep440(self) -> None:
        """__version__ must be a valid PEP 440 version string."""
        import daecore
        self.assertRegex(
            daecore.__version__,
            _PEP440_RE,
            f"__version__={daecore.__version__!r} does not match PEP 440",
        )

    def test_version_has_release_segment(self) -> None:
        """Release segment must contain at least one numeric component."""
        import daecore
        m = _PEP440_RE.match(daecore.__version__)
        self.assertIsNotNone(m, f"Version {daecore.__version__!r} did not parse")
        release = m.group("release")  # type: ignore[union-attr]
        parts = [int(p) for p in release.split(".")]
        self.assertTrue(len(parts) >= 1, "Release segment must have at least one part")

    def test_version_fallback_matches_pinned_value(self) -> None:
        """The static fallback in _version.py must itself be PEP 440 compliant."""
        from daecore._version import __version__ as fallback_version
        self.assertIsInstance(fallback_version, str)
        self.assertRegex(
            fallback_version,
            _PEP440_RE,
            f"_version.__version__={fallback_version!r} does not match PEP 440",
        )

    def test_version_in_all(self) -> None:
        """__version__ is in daecore.__all__."""
        import daecore
        self.assertIn("__version__", daecore.__all__)


if __name__ == "__main__":
    unittest.main()
