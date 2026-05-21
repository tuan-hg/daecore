"""OPS-007 — shared parse_version_tuple helper unit tests."""
from __future__ import annotations

import unittest

from daecore.daemon._version_util import parse_version_tuple


class ParseVersionTupleTests(unittest.TestCase):
    def test_basic_three_part(self):
        self.assertEqual(parse_version_tuple("1.2.3"), (1, 2, 3))

    def test_leading_v_not_stripped(self):
        # The parser does NOT strip a leading 'v'.  "v1.2.3" splits into
        # ["v1", "2", "3"]; "v1" has no leading digit → 0.
        # Callers must strip the 'v' prefix themselves before calling.
        self.assertEqual(parse_version_tuple("v1.2.3"), (0, 2, 3))

    def test_pre_release_suffix_stripped(self):
        # "3rc1" breaks at 'r' → 3; pre-release tag never inflates comparison.
        self.assertEqual(parse_version_tuple("1.2.3rc1"), (1, 2, 3))

    def test_dev_suffix_produces_extra_zero(self):
        # "1.2.3.dev4" splits into four parts; "dev4" has no leading digit → 0.
        self.assertEqual(parse_version_tuple("1.2.3.dev4"), (1, 2, 3, 0))

    def test_two_part_version(self):
        # setuptools-scm sometimes emits "X.Y" with no patch component.
        self.assertEqual(parse_version_tuple("1.2"), (1, 2))

    def test_post_release_extra_zero(self):
        # "1.2.3.post1" → fourth part "post1" has no leading digit → 0.
        result = parse_version_tuple("1.2.3.post1")
        self.assertEqual(result, (1, 2, 3, 0))
        # Callers doing a [:3] comparison still see (1, 2, 3).
        self.assertEqual(result[:3], (1, 2, 3))

    def test_alpha_suffix_stripped(self):
        self.assertEqual(parse_version_tuple("2.0.0a1"), (2, 0, 0))

    def test_all_zeros(self):
        self.assertEqual(parse_version_tuple("0.0.0"), (0, 0, 0))

    def test_single_part(self):
        self.assertEqual(parse_version_tuple("3"), (3,))
