"""`daecore runtime warm` stages the comprehension classifier.

The classifier is part of `warm` now (the doctor remediation points users at
`daecore runtime warm`), so it must stage even when the embedder/reranker are already
cached, and a staging failure is a visible WARN — never a hard warm failure,
since the classifier is fail-soft (degrades to deterministic stamping)."""
from __future__ import annotations

import argparse
import sys
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

_CONFIG = SimpleNamespace(
    embedder_model='daecore/gte-modernbert',
    reranker_model='daecore/gte-reranker-modernbert',
)


def _common_patches(stack, *, emb_rer_warm, staged_seq):
    stack.enter_context(patch('daecore.cli.retrieval_commands._load_config', return_value=_CONFIG))
    stack.enter_context(patch('daecore.storage._check_model_allowed'))
    stack.enter_context(patch('daecore.inference.warm.models_already_warm', return_value=emb_rer_warm))
    stack.enter_context(patch('daecore.inference.warm.warm_embedder'))
    stack.enter_context(patch('daecore.inference.warm.warm_reranker'))
    stack.enter_context(patch('daecore.inference.warm.record_warm'))
    stack.enter_context(patch(
        'daecore.inference.comprehension_classifier._classifier_bundle_dir',
        return_value=Path('classifier-bundle')))
    stack.enter_context(patch(
        'daecore.inference.comprehension_classifier._classifier_staged_ok',
        side_effect=list(staged_seq)))


def test_classifier_stages_when_embedder_reranker_already_cached(capsys):
    """The original bug: emb/rer cached -> early return 0, classifier never staged."""
    from daecore.cli.retrieval_commands import cmd_warm
    with ExitStack() as stack:
        # staged check: False (needs staging) then True (after warm_classifier).
        _common_patches(stack, emb_rer_warm=True, staged_seq=[False, True])
        warm_clf = stack.enter_context(patch('daecore.inference.warm.warm_classifier'))
        rc = cmd_warm(argparse.Namespace())
    out = capsys.readouterr().out
    assert rc == 0
    warm_clf.assert_called_once()
    # Successful classifier staging is a transient loader state under the
    # lifecycle rail; the final receipt is the whole-bundle verdict.
    assert 'Warm classifier bundle' not in out
    assert 'models cached' in out
    assert out.count('lifecycle: daecore runtime warm') == 1
    assert out.count('  Success! —') == 1
    # Must NOT take the skip-all fast path when the classifier wasn't staged.
    assert 'already warm -- nothing to download' not in out


def test_all_cached_including_classifier_skips_everything(capsys):
    from daecore.cli.retrieval_commands import cmd_warm
    with ExitStack() as stack:
        _common_patches(stack, emb_rer_warm=True, staged_seq=[True])
        warm_clf = stack.enter_context(patch('daecore.inference.warm.warm_classifier'))
        rc = cmd_warm(argparse.Namespace())
    out = capsys.readouterr().out
    assert rc == 0
    warm_clf.assert_not_called()
    assert 'already warm -- nothing to download' in out
    assert 'lifecycle:' not in out
    assert '0.0s' in out


def test_classifier_staging_failure_is_warn_not_fatal(capsys):
    """A classifier that cannot stage (network/checksum) is a visible WARN; the
    command still returns 0 because the required models warmed and the classifier
    is fail-soft."""
    from daecore.cli.retrieval_commands import cmd_warm
    with ExitStack() as stack:
        # never becomes staged, even after warm_classifier runs.
        _common_patches(stack, emb_rer_warm=True, staged_seq=[False, False])
        stack.enter_context(patch('daecore.inference.warm.warm_classifier'))
        rc = cmd_warm(argparse.Namespace())
    captured = capsys.readouterr()
    assert rc == 0
    assert '\u25b2 classifier' in captured.out
    assert 'staging failed' in captured.out
    assert 'fix: daecore runtime warm' in captured.out
    assert captured.err == ''
