"""The hidden `daecore models prepare` recovery command's behavior.

Prepare must disclose the owed transfers, sizes, and available disk before
any byte moves and refuse on a provable shortfall; it maps full readiness,
supported degradation, and failure onto exits 0/4/1 and never renders a
success shape over a failed component. Prepare probes every role on every
run — byte verification never substitutes for the functional probe, so the
warm-era early return that left the classifier unstaged behind cached
siblings cannot come back.
"""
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

from daecore.cli import exit_codes  # noqa: E402
from daecore.inference.model.cache import CacheCollectionReport  # noqa: E402

_CONFIG = SimpleNamespace(
    embedder_model='daecore/embeddinggemma-300m-memory-ft-v1',
    reranker_model='daecore/ettin-150m-memory-reranker-ft-v1',
)


def _prepare_patches(stack, plan=None):
    from daecore.inference.model.prepare import PreparePlan

    stack.enter_context(patch(
        'daecore.cli.retrieval_commands._load_config', return_value=_CONFIG,
    ))
    stack.enter_context(patch('daecore.storage._check_model_allowed'))
    stack.enter_context(patch(
        'daecore.inference.model.prepare.preparation_plan',
        return_value=plan if plan is not None else PreparePlan(
            transfers=(), free_disk_bytes=1 << 40,
        ),
    ))
    stack.enter_context(patch('daecore.cli.models_commands._tracked_bundle',
                              return_value=None))
    embedder = stack.enter_context(patch(
        'daecore.inference.model.prepare.prepare_embedder',
    ))
    reranker = stack.enter_context(patch(
        'daecore.inference.model.prepare.prepare_reranker',
    ))
    classifier = stack.enter_context(patch(
        'daecore.inference.model.prepare.prepare_classifier',
    ))
    stack.enter_context(patch(
        'daecore.inference.model.cache.record_runtime_lease', return_value=Path('lease'),
    ))
    stack.enter_context(patch(
        'daecore.inference.model.cache.collect_model_cache',
        return_value=CacheCollectionReport(),
    ))
    return embedder, reranker, classifier


def test_prepare_probes_every_role_on_every_invocation(capsys):
    """Byte verification never substitutes for the functional probe: a bundle
    that hash-verifies can still fail to construct a session after a runtime
    change (the exact drift `update` runs this command to catch), so all
    three roles prepare on every run."""
    from daecore.cli.models_commands import cmd_models_prepare
    with ExitStack() as stack:
        embedder, reranker, classifier = _prepare_patches(stack)
        rc = cmd_models_prepare(argparse.Namespace())
    captured = capsys.readouterr()
    assert rc == exit_codes.OK
    embedder.assert_called_once_with(_CONFIG.embedder_model)
    reranker.assert_called_once_with(_CONFIG.reranker_model)
    classifier.assert_called_once_with()
    assert captured.out.count('lifecycle: Model preparation') == 1
    assert captured.out.count('  Success! \u2014') == 1
    assert captured.err == ''


def test_embedder_failure_fails_the_run_with_the_detail_and_retry(capsys):
    from daecore.cli.models_commands import cmd_models_prepare
    with ExitStack() as stack:
        embedder, reranker, _classifier = _prepare_patches(stack)
        embedder.side_effect = RuntimeError('network down')
        rc = cmd_models_prepare(argparse.Namespace())
    captured = capsys.readouterr()
    assert rc == exit_codes.FAILED
    assert '\u2717' in captured.out
    assert 'network down' in captured.out
    assert 'fix: daecore models prepare' in captured.out
    reranker.assert_not_called()
    assert captured.err == ''


def test_provider_unavailable_reranker_exits_degraded_not_ok(capsys):
    from daecore.cli.models_commands import cmd_models_prepare
    from daecore.inference.lora_reranker import RerankerProviderUnavailable
    with ExitStack() as stack:
        _embedder, reranker, classifier = _prepare_patches(stack)
        reranker.side_effect = RerankerProviderUnavailable('no supported accelerator')
        rc = cmd_models_prepare(argparse.Namespace())
    out = capsys.readouterr().out
    assert rc == exit_codes.PARTIAL
    assert 'no supported accelerator' in out
    assert 'fusion-only' in out
    assert 'Success!' not in out
    assert 'Needs attention' in out
    # The documented reranker degradation must not stop the classifier.
    classifier.assert_called_once()


def test_hard_reranker_failure_is_failure_not_degradation(capsys):
    from daecore.cli.models_commands import cmd_models_prepare
    with ExitStack() as stack:
        _embedder, reranker, classifier = _prepare_patches(stack)
        reranker.side_effect = RuntimeError('graph refused to load')
        rc = cmd_models_prepare(argparse.Namespace())
    captured = capsys.readouterr()
    assert rc == exit_codes.FAILED
    assert 'graph refused to load' in captured.out
    assert 'fix: daecore models prepare' in captured.out
    # One shared orchestration: the same fault leaves the same disk state
    # whether prepare ran via the CLI, install, update, or Doctor repair —
    # the classifier still stages behind a hard reranker failure.
    classifier.assert_called_once()


def test_classifier_staging_failure_is_warn_and_degraded_exit(capsys):
    """A classifier that cannot stage (network/checksum) is a visible WARN and
    an honest degraded exit — never a success shape — because facet stamping
    silently degrades to deterministic mode."""
    from daecore.cli.models_commands import cmd_models_prepare
    with ExitStack() as stack:
        _embedder, _reranker, classifier = _prepare_patches(stack)
        classifier.side_effect = RuntimeError('checksum mismatch')
        rc = cmd_models_prepare(argparse.Namespace())
    captured = capsys.readouterr()
    assert rc == exit_codes.PARTIAL
    assert '\u25b2' in captured.out
    assert 'facet stamping degraded' in captured.out
    assert 'fix: daecore models prepare' in captured.out
    assert captured.err == ''


def test_release_model_mismatch_refuses_before_any_work(capsys):
    from daecore.cli.models_commands import cmd_models_prepare
    with ExitStack() as stack:
        stack.enter_context(patch(
            'daecore.cli.retrieval_commands._load_config', return_value=_CONFIG,
        ))
        stack.enter_context(patch(
            'daecore.storage._check_model_allowed',
            side_effect=ValueError("model 'evil/x' is not the release model"),
        ))
        embedder = stack.enter_context(patch(
            'daecore.inference.model.prepare.prepare_embedder',
        ))
        rc = cmd_models_prepare(argparse.Namespace())
    out = capsys.readouterr().out
    assert rc == exit_codes.FAILED
    embedder.assert_not_called()
    assert 'model identity mismatch' in out
    assert 'fix: daecore reports stats' in out


def test_models_verbs_skip_dispatch_housekeeping():
    # `prepare` runs inside install and update flows — it may not execute the
    # dispatch-time forget sweep's durable deletions or the drift-snapshot
    # write as a side effect.
    from daecore.cli.parser import build_parser
    args = build_parser().parse_args(['models', 'prepare'])
    assert args._skip_autonomous_housekeeping is True


def test_connected_mode_stays_quiet_for_the_install_rail(capsys):
    from daecore.cli.models_commands import cmd_models_prepare
    with ExitStack() as stack:
        _prepare_patches(stack)
        rc = cmd_models_prepare(
            argparse.Namespace(config=None),
            config_override=_CONFIG,
            connected=True,
        )
    out = capsys.readouterr().out
    assert rc == exit_codes.OK
    assert 'lifecycle:' not in out


# --- pre-transfer disclosure -------------------------------------------------

def _plan(transfers, free=1 << 40):
    from daecore.inference.model.prepare import PlannedTransfer, PreparePlan

    return PreparePlan(
        transfers=tuple(
            PlannedTransfer(
                role=role,
                identity=identity,
                artifacts=tuple(artifacts),
                download_bytes=download,
                installed_bytes=installed,
            )
            for role, identity, artifacts, download, installed in transfers
        ),
        free_disk_bytes=free,
    )


def test_prepare_discloses_missing_bundles_size_and_disk_before_transfer(capsys):
    from daecore.cli.models_commands import cmd_models_prepare
    plan = _plan([
        ('embedder', 'org/embed', ('model.onnx',), 150 << 20, 150 << 20),
        ('classifier', 'daecore/classifier', ('model.onnx', 'tokenizer.json'),
         80 << 20, 80 << 20),
    ])
    with ExitStack() as stack:
        _prepare_patches(stack, plan=plan)
        rc = cmd_models_prepare(argparse.Namespace())
    out = capsys.readouterr().out
    assert rc == exit_codes.OK
    assert 'embedder transfer owed' in out
    assert 'org/embed' in out
    assert '150 MiB to download' in out
    assert 'classifier transfer owed' in out
    assert '2 artifact(s)' in out
    assert 'transfer total' in out
    assert '230 MiB to download' in out
    assert 'free on the model volume' in out


def test_prepare_refuses_before_transfer_when_disk_is_short(capsys):
    from daecore.cli.models_commands import cmd_models_prepare
    plan = _plan(
        [('embedder', 'org/embed', ('model.onnx',), 150 << 20, 150 << 20)],
        free=10 << 20,
    )
    with ExitStack() as stack:
        embedder, reranker, classifier = _prepare_patches(stack, plan=plan)
        rc = cmd_models_prepare(argparse.Namespace())
    captured = capsys.readouterr()
    assert rc == exit_codes.FAILED
    assert 'not enough disk space' in captured.err
    assert 'nothing was downloaded' in captured.err
    embedder.assert_not_called()
    reranker.assert_not_called()
    classifier.assert_not_called()


def test_prepare_reports_unknown_sizes_honestly_and_proceeds(capsys):
    from daecore.cli.models_commands import cmd_models_prepare
    plan = _plan(
        [('embedder', 'org/embed', (), None, None)],
        free=None,
    )
    with ExitStack() as stack:
        embedder, _reranker, _classifier = _prepare_patches(stack, plan=plan)
        rc = cmd_models_prepare(argparse.Namespace())
    out = capsys.readouterr().out
    assert rc == exit_codes.OK
    assert 'download size unknown' in out
    assert 'total download size unknown' in out
    assert 'free disk space unknown' in out
    # An unknown size cannot prove a shortfall, so the run proceeds.
    embedder.assert_called_once()


def test_prepare_mixed_unknown_size_keeps_known_totals_and_the_refusal(capsys):
    # One size-unknown role must not erase the known gigabytes or turn off
    # the disk guard: the known bytes are a lower bound, so they alone can
    # prove the shortfall.
    from daecore.cli.models_commands import cmd_models_prepare
    plan = _plan(
        [
            ('embedder', 'org/embed', ('model.onnx',), 2 << 30, 2 << 30),
            ('reranker', 'org/rerank', (), None, None),
        ],
        free=1 << 30,
    )
    with ExitStack() as stack:
        embedder, reranker, classifier = _prepare_patches(stack, plan=plan)
        rc = cmd_models_prepare(argparse.Namespace())
    captured = capsys.readouterr()
    assert rc == exit_codes.FAILED
    assert '2.0 GiB to download plus an unknown remainder' in captured.out
    assert 'not enough disk space' in captured.err
    assert 'requires at least' in captured.err
    embedder.assert_not_called()
    reranker.assert_not_called()
    classifier.assert_not_called()


def test_prepare_mixed_unknown_size_with_room_proceeds(capsys):
    # Known bytes fit; the unknown remainder cannot prove a shortfall.
    from daecore.cli.models_commands import cmd_models_prepare
    plan = _plan(
        [
            ('embedder', 'org/embed', ('model.onnx',), 150 << 20, 150 << 20),
            ('reranker', 'org/rerank', (), None, None),
        ],
        free=1 << 40,
    )
    with ExitStack() as stack:
        embedder, _reranker, _classifier = _prepare_patches(stack, plan=plan)
        rc = cmd_models_prepare(argparse.Namespace())
    out = capsys.readouterr().out
    assert rc == exit_codes.OK
    assert '150 MiB to download plus an unknown remainder' in out
    embedder.assert_called_once()


def test_prepare_shows_no_transfer_rows_when_everything_is_verified(capsys):
    from daecore.cli.models_commands import cmd_models_prepare
    with ExitStack() as stack:
        _prepare_patches(stack)
        rc = cmd_models_prepare(argparse.Namespace())
    out = capsys.readouterr().out
    assert rc == exit_codes.OK
    assert 'transfer owed' not in out
    assert 'not enough disk space' not in out
