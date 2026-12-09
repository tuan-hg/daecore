"""Setup's model step: `cmd_models_prepare`'s behavior.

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
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from daecore import exit_codes
from daecore.config import ResourcesConfig
from daecore.inference.model.cache import CacheCollectionReport
from tests._helpers.private_folders import private_mkdir
from tests.term.shape import closing_verdicts


@pytest.fixture(autouse=True)
def _setup_operation():
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope

    with operation_scope('daecore.cli.install', initiator=Initiator.CLI):
        yield


@pytest.fixture
def classifier_installed():
    """A managed installation that chose the optional classifier."""
    from daecore.classifier.installation import publish_installation

    return publish_installation(True)


_CONFIG = SimpleNamespace(
    resources=ResourcesConfig(),
    embedder_model='daecore/embeddinggemma-300m-memory-ft-v2',
    reranker_model='daecore/ettin-150m-memory-reranker-ft-v1',
    index_path=Path('index.db'),
)


def _prepare_patches(stack, plan=None):
    from daecore.inference.model_preparation import PreparePlan

    stack.enter_context(patch(
        'daecore.config.load_config', return_value=_CONFIG,
    ))
    stack.enter_context(patch('daecore.storage.index.model_policy.check_model_allowed'))
    stack.enter_context(patch(
        'daecore.inference.model_preparation.preparation_plan',
        return_value=plan if plan is not None else PreparePlan(
            transfers=(), free_disk_bytes=1 << 40,
        ),
    ))
    embedder = stack.enter_context(patch(
        'daecore.inference.model_preparation.prepare_embedder',
    ))
    reranker = stack.enter_context(patch(
        'daecore.inference.model_preparation.prepare_reranker',
    ))
    classifier = stack.enter_context(patch(
        'daecore.inference.model_preparation.prepare_classifier',
    ))
    stack.enter_context(patch('daecore.retrieval.searcher.require_relevance_mapping'))
    stack.enter_context(patch(
        'daecore.inference.model.cache.record_runtime_lease', return_value=Path('lease'),
    ))
    stack.enter_context(patch(
        'daecore.inference.model.cache.collect_model_cache',
        return_value=CacheCollectionReport(),
    ))
    stack.enter_context(patch(
        'daecore.artifact_cleanup.reclaim_space',
        return_value={'bytes_removed': 0, 'errors': (), 'deferred': 0},
    ))
    return embedder, reranker, classifier


@pytest.mark.usefixtures('classifier_installed')
def test_prepare_probes_every_role_on_every_invocation(capsys):
    """Byte verification never substitutes for the functional probe: a bundle
    that hash-verifies can still fail to construct a session after a runtime
    change (the exact drift `update` runs this command to catch), so all
    three roles prepare on every run."""
    from daecore.cli.commands.models import cmd_models_prepare
    with ExitStack() as stack:
        embedder, reranker, classifier = _prepare_patches(stack)
        mapping = stack.enter_context(patch('daecore.retrieval.searcher.require_relevance_mapping'))
        rc = cmd_models_prepare(argparse.Namespace())
    captured = capsys.readouterr()
    assert rc == exit_codes.OK
    embedder.assert_called_once_with(_CONFIG.embedder_model)
    reranker.assert_called_once_with(_CONFIG.reranker_model)
    # The probed reranker must have the relevance mapping fitted to it for this embedder.
    mapping.assert_called_once_with(reranker.return_value, _CONFIG.embedder_model)
    classifier.assert_called_once_with()
    assert captured.out.splitlines().count('Checking the local models') == 1
    assert sum(v.startswith('Complete —') for v in closing_verdicts(captured.out)) == 1
    assert captured.err == ''


def test_standalone_preparation_pins_the_accepted_reserve_for_each_command(tmp_path, monkeypatch):
    from daecore.cli.commands.models import cmd_models_prepare
    from daecore.config import load_config
    from daecore.inference.hardware import CUDA_PROVIDER
    from daecore.inference.memory_budget import pin_gpu_reserve_mb, reserve_bytes

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.setenv('DAECORE_VRAM_RESERVE_MB', '999')
    settings = tmp_path / 'daecore.toml'
    settings.write_bytes(b'schema_version = 2\n[resources]\ngpu_reserve_mb = 3\n')
    observed = []

    def prepare(_model):
        observed.append(reserve_bytes(CUDA_PROVIDER))
        settings.write_bytes(b'schema_version = 2\n[resources]\ngpu_reserve_mb = 7\n')
        assert load_config().resources.gpu_reserve_mb == 7
        assert reserve_bytes(CUDA_PROVIDER) == observed[-1]

    with ExitStack() as stack:
        embedder, _reranker, _classifier = _prepare_patches(stack)
        stack.enter_context(patch('daecore.config.load_config', wraps=load_config))
        embedder.side_effect = prepare
        assert cmd_models_prepare(argparse.Namespace()) == exit_codes.OK
        pin_gpu_reserve_mb(None)  # The next invocation represents a new CLI process.
        assert cmd_models_prepare(argparse.Namespace()) == exit_codes.OK
        pin_gpu_reserve_mb(None)  # The next invocation represents a new CLI process.
        (tmp_path / 'daecore.toml.last-valid').write_bytes(settings.read_bytes())
        settings.write_bytes(b'schema_version = 2\n[resources]\ngpu_reserve_mb = -1\n')
        assert cmd_models_prepare(argparse.Namespace()) == exit_codes.OK
        pin_gpu_reserve_mb(None)  # The next invocation represents a new CLI process.

    assert observed == [3 << 20, 7 << 20, 7 << 20]


def test_embedder_failure_fails_the_run_with_the_detail_and_retry(capsys):
    from daecore.cli.commands.models import cmd_models_prepare
    with ExitStack() as stack:
        embedder, reranker, _classifier = _prepare_patches(stack)
        embedder.side_effect = RuntimeError('network down')
        rc = cmd_models_prepare(argparse.Namespace())
    captured = capsys.readouterr()
    assert rc == exit_codes.FAILED
    assert '\u2717' in captured.out
    assert 'network down' in captured.out
    assert 'fix: daecore setup' in captured.out
    reranker.assert_not_called()
    assert captured.err == ''


def test_a_failed_role_is_handed_to_the_caller_with_its_cause(capsys):
    from daecore.cli.commands.models import cmd_models_prepare
    failures = []
    with ExitStack() as stack:
        embedder, _reranker, _classifier = _prepare_patches(stack)
        embedder.side_effect = RuntimeError('network down')
        rc = cmd_models_prepare(argparse.Namespace(), on_failure=failures.append)
    assert rc == exit_codes.FAILED
    assert [(outcome.role, outcome.state) for outcome in failures] == [('embedder', 'failed')]
    assert 'network down' in failures[0].detail
    # The caller closes with the fix, so the rows here carry none.
    out = capsys.readouterr().out
    assert 'network down' in out and 'fix:' not in out


@pytest.mark.usefixtures('classifier_installed')
def test_provider_unavailable_reranker_exits_degraded_not_ok(capsys):
    from daecore.cli.commands.models import cmd_models_prepare
    from daecore.inference.roles.lora_reranker import RerankerProviderUnavailable
    with ExitStack() as stack:
        _embedder, reranker, classifier = _prepare_patches(stack)
        stack.enter_context(patch('daecore.inference.providers.rerank_providers', lambda: ['CUDAExecutionProvider', 'CPUExecutionProvider']))
        reranker.side_effect = RerankerProviderUnavailable('no supported accelerator')
        rc = cmd_models_prepare(argparse.Namespace())
    out = capsys.readouterr().out
    assert rc == exit_codes.PARTIAL
    assert 'no supported accelerator' in out
    assert 'search ranks results without it' in out
    assert 'Complete' not in out
    assert 'Needs attention' in out
    # The documented reranker degradation must not stop the classifier.
    classifier.assert_called_once()


@pytest.mark.usefixtures('classifier_installed')
def test_hard_reranker_failure_is_failure_not_degradation(capsys):
    from daecore.cli.commands.models import cmd_models_prepare
    with ExitStack() as stack:
        _embedder, reranker, classifier = _prepare_patches(stack)
        reranker.side_effect = RuntimeError('graph refused to load')
        rc = cmd_models_prepare(argparse.Namespace())
    captured = capsys.readouterr()
    assert rc == exit_codes.FAILED
    assert 'graph refused to load' in captured.out
    assert 'fix: daecore setup' in captured.out
    # One shared orchestration: the same fault leaves the same disk state
    # whether setup or update prepared the models —
    # the classifier still stages behind a hard reranker failure.
    classifier.assert_called_once()


@pytest.mark.usefixtures('classifier_installed')
def test_classifier_staging_failure_is_warn_and_degraded_exit(capsys):
    """A classifier that cannot stage (network/checksum) is a visible WARN and
    an honest degraded exit — never a success shape — because facet stamping
    silently degrades to deterministic mode."""
    from daecore.cli.commands.models import cmd_models_prepare
    with ExitStack() as stack:
        _embedder, _reranker, classifier = _prepare_patches(stack)
        classifier.side_effect = RuntimeError('checksum mismatch')
        rc = cmd_models_prepare(argparse.Namespace())
    captured = capsys.readouterr()
    assert rc == exit_codes.PARTIAL
    assert '\u25b2' in captured.out
    assert 'labeling is degraded' in captured.out
    assert 'fix: daecore setup' in captured.out
    assert captured.err == ''


def test_release_model_mismatch_refuses_before_any_work(capsys):
    from daecore.cli.commands.models import cmd_models_prepare
    with ExitStack() as stack:
        stack.enter_context(patch(
            'daecore.config.load_config', return_value=_CONFIG,
        ))
        stack.enter_context(patch(
            'daecore.storage.index.model_policy.check_model_allowed',
            side_effect=ValueError("model 'evil/x' is not the release model"),
        ))
        embedder = stack.enter_context(patch(
            'daecore.inference.model_preparation.prepare_embedder',
        ))
        rc = cmd_models_prepare(argparse.Namespace())
    out = capsys.readouterr().out
    assert rc == exit_codes.FAILED
    embedder.assert_not_called()
    assert 'Model identity mismatch' in out
    assert 'fix: daecore status' in out


def test_connected_mode_stays_quiet_for_the_install_flow(capsys):
    from daecore.cli.commands.models import cmd_models_prepare
    with ExitStack() as stack:
        _prepare_patches(stack)
        rc = cmd_models_prepare(
            argparse.Namespace(config=None),
            config_override=_CONFIG,
            connected=True,
        )
    out = capsys.readouterr().out
    assert rc == exit_codes.OK
    assert '  Prepare models\n' not in out


# --- pre-transfer disclosure -------------------------------------------------

def _plan(transfers, free=1 << 40):
    from daecore.inference.model_preparation import PlannedTransfer, PreparePlan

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
    from daecore.cli.commands.models import cmd_models_prepare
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
    assert 'Embedder model' in out
    assert 'org/embed' in out
    assert '150 MiB to download' in out
    assert 'Classifier model' in out
    assert '2 artifacts' in out
    assert 'Transfer total' in out
    assert '230 MiB to download' in out
    assert 'free on the model volume' in out


def test_prepare_refuses_before_transfer_when_disk_is_short(capsys):
    from daecore.cli.commands.models import cmd_models_prepare
    plan = _plan(
        [('embedder', 'org/embed', ('model.onnx',), 150 << 20, 150 << 20)],
        free=10 << 20,
    )
    with ExitStack() as stack:
        embedder, reranker, classifier = _prepare_patches(stack, plan=plan)
        cleanup = stack.enter_context(patch(
            'daecore.artifact_cleanup.reclaim_space',
            return_value={'bytes_removed': 0, 'errors': ('runtime/old: in use',), 'deferred': 0},
        ))
        rc = cmd_models_prepare(argparse.Namespace())
    captured = capsys.readouterr()
    assert rc == exit_codes.FAILED
    # The daily cleanup runs first; the refusal then says how much to free.
    cleanup.assert_called_once()
    assert cleanup.call_args.kwargs == {'index_path': _CONFIG.index_path}
    assert 'no file data removed' in captured.out
    assert 'Cleanup incomplete' in captured.err and 'runtime/old: in use' in captured.err
    assert 'Not enough disk space' in captured.err
    assert 'nothing was downloaded' in captured.err
    assert 'free 291 MiB on the model volume, then run the command again' in captured.err
    embedder.assert_not_called()
    reranker.assert_not_called()
    classifier.assert_not_called()


def test_prepare_proceeds_when_the_daily_cleanup_frees_enough_space(capsys):
    from daecore.cli.commands.models import cmd_models_prepare
    transfers = [('embedder', 'org/embed', ('model.onnx',), 150 << 20, 150 << 20)]
    with ExitStack() as stack:
        embedder, _reranker, _classifier = _prepare_patches(stack)
        stack.enter_context(patch(
            'daecore.inference.model_preparation.preparation_plan',
            side_effect=[_plan(transfers, free=10 << 20), _plan(transfers, free=1 << 40)],
        ))
        stack.enter_context(patch(
            'daecore.artifact_cleanup.reclaim_space',
            return_value={'bytes_removed': 300 << 20, 'errors': (), 'deferred': 0},
        ))
        rc = cmd_models_prepare(argparse.Namespace())
    captured = capsys.readouterr()
    assert rc == exit_codes.OK
    assert 'removed 300 MiB of file data' in captured.out
    assert 'Not enough disk space' not in captured.err
    embedder.assert_called_once()


def test_the_disk_space_cleanup_runs_the_daily_owners_under_setup(tmp_path):
    """Setup's model step holds the authority the daily cleanup needs, and
    it reaches the configured index."""
    from daecore.artifact_cleanup import reclaim_space
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope

    index = tmp_path / 'indexes' / 'corpus.db'
    index.parent.mkdir()
    from tests._helpers.index_diagnostics import write_diagnostic

    rejected = write_diagnostic(index, 'rejected generation').primary
    orphan = private_mkdir(tmp_path / 'work' / ('snapshot-' + 'a' * 32))
    diagnostics = tmp_path / 'update-errors'
    diagnostics.mkdir()
    logs = [diagnostics / f'failure-{number:020d}.log' for number in range(7)]
    for number, log in enumerate(logs):
        log.write_text(f'failure {number}')
    with operation_scope('daecore.cli.install', initiator=Initiator.CLI):
        report = reclaim_space(tmp_path, index_path=index)
    assert report['errors'] == ()
    assert not rejected.exists() and not orphan.exists()
    assert set(diagnostics.glob('*.log')) == set(logs[-5:])
    assert (tmp_path / 'prune_audit.jsonl').stat().st_size > 0


def test_prepare_refuses_unknown_sizes_and_space_before_download(capsys):
    from daecore.cli.commands.models import cmd_models_prepare
    plan = _plan(
        [('embedder', 'org/embed', (), None, None)],
        free=None,
    )
    with ExitStack() as stack:
        embedder, _reranker, _classifier = _prepare_patches(stack, plan=plan)
        rc = cmd_models_prepare(argparse.Namespace())
    captured = capsys.readouterr()
    assert rc == exit_codes.FAILED
    assert 'download size unknown' in captured.out
    assert 'total download size unknown' in captured.out
    assert 'free disk space unknown' in captured.out
    assert 'Cannot establish disk capacity' in captured.err
    embedder.assert_not_called()


def test_prepare_mixed_unknown_size_keeps_known_totals_and_the_refusal(capsys):
    # One size-unknown role must not erase the known gigabytes or turn off
    # the disk guard: the known bytes are a lower bound, so they alone can
    # prove the shortfall.
    from daecore.cli.commands.models import cmd_models_prepare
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
    assert 'Not enough disk space' in captured.err
    assert 'requires at least' in captured.err
    embedder.assert_not_called()
    reranker.assert_not_called()
    classifier.assert_not_called()


def test_prepare_mixed_unknown_size_does_not_treat_a_lower_bound_as_a_fit(capsys):
    from daecore.cli.commands.models import cmd_models_prepare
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
    captured = capsys.readouterr()
    assert rc == exit_codes.FAILED
    assert '150 MiB to download plus an unknown remainder' in captured.out
    assert 'Cannot establish disk capacity' in captured.err
    embedder.assert_not_called()


def test_prepare_shows_no_transfer_rows_when_everything_is_verified(capsys):
    from daecore.cli.commands.models import cmd_models_prepare
    with ExitStack() as stack:
        _prepare_patches(stack)
        rc = cmd_models_prepare(argparse.Namespace())
    out = capsys.readouterr().out
    assert rc == exit_codes.OK
    assert 'Transfer total' not in out
    assert 'Not enough disk space' not in out
