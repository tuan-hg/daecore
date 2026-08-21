"""`daecore models status` / `daecore models prepare` command behavior.

Status must be read-only, offline, and honest about "verified"; prepare must
map full readiness, supported degradation, and failure onto exits 0/4/1 and
never render a success shape over a failed component. Prepare probes every
role on every run — byte verification never substitutes for the functional
probe, so the warm-era early return that left the classifier unstaged behind
cached siblings cannot come back.
"""
from __future__ import annotations

import argparse
import json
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
from daecore.inference.model.status import RoleStatus  # noqa: E402

_CONFIG = SimpleNamespace(
    embedder_model='Alibaba-NLP/gte-modernbert-base',
    reranker_model='daecore/gte-reranker-modernbert',
)


def _verified(role: str, model: str) -> RoleStatus:
    return RoleStatus(
        role=role, model_id=model, posture='managed', ready=True,
        state='verified', hf_repo='org/x', revision='a' * 40,
        location=f'C:/models/{role}',
        expected_download_bytes=100, expected_installed_bytes=100,
    )


def _missing(role: str, model: str) -> RoleStatus:
    return RoleStatus(
        role=role, model_id=model, posture='managed', ready=False,
        state='missing', hf_repo='org/x', revision='a' * 40,
        location=f'C:/models/{role}',
        expected_download_bytes=150_000_000, expected_installed_bytes=150_000_000,
    )


def _not_applicable(role: str, model: str) -> RoleStatus:
    return RoleStatus(
        role=role, model_id=model, posture='managed', ready=False,
        state='not-applicable', applicable=False, hf_repo='org/x',
        revision='a' * 40,
        detail='no supported accelerator; search serves fusion order',
    )


def _custom(role: str, model: str, *, present: bool = True) -> RoleStatus:
    return RoleStatus(
        role=role, model_id=model, posture='custom', ready=present,
        state='present' if present else 'missing', location='C:/byo',
    )


def _status_patches(stack, records):
    stack.enter_context(patch(
        'daecore.cli.retrieval_commands._load_config', return_value=_CONFIG,
    ))
    stack.enter_context(patch(
        'daecore.inference.model.status.model_role_statuses',
        return_value=tuple(records),
    ))


def _prepare_patches(stack):
    stack.enter_context(patch(
        'daecore.cli.retrieval_commands._load_config', return_value=_CONFIG,
    ))
    stack.enter_context(patch('daecore.storage._check_model_allowed'))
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
    return embedder, reranker, classifier


# --- models status ----------------------------------------------------------

def test_status_json_uses_the_contracted_envelope(capsys):
    from daecore.cli.models_commands import cmd_models_status
    records = (
        _verified('embedder', _CONFIG.embedder_model),
        _not_applicable('reranker', _CONFIG.reranker_model),
        _missing('classifier', 'daecore/classifier'),
    )
    with ExitStack() as stack:
        _status_patches(stack, records)
        rc = cmd_models_status(argparse.Namespace(json=True))
    captured = capsys.readouterr()
    assert rc == exit_codes.DRIFT
    payload = json.loads(captured.out)
    assert payload['ok'] is True
    assert payload['schema_version'] == 1
    roles = {row['role']: row for row in payload['roles']}
    assert roles['embedder']['state'] == 'verified'
    assert roles['embedder']['revision'] == 'a' * 40
    assert roles['reranker']['applicable'] is False
    assert roles['classifier']['expected_download_bytes'] == 150_000_000


def test_status_human_output_never_calls_custom_bundles_verified(capsys):
    from daecore.cli.models_commands import cmd_models_status
    records = (
        _custom('embedder', 'daecore/bge-base-lora'),
        _verified('reranker', _CONFIG.reranker_model),
        _missing('classifier', 'daecore/classifier'),
    )
    with ExitStack() as stack:
        _status_patches(stack, records)
        rc = cmd_models_status(argparse.Namespace(json=False))
    out = capsys.readouterr().out
    assert rc == exit_codes.DRIFT
    assert 'unverified' in out          # the custom bundle row says so
    assert 'verified at' in out         # the managed verified row says so
    assert 'fix: daecore models prepare' in out  # the missing classifier


def test_status_renders_an_unservable_custom_bundle_as_incomplete(capsys):
    """An override dir that exists but cannot load must not read as ready —
    every stamp would silently be deterministic while status said present."""
    from daecore.cli.models_commands import cmd_models_status
    records = (
        _verified('embedder', _CONFIG.embedder_model),
        _verified('reranker', _CONFIG.reranker_model),
        RoleStatus(
            role='classifier', model_id='daecore/classifier', posture='custom',
            ready=False, state='incomplete', location='C:/byo',
            detail='does not resolve to a servable classifier bundle; '
                   'facet stamping degrades to deterministic mode',
        ),
    )
    with ExitStack() as stack:
        _status_patches(stack, records)
        rc = cmd_models_status(argparse.Namespace(json=False))
    out = capsys.readouterr().out
    assert rc == exit_codes.DRIFT
    assert 'custom bundle incomplete' in out
    assert 'servable' in out


def test_status_download_estimate_covers_only_the_missing_artifacts(capsys):
    # One small missing file must not render as the whole manifest's total.
    from daecore.cli.models_commands import cmd_models_status
    incomplete = RoleStatus(
        role='embedder', model_id=_CONFIG.embedder_model, posture='managed',
        ready=False, state='incomplete', hf_repo='org/x', revision='a' * 40,
        location='C:/models/embedder',
        expected_download_bytes=150_000_000, expected_installed_bytes=150_000_000,
        missing_download_bytes=1_184, missing=('config.json',),
    )
    records = (
        incomplete,
        _verified('reranker', _CONFIG.reranker_model),
        _verified('classifier', 'daecore/classifier'),
    )
    with ExitStack() as stack:
        _status_patches(stack, records)
        rc = cmd_models_status(argparse.Namespace(json=False))
    out = capsys.readouterr().out
    assert rc == exit_codes.DRIFT
    assert 'up to 0 MiB to download' in out   # 1,184 bytes, not 143 MiB
    assert '143 MiB' not in out


def test_status_renders_an_uninspectable_provider_chain_as_unknown(capsys):
    from daecore.cli.models_commands import cmd_models_status
    records = (
        _verified('embedder', _CONFIG.embedder_model),
        RoleStatus(
            role='reranker', model_id=_CONFIG.reranker_model, posture='managed',
            ready=False, state='unknown', hf_repo='org/x', revision='a' * 40,
            detail='provider state could not be inspected; '
                   'the reranker is still required',
        ),
        _verified('classifier', 'daecore/classifier'),
    )
    with ExitStack() as stack:
        _status_patches(stack, records)
        rc = cmd_models_status(argparse.Namespace(json=False))
    out = capsys.readouterr().out
    assert rc == exit_codes.DRIFT
    assert 'still required' in out
    assert 'to download' not in out  # no honest byte estimate exists


def test_status_failure_is_one_honest_error_envelope(capsys):
    from daecore.cli.models_commands import cmd_models_status
    with ExitStack() as stack:
        stack.enter_context(patch(
            'daecore.cli.retrieval_commands._load_config',
            side_effect=RuntimeError('authority unreadable'),
        ))
        rc = cmd_models_status(argparse.Namespace(json=True))
    captured = capsys.readouterr()
    assert rc == exit_codes.FAILED
    payload = json.loads(captured.out)
    assert payload['ok'] is False
    assert 'authority unreadable' in payload['error']


# --- models prepare ---------------------------------------------------------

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


def test_disallowed_model_refuses_before_any_work(capsys):
    from daecore.cli.models_commands import cmd_models_prepare
    with ExitStack() as stack:
        stack.enter_context(patch(
            'daecore.cli.retrieval_commands._load_config', return_value=_CONFIG,
        ))
        stack.enter_context(patch(
            'daecore.storage._check_model_allowed',
            side_effect=ValueError("model 'evil/x' is not in the allow-list"),
        ))
        embedder = stack.enter_context(patch(
            'daecore.inference.model.prepare.prepare_embedder',
        ))
        rc = cmd_models_prepare(argparse.Namespace())
    out = capsys.readouterr().out
    assert rc == exit_codes.FAILED
    embedder.assert_not_called()
    assert 'model not allowed' in out
    assert 'fix: daecore reports stats' in out


def test_models_verbs_skip_dispatch_housekeeping():
    # `status` is contracted read-only and `prepare` runs inside install and
    # update flows — neither may execute the dispatch-time forget sweep's
    # durable deletions or the drift-snapshot write as a side effect.
    from daecore.cli.parser import build_parser
    for verb in ('status', 'prepare'):
        args = build_parser().parse_args(['models', verb])
        assert args._skip_autonomous_housekeeping is True, verb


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
