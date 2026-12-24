"""One row says what happens to a model, from the first byte to its result, and never more than happened."""
from __future__ import annotations

import contextlib
import functools
import hashlib
import io
import sys

import huggingface_hub
import pytest

from daecore import term
from daecore.inference.failures import AcceleratorError, FailureEvidence
from daecore.inference.model.hub_transfer import CONNECTING, NO_CONNECTION, TransferState
from daecore.inference.model_preparation import RolePrepareOutcome
from daecore.inference.model_progress import model_preparation_observer
from daecore.relay_support.protocol import MODEL_REPAIR_COMMAND
from tests._helpers.model_host import BODY, FILE, REPO, REVISION, model_host

MIB = 1 << 20


@pytest.mark.parametrize('failure', [None, RuntimeError('interrupted preparation')])
def test_missing_preparation_outcome_never_renders_ready(capsys, failure):
    observer = model_preparation_observer(rerun='daecore update')
    if failure is None:
        with observer('reranker', 'model id'):
            pass
    else:
        with pytest.raises(RuntimeError, match='interrupted preparation'):
            with observer('reranker', 'model id') as report:
                report(RolePrepareOutcome('reranker', 'ready', 'stale outcome'))
                raise failure
    output = capsys.readouterr().out
    assert 'Reranker not ready' in output
    assert 'preparation did not complete' in output
    assert 'stale outcome' not in output


@pytest.mark.parametrize('failure', [None, ValueError('model preparation failed'), KeyboardInterrupt()])
def test_final_output_failure_preserves_work_failure(monkeypatch, failure):
    class BrokenVerdict(io.StringIO):
        broken = False

        def write(self, text):
            if self.broken:
                raise OSError('terminal failed')
            return super().write(text)

    stream = BrokenVerdict()
    monkeypatch.setattr(sys, 'stdout', stream)
    observer = model_preparation_observer(rerun='daecore update')
    expected = type(failure) if failure is not None else OSError
    with pytest.raises(expected) as result:
        with observer('reranker', 'model id') as report:
            report(RolePrepareOutcome('reranker', 'ready', 'model ready'))
            stream.broken = True
            if failure is not None:
                raise failure
    if failure is not None:
        assert result.value is failure
    else:
        assert str(result.value) == 'terminal failed'


def test_a_refused_folder_closes_its_row_with_the_path_and_fix(capsys):
    observer = model_preparation_observer(rerun=MODEL_REPAIR_COMMAND)
    with observer('embedder', 'model id') as report:
        report(RolePrepareOutcome('embedder', 'failed', "Another account can change files in Daecore's model folder",
                                  'C:/models/managed', "remove other accounts' write access to that folder"))
    lines = [line.strip() for line in capsys.readouterr().out.splitlines()]
    assert lines[0].startswith('\u2717 Embedding model not ready')
    assert 'C:/models/managed' in lines
    assert (f"fix: remove other accounts' write access to that folder, then run {MODEL_REPAIR_COMMAND}"
            in lines)


@pytest.fixture
def row(monkeypatch):
    """The changes a model's row asks for, in order."""
    changes = []

    class _Task:
        def become(self, label, detail=None):
            changes.append((label, detail))

        def measure(self, done, total, **options):
            changes.append((done // MIB, total // MIB, options['note'], options['remote']))

        def stop(self, status='ok', **result):
            changes.append((status, {name: value for name, value in result.items() if value}))

    monkeypatch.setattr(term, 'task', lambda label, **_options: contextlib.nullcontext(_Task()))
    return changes


@pytest.mark.parametrize('in_flow', [False, True], ids=['alone', 'in-a-flow'])
def test_a_waiting_check_says_so_on_its_row_until_its_outcome(row, capsys, in_flow):
    """Every real caller prepares models inside a command's flow, which keeps only lasting rows in captured output."""
    observer = model_preparation_observer(rerun='daecore setup')
    refusal = AcceleratorError(
        'gpu_memory_insufficient', provider='CPUExecutionProvider', operation='batch admission',
        evidence=FailureEvidence(stage='admission', scope='request',
                                 available_bytes=340_787_200, required_bytes=452_984_832))
    flow = term.lifecycle('Setting up', stream=sys.stdout) if in_flow else contextlib.nullcontext()
    with flow, observer('reranker', 'model id') as report:
        report.waiting(refusal)
        report.waiting(refusal)
        report(RolePrepareOutcome('reranker', 'failed', 'not enough free memory: needs 432 MiB, 325 MiB free',
                                  remedy='close other programs that use memory'))
    assert row == [
        ('Testing the reranker', 'waiting for free memory \u00b7 325/432 MiB'),
        ('Testing the reranker', 'waiting for free memory \u00b7 325/432 MiB'),
        ('fail', {'label': 'Reranker not ready', 'detail': 'not enough free memory: needs 432 MiB, 325 MiB free',
                  'fix': 'close other programs that use memory, then run daecore setup'}),
    ]
    # Captured output has no live row, so the wait is announced once in it.
    assert capsys.readouterr().out.count('Waiting for free memory') == 1


def test_a_download_shows_its_bytes_then_the_test_then_what_arrived(row):
    total = 433 * MIB
    with model_preparation_observer(rerun='daecore update')('embedder', 'model id') as report:
        for state in (TransferState(0, total, 0, CONNECTING), TransferState(0, total, 0, '', True),
                      TransferState(210 * MIB, total, 210 * MIB, '', True),
                      TransferState(210 * MIB, total, 210 * MIB, NO_CONNECTION, True), TransferState(total, total, total)):
            report.transfer(state)
        report(RolePrepareOutcome('embedder', 'ready', 'model id'))
    downloading = 'Downloading the embedding model'
    assert row == [
        (downloading, 'connecting'),
        (downloading, None), (0, 433, '', True),
        (downloading, None), (210, 433, '', True),
        (downloading, None), (210, 433, 'no connection', True),
        ('Testing the embedding model', None),
        ('ok', {'label': 'Embedding model ready', 'detail': '433 MiB downloaded', 'lasting': True}),
    ]


def test_a_model_whose_files_are_here_is_only_tested(row):
    with model_preparation_observer(rerun='daecore update')('reranker', 'model id') as report:
        report(RolePrepareOutcome('reranker', 'ready', 'model id'))
    assert row == [('ok', {'label': 'Reranker ready'})]


@pytest.mark.parametrize(('state', 'outcome', 'status', 'label'), [
    (TransferState(5, 9, 5), 'failed', 'fail', 'Reranker not downloaded'),
    (TransferState(9, 9, 9), 'failed', 'fail', 'Reranker not ready'),
    (None, 'degraded', 'warn', 'Reranker not used'),
])
def test_a_model_that_is_not_ready_says_which_part_failed(row, state, outcome, status, label):
    with model_preparation_observer(rerun='daecore update')('reranker', 'model id') as report:
        if state is not None:
            report.transfer(state)
        report(RolePrepareOutcome('reranker', outcome, 'why', remedy='do this'))
    assert row[-1] == (status, {'label': label, 'detail': 'why', 'fix': 'do this, then run daecore update'})


def test_a_late_report_never_repaints_a_row_that_ended(row):
    """An interrupted download's own thread can still report after the row has closed."""
    with pytest.raises(KeyboardInterrupt), model_preparation_observer(rerun='daecore update')('reranker', 'id') as report:
        raise KeyboardInterrupt
    report.transfer(TransferState(1, 9, 1))
    assert row == [('interrupted', {})]


def test_a_real_download_leaves_one_row_and_its_test_starts_after_the_last_byte(tmp_path, monkeypatch, capfd):
    """The whole way from the library to captured output: the bundle arrives, and nothing but Daecore writes."""
    from daecore.inference.model.assets import ArtifactFile, ManagedBundle
    from daecore.inference.model.staging import stage_managed_bundle

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
    monkeypatch.setattr('daecore.inference.model.hub_transfer._PAUSE_SECONDS', 0.0)
    item = ArtifactFile(FILE, FILE, hashlib.sha256(BODY).hexdigest(), len(BODY))
    bundle = ManagedBundle('example', REPO, REVISION, (item,))
    download = huggingface_hub.hf_hub_download
    with model_host() as host, model_preparation_observer(rerun='daecore update')('embedder', 'model id') as report:
        host.drops = 1
        monkeypatch.setattr(huggingface_hub, 'hf_hub_download', functools.partial(download, endpoint=host.url))
        assert (stage_managed_bundle(bundle) / FILE).read_bytes() == BODY
        report(RolePrepareOutcome('embedder', 'ready', 'model id'))
    written = capfd.readouterr()
    assert written.err == ''
    [line] = written.out.splitlines()
    assert line.strip().startswith('Embedding model ready')
    assert line.endswith('24 MiB downloaded')
