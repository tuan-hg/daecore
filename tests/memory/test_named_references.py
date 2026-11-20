"""Written names are exact candidates, never absence verdicts."""
import pytest

from daecore.named_references import extract_names


def names(text):
    return {item.value: item.kinds for item in extract_names(text)}


@pytest.mark.parametrize(('text', 'expected'), [
    ('Update src/worker.py:42 and src\\worker.py.', {'src/worker.py': {'path'}}),
    ('Use `docs/My Guide.md`.', {'docs/My Guide.md': {'path'}}),
    ('Check `C:\\projects\\work\\src\\Main.py`.', {'C:/projects/work/src/Main.py': {'path'}}),
    ('Call `process()` with --dry-run=true.', {'process': {'identifier'}, '--dry-run': {'flag'}}),
    ('Use `worker` and `Makefile`.', {'worker': {'identifier'}, 'Makefile': {'filename'}}),
    ('Set retry_count on WorkerPool.', {'retry_count': {'identifier'}, 'WorkerPool': {'identifier'}}),
    ('Read config.toml and .gitignore.', {'config.toml': {'filename'}, '.gitignore': {'filename'}}),
    ('Use package.worker and HTTPServer.', {'package.worker': {'filename', 'identifier'}, 'HTTPServer': {'identifier'}}),
    ('Read ./scripts/run and ../src/main.py.', {'scripts/run': {'path'}, '../src/main.py': {'path'}}),
    ('See [guide](docs/guide.md#Usage).', {'docs/guide.md': {'path'}}),
    ('The setting uses `--max-items`.', {'--max-items': {'flag'}}),
    ('Set --log.level=debug with --8bit.', {'--log.level': {'flag'}, '--8bit': {'flag'}}),
    ('Edit src/app/[id]/page.tsx.', {'src/app/[id]/page.tsx': {'path'}}),
    ('Edit src/app/(group)/page.tsx.', {'src/app/(group)/page.tsx': {'path'}}),
    ('Read (src/worker.py).', {'src/worker.py': {'path'}}),
    ('Read (src/worker.py, then the caller).', {'src/worker.py': {'path'}}),
    ('Read (src/worker.py L114-150).', {'src/worker.py': {'path'}}),
    ('Read (src/worker.py:128-135).', {'src/worker.py': {'path'}}),
    ('Read src/worker.py:42:3-48:7.', {'src/worker.py': {'path'}}),
    # A colon after a path in prose introduces what follows; it is not part of the path.
    ('See src/worker.py: it holds the loop.', {'src/worker.py': {'path'}}),
    ('The loop (src/worker.py): one record per round.', {'src/worker.py': {'path'}}),
    ('Open C:/projects/work/src/Main.py: the entry point.', {'C:/projects/work/src/Main.py': {'path'}}),
    ('Read src/worker.py:42: the loop.', {'src/worker.py': {'path'}}),
    ('See [the loop](src/worker.py): one record per round.', {'src/worker.py': {'path'}}),
    ('Run tests/test_x.py::Case: it fails.', {'tests/test_x.py': {'path'}}),
    # A file name can hold a colon: code and a link target in angle brackets keep it, and a run of colons that
    # is no complete selector stays part of its path.
    ('Use `cat ./build/report:`.', {'build/report:': {'path'}}),
    ('```sh\ncat ./build/report:\n```', {'build/report:': {'path'}}),
    ('See [artifact](<./build/report:>).', {'build/report:': {'path'}}),
    ('Run ./tests/test_x.py::Case:: now.', {'tests/test_x.py::Case::': {'path'}}),
    ('Read `(group)/worker.py` and `"(literal/file.py"`.',
     {'(group)/worker.py': {'path'}, '(literal/file.py': {'path'}}),
    ('Remove src/worker.py.', {'src/worker.py': {'path'}}),
    ('Read config.json, model.7z and `response.json()`.',
     {'config.json': {'filename'}, 'model.7z': {'filename'}, 'response.json': {'identifier'}}),
    ('Read café.py and src/記録.json; call `données`.',
     {'café.py': {'filename'}, 'src/記録.json': {'path'}, 'données': {'identifier'}}),
    ('Use `python src/old_worker.py --dry-run`.',
     {'src/old_worker.py': {'path'}, '--dry-run': {'flag'}}),
    ('Use `python src/old_worker.py`.', {'src/old_worker.py': {'path'}}),
    ('Use `Python.exe src/old_worker.py`.',
     {'Python.exe': {'filename'}, 'src/old_worker.py': {'path'}}),
    ('Use `"python.exe" src/old_worker.py`.',
     {'python.exe': {'filename'}, 'src/old_worker.py': {'path'}}),
    ('Use `cat src/old_worker.py`.', {'src/old_worker.py': {'path'}}),
    ('Use `sed -i src/old_worker.py`.', {'src/old_worker.py': {'path'}}),
    ('Use `poetry run src/old_worker.py`.', {'src/old_worker.py': {'path'}}),
    ('Use `custom-tool src/old_worker.py`.', {'src/old_worker.py': {'path'}}),
    ('Use `*.py config.json`.', {'config.json': {'filename'}}),
    ('Use `cp "src/My Worker.py" backup.py`.', {'src/My Worker.py': {'path'}, 'backup.py': {'filename'}}),
    ('Call `process(config)`.', {'process': {'identifier'}}),
    ('Read `cache.get(key).old_name` and `.env`.',
     {'cache.get': {'identifier'}, 'old_name': {'identifier'}, '.env': {'filename'}}),
    ('Read `records[0].old_name`.', {'records': {'identifier'}, 'old_name': {'identifier'}}),
    ('Read `client.get(url).status_code`.', {'client.get': {'identifier'}, 'status_code': {'identifier'}}),
    ('Read `configs[0].env`.', {'configs': {'identifier'}, 'env': {'identifier'}}),
    ('Read `"configs[0].env"`.', {'configs[0].env': {'filename'}}),
    ('Read `src/configs[0].env`.', {'src/configs[0].env': {'path'}}),
    ('Set `--config=dev.toml`.', {'--config': {'flag'}, 'dev.toml': {'filename'}}),
    ('Use `python "src/My Worker.py" --dry-run`.',
     {'src/My Worker.py': {'path'}, '--dry-run': {'flag'}}),
    ('Use `typing.IO` and `example.com`.',
     {'typing.IO': {'filename', 'identifier'}, 'example.com': {'filename', 'identifier'}}),
])
def test_exact_written_candidates(text, expected):
    assert names(text) == expected


@pytest.mark.parametrize('text', [
    'The worker processes items with a retry count.',
    'Read/write, client/server and TCP/UDP are prose alternatives.',
    'A date of 2026-10-31, a ratio of 1/2, and version 1.2.3.',
    'https://example.com/src/old_module.py?flag=--old-flag',
    '`https://example.com/MyAPI` and www.example.org/old_file.py',
    'Contact user_name@example.com or read example.com/OldAPI.',
    'Read src/*.py and lib/**/worker.py before changing anything.',
    '_ This is ordinary prose. __',
    'Ignore .env* files and *.py patterns.',
    'Ignore `.env*` and `*.py` patterns.',
])
def test_prose_and_web_addresses_do_not_supply_names(text):
    assert extract_names(text) == ()


def test_names_keep_case_and_do_not_repeat_path_components():
    assert names('`src/foo.py` src\\foo.py and `src/Foo.py`') == {
        'src/foo.py': {'path'}, 'src/Foo.py': {'path'},
    }


def test_ambiguous_spelling_is_one_name_and_results_are_deterministic():
    first = extract_names('worker.run `worker.run` worker.run --last --first')
    second = extract_names('--first worker.run --last')
    assert first == second
    assert [item.value for item in first] == ['--first', '--last', 'worker.run']


def test_extraction_does_not_shorten_a_name_to_a_different_identifier():
    value = 'very_' + 'long' * 2000
    assert names(f'Use `{value}`.') == {value: {'identifier'}}


@pytest.mark.parametrize(('text', 'expected'), [
    # A Daecore record id is an evidence address; written as a call or index it is code.
    ('Read mem_72b147aaec3ecb83, `imp_7b0ee9ca363e937a` and corr_9bc0c758.', {}),
    ('Call `mem_72b147aaec3ecb83()` or `doc_19200983c041f7b9[0]`.',
     {'mem_72b147aaec3ecb83': {'identifier'}, 'doc_19200983c041f7b9': {'identifier'}}),
    ('A short id needs eight digits: mem_72b1 stays a code name.', {'mem_72b1': {'identifier'}}),
    # A call or an index outside inline code is code too, and makes the spelling code throughout the text.
    ('Call HTTPs(42), mem_deadbeef(x) and doc_12345678[0].',
     {'HTTPs': {'identifier'}, 'mem_deadbeef': {'identifier'}, 'doc_12345678': {'identifier'}}),
    ('`mem_72b147aaec3ecb83` is what mem_72b147aaec3ecb83(x) returns.', {'mem_72b147aaec3ecb83': {'identifier'}}),
    # Capitals with a plural s are prose; inline code, calls and code blocks keep them.
    ('Two WARNs, three FAILs and the RFCs.', {}),
    ('Count `WARNs` and call `check(FAILs)`.', {'WARNs': {'identifier'}, 'FAILs': {'identifier'}, 'check': {'identifier'}}),
    ('```python\nHTTPs = 3\nx = mem_72b147aaec3ecb83\n```\nThen two WARNs.', {'HTTPs': {'identifier'}}),
    ('An unclosed block:\n~~~\nFAILs = 1', {'FAILs': {'identifier'}}),
    # A test selector names the file before it, however its parameters are spelled; text that cannot be
    # a selector stays part of its path.
    ('Run `tests/memory/test_x.py::TestCase::test_case[a-1]` and tests/y.py::test_y.',
     {'tests/memory/test_x.py': {'path'}, 'tests/y.py': {'path'}}),
    ('Run test_x.py::test_case[param.json], test_y.py::test_case[a/b.json] and `test_z.py::test_z`.',
     {'test_x.py': {'filename'}, 'test_y.py': {'filename'}, 'test_z.py': {'filename'}}),
    ('Read `src/x.py::draft/real.py`.', {'src/x.py::draft/real.py': {'path'}}),
])
def test_record_ids_prose_plurals_and_test_selectors(text, expected):
    assert names(text) == expected


def test_inline_code_with_an_expression_keeps_only_its_shaped_names():
    assert names('Use `result = worker.send(item, retry_count)`') == {
        'worker.send': {'identifier'}, 'retry_count': {'identifier'},
    }
