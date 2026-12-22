"""The files a text names are exact candidates, never verdicts that one is missing."""
import pytest

from daecore.named_references import extract_names


def names(text):
    return {item.value: item.kinds for item in extract_names(text)}


@pytest.mark.parametrize(('text', 'expected'), [
    ('Update src/worker.py:42 and src\\worker.py.', {'src/worker.py': {'path'}}),
    ('Use `docs/My Guide.md`.', {'docs/My Guide.md': {'path'}}),
    ('Check `C:\\projects\\work\\src\\Main.py`.', {'C:/projects/work/src/Main.py': {'path'}}),
    ('Use `worker` and `Makefile`.', {'Makefile': {'filename'}}),
    ('Read config.toml and .gitignore.', {'config.toml': {'filename'}, '.gitignore': {'filename'}}),
    ('Read ./scripts/run and ../src/main.py.', {'scripts/run': {'path'}, '../src/main.py': {'path'}}),
    ('See [guide](docs/guide.md#Usage).', {'docs/guide.md': {'path'}}),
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
    ('Read `(group)/worker.py` and `"(literal/file.py"`.', {'(group)/worker.py': {'path'}, '(literal/file.py': {'path'}}),
    ('Remove src/worker.py.', {'src/worker.py': {'path'}}),
    ('Read config.json, model.7z and `response.json()`.', {'config.json': {'filename'}, 'model.7z': {'filename'}}),
    ('Read café.py and src/記録.json; call `données`.', {'café.py': {'filename'}, 'src/記録.json': {'path'}}),
    ('Use `python src/old_worker.py --dry-run`.', {'src/old_worker.py': {'path'}}),
    ('Use `python src/old_worker.py`.', {'src/old_worker.py': {'path'}}),
    ('Use `Python.exe src/old_worker.py`.', {'Python.exe': {'filename'}, 'src/old_worker.py': {'path'}}),
    ('Use `"python.exe" src/old_worker.py`.', {'python.exe': {'filename'}, 'src/old_worker.py': {'path'}}),
    ('Use `cat src/old_worker.py`.', {'src/old_worker.py': {'path'}}),
    ('Use `sed -i src/old_worker.py`.', {'src/old_worker.py': {'path'}}),
    ('Use `poetry run src/old_worker.py`.', {'src/old_worker.py': {'path'}}),
    ('Use `custom-tool src/old_worker.py`.', {'src/old_worker.py': {'path'}}),
    ('Use `*.py config.json`.', {'config.json': {'filename'}}),
    ('Read my-data.parquet, store.enc and `py.typed`.',
     {'my-data.parquet': {'filename'}, 'store.enc': {'filename'}, 'py.typed': {'filename'}}),
    # One spelling can be a path in one place and a bare name in another.
    ('Read ./config.toml and `config.toml`.', {'config.toml': {'filename', 'path'}}),
    ('Use `cp "src/My Worker.py" backup.py`.', {'src/My Worker.py': {'path'}, 'backup.py': {'filename'}}),
    ('Read `cache.get(key).old_name` and `.env`.', {'.env': {'filename'}}),
    ('Read `"configs[0].env"`.', {'configs[0].env': {'filename'}}),
    ('Read `src/configs[0].env`.', {'src/configs[0].env': {'path'}}),
    ('Set `--config=dev.toml`.', {'dev.toml': {'filename'}}),
    ('Use `python "src/My Worker.py" --dry-run`.', {'src/My Worker.py': {'path'}}),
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


@pytest.mark.parametrize('text', [
    'Call `process()` with --dry-run=true, set retry_count on WorkerPool and use HTTPServer.',
    'Use `worker`, `données`, package.worker, `typing.IO` and `os.replace`.',
    'Set --log.level=debug, `--max-items` and --8bit.',
    # What follows a call or an index is an attribute, whatever ending it resembles.
    'Read `response.json()`, `cache.get(key).old_name`, `records[0].old_name` and `configs[0].env`.',
    '`result = worker.send(item, retry_count)`',
    '```python\nHTTPs = 3\nvalue = os.path\n```',
    # Record ids are evidence addresses.
    'Read mem_72b147aaec3ecb83, `imp_7b0ee9ca363e937a` and corr_9bc0c758.',
])
def test_code_options_and_record_ids_name_no_file(text):
    assert extract_names(text) == ()


def test_a_name_is_found_once_and_results_are_deterministic():
    first = extract_names('worker.py `worker.py` worker.py a.py')
    assert first == extract_names('a.py worker.py')
    assert [item.value for item in first] == ['a.py', 'worker.py']


def test_a_long_name_is_never_shortened():
    value = 'very_' + 'long' * 2000 + '.py'
    assert names(f'Use `{value}`.') == {value: {'filename'}}


@pytest.mark.parametrize(('text', 'expected'), [
    # A test selector names the file before it, however its parameters are spelled; text that cannot be
    # a selector stays part of its path.
    ('Run `tests/memory/test_x.py::TestCase::test_case[a-1]` and tests/y.py::test_y.',
     {'tests/memory/test_x.py': {'path'}, 'tests/y.py': {'path'}}),
    ('Run test_x.py::test_case[param.json], test_y.py::test_case[a/b.json] and `test_z.py::test_z`.',
     {'test_x.py': {'filename'}, 'test_y.py': {'filename'}, 'test_z.py': {'filename'}}),
    ('Read `src/x.py::draft/real.py`.', {'src/x.py::draft/real.py': {'path'}}),
])
def test_a_test_selector_names_its_file(text, expected):
    assert names(text) == expected
