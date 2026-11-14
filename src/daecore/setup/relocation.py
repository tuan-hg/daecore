"""Owned host launch paths carried by the home-relocation transaction."""
from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import tomllib
from dataclasses import dataclass, replace
from pathlib import Path

from daecore.file_read import read_bounded_regular
from daecore.relay_support import home_location
from daecore.setup.merge.types import MergeAction, SetupError, require_setup_write_authority
from daecore.setup.record import declared_targets, read_record


@dataclass(frozen=True)
class HostPathChange:
    path: Path
    before: bytes
    after: bytes


def _targets() -> frozenset[Path]:
    return frozenset(item.target_path for item in (*declared_targets(), *read_record()))


def _text_mentions(text: str, root: Path) -> bool:
    """Conservatively keep references embedded in prose or shell commands."""
    text = text.replace('\\\\', '/').replace('\\', '/')
    prefix = str(root).replace('\\', '/').rstrip('/')
    if os.name == 'nt':
        text, prefix = text.casefold(), prefix.casefold()
    # Declared host formats quote path values. Match the whole value or a
    # descendant, never a similarly named sibling such as home-previous.
    return re.search(re.escape(prefix) + r'''(?=$|[/\r\n"'])''', text) is not None


def _mentions(body: bytes, root: Path, *, path: Path) -> bool:
    text = body.decode('utf-8')
    from daecore.setup.merge.syntax import syntax_for_suffix

    syntax = syntax_for_suffix(path.suffix)
    if syntax is None and path.suffix != '.toml':
        return _text_mentions(text, root)
    document = tomllib.loads(text) if syntax is None else syntax.loads(text)
    resolved_root = root.resolve()
    pending = [('', document)]
    while pending:
        key, value = pending.pop()
        setting = key.upper() if os.name == 'nt' else key
        if setting == 'DAECORE_HOME':
            if not isinstance(value, str):
                raise ValueError('DAECORE_HOME is not a string')
            if value.strip() and not Path(value.strip()).expanduser().is_absolute():
                raise ValueError('DAECORE_HOME is relative; its host launch directory cannot be established')
            named = Path(value.strip()).expanduser() if value.strip() else home_location.default_home()
            if named.resolve().is_relative_to(resolved_root):
                return True
        if isinstance(value, dict):
            pending.extend(value.items())
        elif isinstance(value, list):
            pending.extend(('', item) for item in value)
        elif isinstance(value, str) and value.strip():
            candidate = Path(value.strip()).expanduser()
            if (setting == 'DAECORE_MODELS_HOME' or key == 'cwd') and not candidate.is_absolute():
                raise ValueError(f'{key} is relative; its host launch directory cannot be established')
            if candidate.is_absolute() and candidate.resolve().is_relative_to(resolved_root):
                return True
            if _text_mentions(value, root):
                return True
    return False


def host_path_dependencies(root: Path) -> tuple[str, ...]:
    """Observe declared/recorded targets only; uncertainty protects the copy."""
    blockers = []
    for path in sorted(_targets()):
        try:
            if _mentions(read_bounded_regular(path, max_bytes=1024 * 1024), root, path=path):
                blockers.append(f'host configuration still references this home: {path}')
        except FileNotFoundError:
            continue
        except (OSError, ValueError, RuntimeError) as exc:
            blockers.append(f'host configuration could not be checked: {path} ({exc})')
    return tuple(blockers)


def plan_host_path_changes(source: Path, target: Path) -> tuple[HostPathChange, ...]:
    """Use the existing merge engines; customized or unowned paths stay put."""
    if not host_path_dependencies(source):
        return ()
    from daecore import __version__
    from daecore.setup.config import load_setup_config
    from daecore.setup.hosts import HOST_KEYS
    from daecore.setup.plan import build_plan
    from daecore.setup.render import build_render_params

    config = load_setup_config('exact')
    params = build_render_params(daecore_version=__version__, daemon_port=config.daemon_port,
                                 codex_approval_mode=config.codex_approval_mode)

    def moved(value):
        path = Path(value)
        return str(target / path.relative_to(source)) if path.is_absolute() and path.is_relative_to(source) else value

    # A seed/base interpreter cannot be made portable by editing a host file.
    if any(moved(value) != value for value in (params.mcp_command, params.daecore_command)):
        raise SetupError('the stable host launcher is inside the home; move it outside before relocation')
    changed = replace(params, mcp_json_args=json.dumps([moved(value) for value in json.loads(params.mcp_json_args)]),
                      daecore_home=moved(params.daecore_home))
    if changed == params:
        return ()
    enabled = dict.fromkeys(HOST_KEYS, True)
    before = {item.target_path: item for host in build_plan(enabled_hosts=enabled, render_params=params)
              for item in host.items}
    result = []
    for host in build_plan(enabled_hosts=enabled, render_params=changed):
        for item in host.items:
            prior = before.get(item.target_path)
            if (prior is None or prior.merge_plan.action is not MergeAction.NOOP
                    or item.template_text == prior.template_text or not item.merge_plan.is_writable):
                continue
            path = item.target_path
            if path.is_relative_to(source) or path.is_relative_to(target):
                raise SetupError(f'host configuration is inside a movable home: {path}')
            raw = read_bounded_regular(path, max_bytes=1024 * 1024)
            if hashlib.sha256(raw).hexdigest() != prior.expected_content_hash:
                raise SetupError(f'host configuration changed while planning: {path}')
            payload = item.merge_plan.payload
            if payload is None:
                raise SetupError(f'host merge did not produce a relocation postimage: {path}')
            result.append(HostPathChange(path, raw, payload.encode('utf-8')))
    return tuple(sorted(result, key=lambda change: str(change.path)))


def host_changes_payload(changes) -> list[dict]:
    return [{'path': str(change.path), 'before': base64.b64encode(change.before).decode('ascii'),
             'after': base64.b64encode(change.after).decode('ascii')} for change in changes]


def host_changes_from_payload(value) -> tuple[HostPathChange, ...]:
    if not isinstance(value, list):
        raise SetupError('relocation host changes are invalid')
    targets, seen, changes = _targets(), set(), []
    for row in value:
        if (not isinstance(row, dict) or set(row) != {'path', 'before', 'after'}
                or any(not isinstance(row[key], str) for key in ('path', 'before', 'after'))):
            raise SetupError('relocation host change is invalid')
        path = Path(row['path'])
        if path not in targets or path in seen:
            raise SetupError('relocation host change is outside its declared owner')
        seen.add(path)
        changes.append(HostPathChange(path, base64.b64decode(row['before'], validate=True),
                                       base64.b64decode(row['after'], validate=True)))
    return tuple(changes)


def publish_host_path_changes(changes, *, owner_home: Path, restore: bool = False) -> None:
    """Publish exact owned pre/postimages; retries preserve later user edits."""
    from daecore.operation_files import WorkArea

    if not changes:
        return
    require_setup_write_authority()
    targets = _targets()
    pending = []
    for change in changes:
        if change.path not in targets:
            raise SetupError('relocation host target is no longer declared')
        before, after = (change.after, change.before) if restore else (change.before, change.after)
        current = read_bounded_regular(change.path, max_bytes=1024 * 1024)
        if current == after:
            continue
        if current != before:
            raise SetupError(f'host configuration changed since relocation planning: {change.path}')
        pending.append((change.path, before, after))
    for path, before, after in pending:
        mode = path.stat().st_mode & 0o777
        WorkArea.for_publication(owner_home, path).publish_bytes(
            path, after, mode=mode, replaces=hashlib.sha256(before).hexdigest())
