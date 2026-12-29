"""Installation-wide settings: validation, defaults and page metadata.

Workspace sources, ignore patterns and discovery keep their own parsers and
sections of the settings page.
"""
from __future__ import annotations

from dataclasses import dataclass

SETTINGS_APPLIES = {
    'restart': 'next service start (`daecore restart`)',
    'command': 'service: next start (`daecore restart`); commands run without it: when they start',
    'setup': 'next `daecore setup` or `daecore update`',
}
SETTINGS_INVALID_VALUE = (
    'An invalid value keeps the last accepted settings; `daecore status` and '
    '`daecore doctor` name the setting and reason. Without a valid copy, '
    'commands that need settings fail. Setup, update and document builds '
    'require a valid file.'
)
_TYPE_NAMES = {bool: 'a boolean', int: 'an integer', str: 'a string', list: 'a list'}


@dataclass(frozen=True)
class Setting:
    key: str
    type: type
    default: object
    applies: str
    description: str
    # The words a text setting takes, or that a number setting takes in place of a number.
    allowed: tuple[str, ...] = ()
    minimum: int | None = None
    maximum: int | None = None
    listed: bool = True

    def problem(self, value: object) -> str | None:
        """The rule a value breaks, without echoing the value."""
        words = self.allowed if self.type is int else ()
        if type(value) is str and value in words:
            return None
        if type(value) is not self.type:
            return 'must be ' + ' or '.join((*words, _TYPE_NAMES[self.type]))
        if self.type is str and not value.strip():
            return 'must not be empty'
        if self.type is str and self.allowed and value not in self.allowed:
            return 'must be ' + ' or '.join(self.allowed)
        below = self.minimum is not None and value < self.minimum
        above = self.maximum is not None and value > self.maximum
        if below or above:
            if self.minimum is not None and self.maximum is not None:
                return f'must be from {self.minimum} to {self.maximum}'
            if below:
                return f'must be at least {self.minimum}'
            return f'must be at most {self.maximum}'
        return None


SETTINGS_CATALOGUE = (
    Setting(
        'daemon.keep_running', bool, False, 'restart',
        'Keep the background service running after the last agent disconnects.',
    ),
    Setting(
        'query_log.enabled', bool, True, 'restart',
        'Write local sealed recall logs. Disabling stops future entries after '
        'restart; retained history is unchanged.',
    ),
    Setting(
        'search.results', int, 'auto', 'restart',
        'How many results a `recall` or `daecore search` reply shows. `auto` decides from '
        'their estimated relevance. A number always shows that many, or every result when '
        'fewer were found. `daecore search` shows at most 10.',
        allowed=('auto',), minimum=3, maximum=20,
    ),
    Setting(
        'updates.check', bool, True, 'command',
        'Check for stable releases and show cached update notices. Explicit '
        '`daecore update` still checks for updates.',
    ),
    Setting(
        'resources.gpu_reserve_mb', int, 0, 'command',
        'Extra GPU headroom in MiB beyond memory other programs are measured '
        'to use and its recent peak. Zero adds no fixed reserve.', minimum=0,
    ),
    Setting(
        'resources.model_idle_minutes', int, 30, 'restart',
        'Minutes without a search, a save or indexing after which Daecore unloads its models on a '
        'computer where they run on the processor. The next search loads them again and takes a few '
        'seconds longer. Zero keeps them loaded. On a graphics card they always stay loaded.',
        minimum=0, maximum=10080,
    ),
    Setting(
        'posture.trusted_principals', list, [], 'restart',
        'Accounts deliberately given access to the Daecore home.', listed=False,
    ),
    Setting(
        'setup.daemon.port', int, 7424, 'setup',
        'The port the daemon listens on and agents connect to.',
        minimum=1, maximum=65535, listed=False,
    ),
    Setting(
        'setup.codex.approval_mode', str, 'approve', 'setup',
        'Allow Daecore tools without asking (`approve`) or follow Codex\'s '
        'approval policy (`auto`).', allowed=('approve', 'auto'),
    ),
)
SETTINGS_BY_KEY = {setting.key: setting for setting in SETTINGS_CATALOGUE}


def settings_table_schema() -> dict[str, dict]:
    """The nested table-to-setting schema that the authority parser walks."""
    schema: dict[str, dict] = {}
    for setting in SETTINGS_CATALOGUE:
        *tables, leaf = setting.key.split('.')
        node = schema
        for table in tables:
            node = node.setdefault(table, {})
        node[leaf] = setting
    return schema


def resolve_setting(data: dict, key: str):
    """Resolve a setting, validating a present value and defaulting only absence."""
    setting = SETTINGS_BY_KEY[key]
    node: object = data
    parts = key.split('.')
    for index, part in enumerate(parts):
        if not isinstance(node, dict):
            table = '.'.join(parts[:index]) or 'settings'
            raise ValueError(f'{table} must be a table (got {node!r})')
        if part not in node:
            default = setting.default
            return default.copy() if isinstance(default, list) else default
        node = node[part]
    problem = setting.problem(node)
    if problem:
        raise ValueError(f'{key} {problem} (got {node!r})')
    return node
