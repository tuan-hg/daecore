"""The document eligibility rules shared by navigation and citation caches."""
from __future__ import annotations

import json
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class DocumentVisibility:
    """Eligibility within one already admitted workspace or import source.

    Nested workspace prefixes belong to their own scope even if that scope
    is not selected. The serialized rules bind cached judgments to the view
    that produced them; they contain values, never executable SQL.
    """

    origin: str
    history: bool = False
    folded: bool = False
    excluded: tuple[str, ...] = ()

    @property
    def key(self) -> str:
        return json.dumps([self.origin, self.history, self.folded, list(self.excluded)], separators=(',', ':'))

    @classmethod
    def from_key(cls, key: str) -> DocumentVisibility:
        value = json.loads(key)
        if (not isinstance(value, list) or len(value) != 4 or value[0] not in ('corpus', 'imported')
                or type(value[1]) is not bool or type(value[2]) is not bool
                or not isinstance(value[3], list) or any(type(item) is not str or not item for item in value[3])):
            raise ValueError('invalid cached document visibility')
        return cls(value[0], value[1], value[2], tuple(value[3]))

    def sql(self, *, alias: str = '') -> tuple[str, tuple]:
        prefix = alias + '.' if alias else ''
        clauses, params = [f'{prefix}origin = ?'], [self.origin]
        if not self.history:
            clauses.append(f"{prefix}corpus_state = 'live'")
        if self.excluded:
            column = prefix + ('source_path_key' if self.folded else 'source_path')
            clauses.append('NOT EXISTS (SELECT 1 FROM json_each(?) shadow '
                           f"WHERE {column} = shadow.value OR ({column} > shadow.value || '/' "
                           f"AND {column} < shadow.value || '0'))")
            params.append(json.dumps(self.excluded))
        return ' AND '.join(clauses), tuple(params)

    def admits(self, origin: str | None, state: str | None, path: str | None, folded_path: str | None) -> bool:
        if origin != self.origin or (state == 'sealed' and not self.history) or path is None:
            return False
        compared = folded_path if self.folded else path
        return compared is not None and not self._shadowed(compared)

    def admits_folder(self, origin: str, state: str, folder: str) -> bool:
        """Whether documents directly inside ``folder`` can be admitted.

        A nested workspace's root is a folder, so it excludes whole folders:
        this answers for every document of that folder at once.
        """
        from daecore.documents.resolution import fold_path

        if origin != self.origin or (state == 'sealed' and not self.history):
            return False
        return not folder or not self._shadowed(fold_path(folder) if self.folded else folder)

    def _shadowed(self, compared: str) -> bool:
        return any(compared == prefix or compared.startswith(prefix + '/') for prefix in self.excluded)

    @staticmethod
    def row_sql(policy: str, *, alias: str) -> str:
        """The same admission for integrity checks over stored cache policies."""
        path = f"(CASE WHEN json_extract({policy}, '$[2]') THEN {alias}.source_path_key ELSE {alias}.source_path END)"
        return (
            f"{alias}.origin = json_extract({policy}, '$[0]') "
            f"AND (json_extract({policy}, '$[1]') OR {alias}.corpus_state = 'live') "
            f"AND NOT EXISTS (SELECT 1 FROM json_each({policy}, '$[3]') shadow "
            f"WHERE {path} = shadow.value OR ({path} > shadow.value || '/' AND {path} < shadow.value || '0'))"
        )


__all__ = ['DocumentVisibility']
