"""Classify validated memories and their correction histories against one device."""
from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Literal

from daecore.transfer.contracts import canonical_json

if TYPE_CHECKING:
    from daecore.memory.canonical.erasure_ledger import ErasureAdmissionSnapshot
    from daecore.memory.records.succession import SuccessionNode
    from daecore.transfer.members import MemberValidator


@dataclass(frozen=True, slots=True)
class CorrectionFacts:
    identity: str
    kind: str
    disposition: str
    participants: tuple[tuple[str, str], ...]
    undone: bool
    entries: tuple[str, ...]
    effects: tuple[str, ...]

    @classmethod
    def from_member(cls, data: dict) -> CorrectionFacts:
        operation = data['operation']
        slots = data['participants']
        # A partially erased decision may have lost its public id.
        identity = operation['public_id'] or hashlib.sha256(canonical_json(data)).hexdigest()
        return cls(identity, operation['kind'], operation['disposition'],
                   tuple((s['role'], s['memory_id']) for s in slots if s['memory_id'] is not None),
                   data['undo'] is not None,
                   tuple(entry for s in slots for entry in (s['entry_id'], s['undo_entry_id']) if entry),
                   tuple(data['effects']))


@dataclass(frozen=True, slots=True)
class RecordDecision:
    identity: str
    incarnation: str
    status: Literal['new', 'already_here', 'withheld']
    kept_incarnation: str | None = None


@dataclass(frozen=True, slots=True)
class GroupDecision:
    corrections: tuple[str, ...]
    members: tuple[str, ...]
    status: Literal['carried_whole', 'winner_stands_alone', 'skipped', 'wholly_already_here']
    skipped: tuple[str, ...] = ()
    arrival_details: tuple[tuple[str, str], ...] = ()
    omitted_entries: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class RemovedLink:
    owner: str
    relationship: str
    target: str
    edge_id: str | None = None


@dataclass(frozen=True, slots=True)
class ImportDecisions:
    records: tuple[RecordDecision, ...]
    groups: tuple[GroupDecision, ...]
    removed_links: tuple[RemovedLink, ...]
    already_applied: bool

    def adjustments(self) -> dict[str, int]:
        return {'already_here': sum(r.status == 'already_here' for r in self.records),
                'skipped_records': sum(len(group.skipped) for group in self.groups),
                'removed_links': len(self.removed_links)}

    @property
    def removed_link_counts(self) -> dict[str, int]:
        return dict(Counter(link.relationship for link in self.removed_links))

    @property
    def digest(self) -> str:
        digest = hashlib.sha256(b'daecore.import.decisions.v1\0')
        digest.update(bytes([self.already_applied]))
        for rows in (self.records, self.groups, self.removed_links):
            for row in rows:
                digest.update(canonical_json(asdict(row)) + b'\n')
        return digest.hexdigest()


def _components(corrections):
    """Connected components of the participant/decision graph, visiting each edge once."""
    by_member = defaultdict(list)
    for index, correction in enumerate(corrections):
        for _, member in correction.participants:
            by_member[member].append(index)
    visited = set()
    for index in range(len(corrections)):
        if index in visited:
            continue
        component, members, pending = [], set(), [index]
        while pending:
            index = pending.pop()
            if index in visited:
                continue
            visited.add(index)
            correction = corrections[index]
            component.append(correction)
            for _, member in correction.participants:
                if member not in members:
                    members.add(member)
                    pending.extend(by_member[member])
        yield component, members


def _group(corrections, members, decisions, validator, births, sealed_undos, device):
    identities = tuple(sorted(c.identity for c in corrections))
    ordered = tuple(sorted(members))
    statuses = {m: decisions[m].status for m in members}
    if 'already_here' not in statuses.values():
        # The ordinary erasure convergence still owns withheld slots and their surviving histories.
        return GroupDecision(identities, ordered, 'carried_whole')
    new = tuple(m for m in ordered if statuses[m] == 'new')
    if not new:
        return GroupDecision(identities, ordered, 'wholly_already_here')
    entries = set()
    explained = set()
    for correction in corrections:
        undone = correction.undone or correction.identity in sealed_undos
        kept_target = any(role == 'target' and statuses[m] == 'already_here' for role, m in correction.participants)
        for role, member in correction.participants:
            if statuses[member] != 'new':
                continue
            node = validator.succession_nodes[member]
            if (role != 'winner' or correction.kind not in {'replace', 'merge'}
                    or correction.disposition not in {'created', 'reused_current'}
                    or (undone and correction.disposition != 'reused_current')
                    or member not in births or node.invalid_at or node.superseded_by or node.pending_winner_for):
                return GroupDecision(identities, ordered, 'skipped', skipped=new)
            if kept_target:
                explained.add(member)
            if undone:
                # Detached assertions must not gain credit that the undo revoked.
                # A citation delta participates in the saved revision chain. Leaving
                # it out breaks replay; keeping it without its undo changes its ownership.
                if any(validator.timeline[e][2] == 'citations_changed' for e in correction.effects):
                    return GroupDecision(identities, ordered, 'skipped', skipped=new)
                entries.update(correction.effects)
        entries.update(correction.entries)
    if explained != set(new):
        return GroupDecision(identities, ordered, 'skipped', skipped=new)
    detail = f'On {device}, this wording replaced a memory this device still keeps.'
    return GroupDecision(identities, ordered, 'winner_stands_alone',
                         arrival_details=tuple((m, detail) for m in new), omitted_entries=tuple(sorted(entries)))


def decide(validator: MemberValidator, matches: dict[str, SuccessionNode], erasure: ErasureAdmissionSnapshot,
           *, device: str, already_applied: bool) -> ImportDecisions:
    records = {}
    for identity, incarnation in sorted(validator.incarnations.items()):
        if erasure.is_refused(identity, incarnation) or (
                identity in validator.converted_record_ids and erasure.is_identity_refused(identity)):
            decision = RecordDecision(identity, incarnation, 'withheld')
        elif identity in matches:
            decision = RecordDecision(identity, incarnation, 'already_here', matches[identity].incarnation_id)
        else:
            decision = RecordDecision(identity, incarnation, 'new')
        records[identity] = decision
    nodes = validator.succession_nodes
    births = ({owner for _, owner, kind, _ in validator.timeline.values() if kind == 'created'}
              if validator.correction_facts and matches else set())
    groups = sorted((_group(c, m, records, validator, births, erasure.exclusions.cancellations, device)
                     for c, m in _components(validator.correction_facts)), key=lambda g: g.corrections)
    skipped = {member for group in groups for member in group.skipped}
    links = []
    for owner, row in records.items():
        if row.status != 'new' or owner in skipped:
            continue
        node = nodes[owner]
        target = node.superseded_by
        if target is None or node.succession.state == 'unavailable':
            continue
        kept = matches.get(target)
        if target in skipped or (kept and records[target].status == 'already_here' and (
                (kept.invalid_at is None and not kept.superseded_by and not kept.pending_winner_for)
                or kept.incarnation_id != node.succession.target_incarnation_id)):
            links.append(RemovedLink(owner, 'superseded_by', target))
    if skipped:
        missing_edges = ((owner, target, edge) for owner, target, edge in validator.citation_edges
                         if target in skipped and owner not in skipped and records[owner].status == 'new')
        links.extend(RemovedLink(owner, 'citation', target, edge) for owner, target, edge in sorted(missing_edges))
    return ImportDecisions(tuple(records.values()), tuple(groups), tuple(links), already_applied)
