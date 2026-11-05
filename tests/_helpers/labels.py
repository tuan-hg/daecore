"""Explicit label-table fixtures; remembering text never supplies classifier output."""
from daecore.classifier.inputs import input_digest, memory_input
from daecore.inference.roles.classifier_artifacts import CLASSIFIER_BUNDLE
from daecore.memory.canonical.database import StoredLabel
from daecore.time_utils import utc_now

CONTRACT = 'a' * 64
OLD_CONTRACT = 'b' * 64


def label(*types, posteriors=None, classifier_version=None, tau_version='test-tau'):
    return StoredLabel(
        tuple(types) or ('observation',),
        {role: .95 if role in types else .02 for role in CLASSIFIER_BUNDLE.contract_tau}
        if posteriors is None else posteriors,
        CLASSIFIER_BUNDLE.classifier_version if classifier_version is None else classifier_version,
        tau_version,
    )


def put_label(store, record_or_digest, value, *, contract=CONTRACT):
    """Populate derived data for an explicitly installed test classifier."""
    from daecore.classifier.installation import publish_installation, read_installation
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope

    state = read_installation()
    if not state.installed:
        with operation_scope('daecore.cli.update', initiator=Initiator.CLI):
            state = publish_installation(True)
    digest = (record_or_digest if isinstance(record_or_digest, bytes)
              else input_digest(memory_input(record_or_digest.content)))
    database = getattr(store, 'database', store)
    return store.commit_facet_labels(
        {digest: value}, {}, contract=contract,
        erasure_generation=database.erasure_generation_floor(), now=utc_now(),
        installation_generation=state.generation,
    )


def remember_labeled(store, content, *, content_types, facet_posteriors=None,
                     classifier_version=None, tau_version='test-tau', contract=CONTRACT, **kwargs):
    result = store.remember(content, **kwargs)
    put_label(store, result.record, label(*content_types, posteriors=facet_posteriors,
                                        classifier_version=classifier_version, tau_version=tau_version),
              contract=contract)
    return result
