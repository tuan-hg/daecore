"""An unavailable publication ticket still returns the CLI's actual contract."""
import json

from daecore.retrieval.contracts import RetrievalResponse
from daecore.server.publication import prepare_handoff


def test_unknown_retrieval_ticket_withholds_the_body_without_changing_protocol():
    prior = RetrievalResponse.failure(None, mode='inspect', error='An obsolete retained explanation.',
                                       code='inspection_unavailable').to_payload()
    body, lease = prepare_handoff(json.dumps(prior).encode(), http_ticket='unknown-ticket')
    try:
        assert b'An obsolete retained explanation.' not in body
        response = RetrievalResponse.from_payload(json.loads(body))
        assert not response.ok and response.mode == 'inspect'
        assert response.code == 'content_publication_changed' and response.retryable
    finally:
        lease.release()
