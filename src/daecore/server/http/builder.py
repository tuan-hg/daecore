"""The daemon's HTTP application: route table, drain gate, request spans and authentication."""
from __future__ import annotations

from daecore.relay_support.protocol import (
    ATTACH_ROUTE_ACQUIRE,
    ATTACH_ROUTE_CHALLENGE,
    ATTACH_ROUTE_READY,
    ATTACH_ROUTE_RELEASE,
    ATTACH_ROUTE_RENEW,
    HEALTH_ROUTE,
    UPDATE_WINDOW_ROUTE,
)
from daecore.server import attachments as server_attachments
from daecore.server import maintenance as server_maintenance
from daecore.server.auth_gate import AuthenticationGateASGI
from daecore.server.http import admission as server_http_admission


def wrap_http_app(app):
    """Attach daemon routes, authentication, demand accounting, and drain gates.

    Each SDK application gets its own routes and admission cache. Authentication
    runs before request spans or demand; health and administration stay reachable
    during drain without keeping the daemon alive.
    """
    from starlette.routing import Route

    from daecore.retrieval.file_ingest import DOCUMENT_WORKERS
    from daecore.server.http import admin, retrieval, routes
    from daecore.server.http.middleware import (
        ClientLeftASGI,
        DrainGateMiddleware,
        ReadBeforeAnswerASGI,
        RequestSpanASGI,
    )

    DOCUMENT_WORKERS.quiet_seconds = _request_quiet
    maintenance_cache = server_http_admission.MaintenanceAdmissionCache(
        server_maintenance.maintenance_admission_refusal,
    )
    app.add_middleware(ClientLeftASGI)
    app.add_middleware(DrainGateMiddleware, maintenance_cache=maintenance_cache)
    table = (
        (ATTACH_ROUTE_ACQUIRE, routes.attach_acquire, 'POST'),
        (ATTACH_ROUTE_RENEW, routes.attach_renew, 'POST'),
        (ATTACH_ROUTE_RELEASE, routes.attach_release, 'POST'),
        (ATTACH_ROUTE_READY, routes.attach_ready, 'POST'),
        (ATTACH_ROUTE_CHALLENGE, routes.attach_challenge, 'POST'),
        ('/retrieval', retrieval.retrieval, 'POST'),
        ('/admin/replace', admin.admin_replace, 'POST'),
        ('/admin/exit', admin.admin_exit, 'POST'),
        ('/admin/maintenance/quiesce', admin.maintenance_quiesce, 'POST'),
        ('/admin/maintenance/reopen', admin.maintenance_reopen, 'POST'),
        (UPDATE_WINDOW_ROUTE, admin.maintenance_read_window, 'POST'),
        (HEALTH_ROUTE, routes.health, 'GET'),
    )
    for path, endpoint, method in table:
        app.routes.append(Route(path, endpoint, methods=[method]))

    # The authentication gate comes before everything that counts a request:
    # a refused one never opens a request span, never enters the drain
    # counter, and never becomes demand. Only the layer that finishes reading
    # a request is outside it, so every refusal reaches its client whole. Bearer tickets are verified by the registry against this
    # run's secret and its accepted-ticket set. Outside a serve context
    # there is no registry and every credential fails closed.
    return ReadBeforeAnswerASGI(AuthenticationGateASGI(
        RequestSpanASGI(app),
        verify_ticket=_verify_ticket,
    ))


def _request_quiet(timeout: float) -> float:
    registry = server_attachments.attachment_registry()
    return registry.wait_for_quiet(timeout) if registry is not None else float('inf')


def _verify_ticket(ticket: str) -> bool:
    registry = server_attachments.attachment_registry()
    return registry is not None and registry.ticket_valid(ticket)
