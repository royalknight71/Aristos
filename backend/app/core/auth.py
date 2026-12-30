"""Role-separated localhost authentication for Agent Mode.

Preserves unauthenticated standalone MVP behavior when ``settings.agent_mode`` is
False, while enforcing strict credential separation, browser/proxy header
rejection, and fail-closed verification when ``settings.agent_mode`` is True.
"""

from __future__ import annotations

import hmac
import os

from fastapi import HTTPException, Request, status

from app.core.config import Settings, get_settings

MIN_CREDENTIAL_LENGTH = 16
AGENT_TOKEN_ENV_VAR = "ARISTOS_AGENT_API_TOKEN"
ADMIN_TOKEN_ENV_VAR = "ARISTOS_ADMIN_API_TOKEN"

_BROWSER_OR_PROXY_HEADERS = (
    "origin",
    "referer",
    "sec-fetch-site",
    "sec-fetch-mode",
    "sec-fetch-dest",
    "x-forwarded-for",
    "x-forwarded-host",
    "x-forwarded-proto",
    "x-real-ip",
    "via",
    "forwarded",
)


def _get_active_settings(request: Request) -> Settings:
    return getattr(request.app.state, "settings", None) or get_settings()


def _load_agent_mode_tokens() -> tuple[str, str]:
    """Read and validate distinct admin and agent tokens at request time."""
    admin_token = os.getenv(ADMIN_TOKEN_ENV_VAR, "").strip()
    agent_token = os.getenv(AGENT_TOKEN_ENV_VAR, "").strip()

    if (
        len(admin_token) < MIN_CREDENTIAL_LENGTH
        or len(agent_token) < MIN_CREDENTIAL_LENGTH
        or hmac.compare_digest(admin_token, agent_token)
    ):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Agent Mode security credentials are missing or improperly configured",
        )
    return admin_token, agent_token


def _extract_bearer_token(request: Request) -> str:
    auth_header = request.headers.get("authorization")
    if not auth_header:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication credentials are required",
            headers={"WWW-Authenticate": "Bearer"},
        )
    parts = auth_header.split(None, 1)
    if len(parts) != 2 or parts[0].lower() != "bearer" or not parts[1].strip():
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication scheme",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return parts[1].strip()


def _reject_browser_or_proxy_headers(request: Request) -> None:
    """Block browser-originated and proxy-forwarded requests on restricted interfaces."""
    for header_name in _BROWSER_OR_PROXY_HEADERS:
        if request.headers.get(header_name) is not None:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Browser-originated or proxied requests are not permitted on this interface",
            )


def require_human_or_standalone(request: Request) -> None:
    """Preserve standalone defaults when Agent Mode is off; require admin token when on."""
    settings = _get_active_settings(request)
    if not settings.agent_mode:
        return

    admin_token, agent_token = _load_agent_mode_tokens()
    presented = _extract_bearer_token(request)

    if hmac.compare_digest(presented, agent_token):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Agent credentials are not permitted on human-controlled routes",
        )
    if not hmac.compare_digest(presented, admin_token):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication credentials",
            headers={"WWW-Authenticate": "Bearer"},
        )


def require_admin_in_agent_mode(request: Request) -> None:
    """Authenticate human/admin approval routes strictly in Agent Mode."""
    settings = _get_active_settings(request)
    if not settings.agent_mode:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Agent Mode is disabled",
        )

    _reject_browser_or_proxy_headers(request)
    admin_token, agent_token = _load_agent_mode_tokens()
    presented = _extract_bearer_token(request)

    if hmac.compare_digest(presented, agent_token):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Agent credentials cannot access human approval controls",
        )
    if not hmac.compare_digest(presented, admin_token):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid admin credentials",
            headers={"WWW-Authenticate": "Bearer"},
        )


def require_agent_in_agent_mode(request: Request) -> None:
    """Authenticate restricted agent routes strictly in Agent Mode."""
    settings = _get_active_settings(request)
    if not settings.agent_mode:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Agent Mode is disabled",
        )

    _reject_browser_or_proxy_headers(request)
    admin_token, agent_token = _load_agent_mode_tokens()
    presented = _extract_bearer_token(request)

    if hmac.compare_digest(presented, admin_token):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Admin credentials should not be used on agent-only endpoints",
        )
    if not hmac.compare_digest(presented, agent_token):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid agent credentials",
            headers={"WWW-Authenticate": "Bearer"},
        )
