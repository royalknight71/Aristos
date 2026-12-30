"""Human-operated local admin CLI for issuing, listing, and revoking Agent Mode approvals.

Reads ARISTOS_ADMIN_API_TOKEN strictly from the human operator's environment
(never from CLI arguments and never stored inside agent-skill/).
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

DEFAULT_BASE_URL = "http://127.0.0.1:8000"
ADMIN_TOKEN_ENV_VAR = "ARISTOS_ADMIN_API_TOKEN"


def _is_loopback_host(hostname: str | None) -> bool:
    if not hostname:
        return False
    norm = hostname.strip().lower().rstrip(".")
    if norm == "localhost":
        return True
    try:
        return ipaddress.ip_address(norm).is_loopback
    except ValueError:
        return False


def _validate_base_url(raw_url: str) -> str:
    parsed = urllib.parse.urlsplit(raw_url.strip())
    if (
        parsed.scheme.lower() not in {"http", "https"}
        or parsed.username is not None
        or parsed.password is not None
        or not _is_loopback_host(parsed.hostname)
    ):
        raise SystemExit("Base URL must be a loopback HTTP(S) URL without credentials.")
    return raw_url.strip().rstrip("/")


def _request_json(
    *,
    base_url: str,
    path: str,
    method: str,
    token: str,
    body: dict[str, Any] | None = None,
) -> tuple[int, dict[str, Any]]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {
        "Accept": "application/json",
        "Authorization": f"Bearer {token}",
    }
    if data is not None:
        headers["Content-Type"] = "application/json"

    req = urllib.request.Request(
        f"{base_url}{path}",
        data=data,
        method=method,
        headers=headers,
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=10.0) as resp:
            return int(resp.status), json.loads(resp.read(256 * 1024).decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raw = exc.read(64 * 1024).decode("utf-8", errors="replace")
        exc.close()
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            parsed = {"detail": f"HTTP {exc.code}"}
        return int(exc.code), parsed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Human-only admin CLI for Aristos Agent Mode approvals."
    )
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    sub = parser.add_subparsers(dest="command", required=True)

    issue = sub.add_parser("issue", help="Issue a scoped short-lived approval.")
    issue.add_argument("--question", required=True)
    issue.add_argument("--document-id", action="append", required=True, dest="doc_ids")
    issue.add_argument("--allow-metadata", action="store_true")
    issue.add_argument("--allow-excerpts", action="store_true")
    issue.add_argument("--ttl-seconds", type=int, default=300)
    issue.add_argument("--max-uses", type=int, default=1)

    sub.add_parser("list", help="List existing approval records.")

    revoke = sub.add_parser("revoke", help="Revoke an approval by ID.")
    revoke.add_argument("--approval-id", required=True)

    args = parser.parse_args(argv)
    base_url = _validate_base_url(args.base_url)
    token = os.getenv(ADMIN_TOKEN_ENV_VAR, "").strip()
    if not token:
        print(f"Error: {ADMIN_TOKEN_ENV_VAR} must be set in the human admin environment.")
        return 2

    if args.command == "issue":
        code, payload = _request_json(
            base_url=base_url,
            path="/admin/approvals",
            method="POST",
            token=token,
            body={
                "operation": "chat_ask",
                "question": args.question,
                "allowed_document_ids": args.doc_ids,
                "share_generated_answer": True,
                "share_source_metadata": bool(args.allow_metadata),
                "share_source_excerpts": bool(args.allow_excerpts),
                "ttl_seconds": args.ttl_seconds,
                "max_uses": args.max_uses,
            },
        )
    elif args.command == "list":
        code, payload = _request_json(
            base_url=base_url,
            path="/admin/approvals",
            method="GET",
            token=token,
        )
    else:
        code, payload = _request_json(
            base_url=base_url,
            path=f"/admin/approvals/{urllib.parse.quote(args.approval_id, safe='')}/revoke",
            method="POST",
            token=token,
        )

    print(json.dumps(payload, indent=2))
    return 0 if 200 <= code < 300 else 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
