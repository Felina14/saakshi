"""Console sign-in. Accounts live in Google Cloud Identity Platform (email + password; self sign-up is off).
The browser signs in there and sends the ID token; the server verifies it and maps the email to a role in
data/users.json. Two roles: l1 (starts calls) and supervisor (approves or rejects, sends SMS).
The Exotel stream is not behind sign-in: Exotel cannot log in."""
import json
import os
import time
from functools import lru_cache

import hmac

import google.auth.transport.requests
from google.oauth2 import id_token
from fastapi import Depends, Header, HTTPException, Query

from . import config

ROLES = {"l1": "L1 support", "supervisor": "Supervisor"}
_request = google.auth.transport.requests.Request()
_cache: dict[str, tuple[float, dict]] = {}


@lru_cache(maxsize=None)
def users() -> dict:
    with open(os.path.join(config.DATA_DIR, "users.json"), encoding="utf-8") as f:
        return {u["email"].lower(): u for u in json.load(f)["users"]}


def verify_token(token: str) -> dict:
    """Identity Platform ID token -> claims. Replaced in tests."""
    return id_token.verify_firebase_token(token, _request, audience=config.PROJECT)


def user_from_token(token: str) -> dict:
    if not token:
        raise HTTPException(401, "Sign in first")
    hit = _cache.get(token)
    if hit and hit[0] > time.time():
        claims = hit[1]
    else:
        try:
            claims = verify_token(token)
        except Exception:
            raise HTTPException(401, "Your session has expired. Sign in again.")
        _cache[token] = (min(claims.get("exp", 0), time.time() + 300), claims)
        if len(_cache) > 500:
            _cache.clear()
    u = users().get((claims.get("email") or "").lower())
    if not u:
        raise HTTPException(403, "This account has no access to SAAKSHI.")
    return {"email": u["email"], "name": u["name"], "role": u["role"], "role_label": ROLES[u["role"]],
            "label": f"{u['name']} ({u['email']})"}


def _bearer(authorization: str) -> str:
    return authorization[7:].strip() if authorization.lower().startswith("bearer ") else ""


DEV = {"email": "", "name": "Developer", "role": "dev", "role_label": "Developer", "label": "Developer"}


def _dev_passcode(given: str) -> bool:
    """Local scripts only (seed builder, evals): DEV_TOOLS on and the SUPERVISOR_PASSCODE. Never on Cloud Run."""
    return bool(config.DEV_TOOLS and config.SUPERVISOR_PASSCODE and given
                and hmac.compare_digest(given.encode(), config.SUPERVISOR_PASSCODE.encode()))


def current_user(authorization: str = Header(""), token: str = Query(""),
                 x_supervisor_passcode: str = Header("")) -> dict:
    """Any signed-in user. The token may come as a query parameter where a header cannot be set
    (audio element, WebSocket)."""
    t = _bearer(authorization) or token
    if not t and _dev_passcode(x_supervisor_passcode):
        return DEV
    return user_from_token(t)


def require(*roles: str):
    def dep(u: dict = Depends(current_user)) -> dict:
        if u["role"] not in roles and u["role"] != "dev":
            need = " or ".join(ROLES[r] for r in roles)
            raise HTTPException(403, f"Only {need} can do this. You are signed in as {u['role_label']}.")
        return u
    return dep


def ws_user(token: str = Query("")) -> dict | None:
    """WebSocket sign-in: the token comes as ?token=. None when missing or invalid (the route closes)."""
    try:
        return user_from_token(token)
    except HTTPException:
        return None


def actor(u: dict, typed: str = "") -> str:
    """Name for the audit trail and decisions: the signed-in account. Dev scripts may pass their own label."""
    return (typed.strip() or u["name"]) if u["role"] == "dev" else u["name"]
