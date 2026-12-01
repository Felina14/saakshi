"""Append-only audit trail for each ticket: officer's "resolved", the call, every answer the agent
recorded, the proposal, the supervisor's decision and the message to the consumer.

Entries are only ever added. The store has no method to edit or delete one.
"""
import logging

from .store import get_store, now_iso

log = logging.getLogger("saakshi.audit")

AGENT = "SAAKSHI (AI agent)"


def record(ticket_id: str, kind: str, text: str, actor: str, **detail) -> dict:
    entry = {"at": now_iso(), "ticket_id": ticket_id, "kind": kind, "text": text, "actor": actor,
             **{k: v for k, v in detail.items() if v not in (None, "")}}
    try:
        get_store().add_audit(entry)
    except Exception:  # the audit must never break a call or a decision; it is logged instead
        log.exception("could not write audit entry %s for %s", kind, ticket_id)
    return entry
