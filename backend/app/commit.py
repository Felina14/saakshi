"""The only code path that changes a ticket.

The agent proposes; a supervisor approves or rejects. Approval checks that the ticket has not
changed since the call (version match) and that the review has not already been decided
(idempotency), then writes to the complaint system.
"""
import uuid

import re

from . import audit, grounding, history, messages
from .store import AlreadyDecided, VersionConflict, get_store, now_iso

ACTIONS = ("CLOSE", "REOPEN_ITEMS", "MARK_UNVERIFIED", "URGENT_HUMAN", "CALLBACK_REQUESTED")
SAY = {"CLOSE": "close the ticket", "REOPEN_ITEMS": "reopen items for the crew", "MARK_UNVERIFIED": "mark unverified",
       "URGENT_HUMAN": "escalate to staff now", "CALLBACK_REQUESTED": "arrange a staff callback"}


def build_proposal(call: dict, checklist: dict) -> dict:
    evidence = call.get("evidence", {})
    item_keys = [i["key"] for i in checklist["items"]]
    failed = bool(call.get("error")) and not call.get("submitted")
    handoff = call.get("handoff") or {}
    if handoff.get("urgent"):
        action = "URGENT_HUMAN"
    elif handoff:
        # Consumer asked for a person. Nothing they did not dispute is reopened: answered items keep
        # their outcomes, the rest are "not asked", and the supervisor approves a staff callback.
        action = "CALLBACK_REQUESTED"
    elif failed or not evidence:
        action = "MARK_UNVERIFIED"
    elif call.get("callback_time") and not any(evidence.get(k, {}).get("outcome") == "disputed" for k in item_keys):
        # someone else answered, or the consumer could not talk: call again at the time they gave
        action = "MARK_UNVERIFIED"
    elif all(evidence.get(k, {}).get("outcome") == "confirmed" for k in item_keys):
        action = "CLOSE"
    else:
        action = "REOPEN_ITEMS"
    open_items = [k for k in item_keys if evidence.get(k, {}).get("outcome") != "confirmed"]
    return {
        "action": action,
        "items": {k: evidence.get(k, {}).get("outcome", "not asked") for k in item_keys},
        "open_items": open_items if action == "REOPEN_ITEMS" else [],
        "callback": ({"reason": handoff.get("reason", ""), "language": handoff.get("language", "")}
                     if action == "CALLBACK_REQUESTED" else None),
        "followups": call.get("followups", []),
        "summary_en": call.get("summary_en", ""),
        "sources": grounding.sources(checklist) + _lookup_sources(call),
        "callback_time": call.get("callback_time"),
        "contacts_given": bool(call.get("contacts_given")),
        "history": history.for_ticket(get_store().get_ticket(call["ticket_id"]) or {"id": call["ticket_id"]})
                   if call.get("ticket_id") else None,
        "unknown_numbers": unknown_numbers(call),
        "second_check_lowered": call.get("second_check_lowered") or [],
        "call_label": call.get("call_label"),
        "call_error": call.get("error"),
        "call_error_explained": call.get("error_explained"),
        "clean": (action == "CLOSE" and not call.get("followups") and not call.get("corrections")
                  and not call.get("error") and not unknown_numbers(call)),
    }


def _lookup_sources(call: dict) -> list[dict]:
    seen, out = set(), []
    for l in call.get("lookups", []):
        if l.get("doc_id") and l["doc_id"] not in seen:
            seen.add(l["doc_id"])
            out.append({"doc_id": l["doc_id"], "version": l.get("version"), "via": l.get("via"),
                        "name": {"contact": "contacts", "contacts": "contacts", "safety": "policy", "outage": "planned outages"}.get(l["need"], l["need"])})
    return [x for x in out if x["name"] != "policy"]  # the policy is already cited


_NUM = re.compile(r"\d[\d\s\-]{4,}\d")


def unknown_numbers(call: dict) -> list[str]:
    """Phone-like numbers SAAKSHI said that are not in the contacts document or the complaint number.
    An agent that makes up a number misleads the consumer as much as a false confirmation."""
    contacts = grounding.get_contacts_with_source()[0]
    known = {re.sub(r"\D", "", c["number"]) for c in [contacts["helpline"], contacts["emergency"], *contacts["sections"].values()]}
    known.add(re.sub(r"\D", "", call.get("ticket_id", "")))
    said = " ".join(t["text"] for t in call.get("transcript", []) if t["role"] == "agent")
    out = []
    for m in _NUM.findall(said):
        digits = re.sub(r"\D", "", m)
        if len(digits) >= 6 and not any(digits in k or k in digits for k in known):
            out.append(m.strip())
    return out


def create_review(call: dict, checklist: dict) -> dict:
    store = get_store()
    ticket = store.get_ticket(call["ticket_id"])
    review = {
        "id": f"rv-{uuid.uuid4().hex[:10]}",
        "call_id": call["id"],
        "ticket_id": ticket["id"],
        "ticket_version": ticket["version"],
        "proposal": build_proposal(call, checklist),
        "status": "PENDING",
        "created_at": now_iso(),
    }
    store.put_review(review)
    store.update_ticket(ticket["id"], ticket["version"], {"status": "AWAITING_REVIEW"})
    # ticket version moved by one when it entered review; record the version the decision applies to
    review["ticket_version"] = ticket["version"] + 1
    store.put_review(review)
    p = review["proposal"]
    audit.record(ticket["id"], "proposed", f"Proposed: {SAY[p['action']]}. Waiting for a supervisor.", audit.AGENT,
                 review_id=review["id"], call_id=call["id"], action=p["action"], open_items=p["open_items"] or None)
    return review


def decide(review_id: str, decision: str, supervisor: str, note: str = "") -> dict:
    store = get_store()
    review = store.get_review(review_id)
    if review is None:
        raise KeyError(review_id)
    if review["status"] != "PENDING":
        raise AlreadyDecided(review_id, review["status"])
    if decision == "reject":
        decided = store.decide_review(review_id, "PENDING", {
            "status": "REJECTED", "decided_by": supervisor, "decided_at": now_iso(), "note": note})
        ticket = store.get_ticket(review["ticket_id"])
        back = "ASSIGNED"  # rejected: nothing changes, the complaint stays open with its crew
        updated = store.update_ticket(ticket["id"], ticket["version"], {"status": back})
        audit.record(ticket["id"], "rejected", f"Rejected the proposal to {SAY[review['proposal']['action']]}. "
                     "The ticket stays open with the crew." + (f" Note: {note}" if note else ""), supervisor,
                     review_id=review_id, status_from=ticket["status"], status_to=back, version=updated["version"])
        decided = _draft_message(store, decided, updated, "reject")
        _persist(store)
        return decided

    action = review["proposal"]["action"]
    status = {"CLOSE": "CLOSED", "REOPEN_ITEMS": "REOPENED",
              "MARK_UNVERIFIED": "UNVERIFIED", "URGENT_HUMAN": "ESCALATED",
              "CALLBACK_REQUESTED": "ASSIGNED"}[action]  # callback: the ticket stays open with its crew
    changes = {"status": status, "last_decision": {"review_id": review_id, "by": supervisor, "at": now_iso()}}
    if action == "REOPEN_ITEMS":
        labels = {i["key"]: i["label"] for i in ((store.get_call(review["call_id"]) or {}).get("checklist") or {}).get("items", [])}
        changes["tasks"] = [
            {"item": k, "label": labels.get(k, k), "detail": next((f["description"] for f in review["proposal"]["followups"] if f["item_key"] == k), ""),
             "location": next((f.get("location_hint", "") for f in review["proposal"]["followups"] if f["item_key"] == k), "")}
            for k in review["proposal"]["open_items"]
        ]
    if action == "CALLBACK_REQUESTED":
        changes["callback"] = {**review["proposal"]["callback"], "status": "APPROVED",
                               "approved_by": supervisor, "at": now_iso()}
    # version check first, then mark decided: a stale ticket cannot be committed
    before = store.get_ticket(review["ticket_id"])["status"]
    updated = store.update_ticket(review["ticket_id"], review["ticket_version"], changes)
    decided = store.decide_review(review_id, "PENDING", {
        "status": "APPROVED", "decided_by": supervisor, "decided_at": now_iso(), "note": note})
    store.crm_write({"idempotency_key": review_id, "ticket_id": review["ticket_id"], "status": status,
                     "tasks": changes.get("tasks", []), "callback": changes.get("callback"), "at": now_iso()})
    audit.record(review["ticket_id"], "approved", f"Approved: {SAY[action]}." + (f" Note: {note}" if note else ""),
                 supervisor, review_id=review_id, status_from=before, status_to=status, version=updated["version"],
                 tasks=changes.get("tasks") or None)
    decided = _draft_message(store, decided, updated, "approve")
    _persist(store)
    return decided


def _draft_message(store, review, ticket, decision):
    msg = messages.draft(review, ticket, decision)
    audit.record(ticket["id"], "message_drafted", "Message to the consumer drafted. Not sent until a supervisor "
                 "sends it.", "System", review_id=review["id"], language=msg["language"])
    return store.update_review(review["id"], {"message": msg})


def _persist(store):
    persist = getattr(store, "persist", None)
    if persist:
        persist()


def bulk_approve_clean(supervisor: str) -> dict:
    """Approve every clean CLOSE proposal. A stale or already-decided one is skipped, not fatal."""
    approved, skipped = [], []
    for r in get_store().list_reviews("PENDING"):
        if not r["proposal"].get("clean"):
            continue
        try:
            decide(r["id"], "approve", supervisor, note="bulk approve: all items consumer-confirmed")
            approved.append(r["id"])
        except (VersionConflict, AlreadyDecided) as e:
            skipped.append({"review_id": r["id"], "ticket_id": r["ticket_id"], "reason": str(e)})
    return {"approved": approved, "skipped": skipped}


def reset_ticket(ticket_id: str) -> dict:
    """Dev only: put a ticket back to its seed state so it can be tested again.

    Not reachable by the agent. Pending reviews for the ticket are marked SUPERSEDED, and the
    version still moves forward, so an old review can never be applied to the reset ticket.
    """
    import json
    import os
    from . import config
    store = get_store()
    ticket = store.get_ticket(ticket_id)
    if ticket is None:
        raise KeyError(ticket_id)
    with open(os.path.join(config.DATA_DIR, "tickets.json"), encoding="utf-8") as f:
        seed = next((t for t in json.load(f) if t["id"] == ticket_id), None)
    changes = {k: v for k, v in (seed or {}).items() if k != "version"}
    changes.update({"status": (seed or {}).get("status", "OPEN"), "tasks": [], "last_decision": None,
                    "work_done_at": None, "callback": None})
    for r in store.list_reviews("PENDING"):
        if r["ticket_id"] == ticket_id:
            store.decide_review(r["id"], "PENDING", {"status": "SUPERSEDED", "decided_at": now_iso(),
                                                    "note": "ticket reset for testing"})
    updated = store.update_ticket(ticket_id, ticket["version"], changes)
    audit.record(ticket_id, "reset", "Reset for testing (dev tools).", "Developer", version=updated["version"])
    _persist(store)
    return updated
