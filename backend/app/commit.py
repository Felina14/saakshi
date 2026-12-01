"""The only code path that changes a ticket.

The agent proposes; a supervisor approves or rejects. Approval checks that the ticket has not
changed since the call (version match) and that the review has not already been decided
(idempotency), then writes to the complaint system.
"""
import uuid

from .store import get_store, now_iso

ACTIONS = ("CLOSE", "REOPEN_ITEMS", "MARK_UNVERIFIED", "URGENT_HUMAN")


def build_proposal(call: dict, checklist: dict) -> dict:
    evidence = call.get("evidence", {})
    item_keys = [i["key"] for i in checklist["items"]]
    if call.get("handoff", {}).get("urgent"):
        action = "URGENT_HUMAN"
    elif not evidence:
        action = "MARK_UNVERIFIED"
    elif all(evidence.get(k, {}).get("outcome") == "confirmed" for k in item_keys):
        action = "CLOSE"
    else:
        action = "REOPEN_ITEMS"
    open_items = [k for k in item_keys if evidence.get(k, {}).get("outcome") != "confirmed"]
    return {
        "action": action,
        "open_items": open_items if action == "REOPEN_ITEMS" else [],
        "followups": call.get("followups", []),
        "summary_en": call.get("summary_en", ""),
        "sources": [checklist["source"]],
        "clean": action == "CLOSE" and not call.get("followups") and not call.get("corrections"),
    }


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
    return review


def decide(review_id: str, decision: str, supervisor: str, note: str = "") -> dict:
    store = get_store()
    review = store.get_review(review_id)
    if review is None:
        raise KeyError(review_id)
    if decision == "reject":
        decided = store.decide_review(review_id, "PENDING", {
            "status": "REJECTED", "decided_by": supervisor, "decided_at": now_iso(), "note": note})
        ticket = store.get_ticket(review["ticket_id"])
        store.update_ticket(ticket["id"], ticket["version"], {"status": "OPEN"})
        return decided

    action = review["proposal"]["action"]
    status = {"CLOSE": "CLOSED", "REOPEN_ITEMS": "REOPENED",
              "MARK_UNVERIFIED": "UNVERIFIED", "URGENT_HUMAN": "ESCALATED"}[action]
    changes = {"status": status, "last_decision": {"review_id": review_id, "by": supervisor, "at": now_iso()}}
    if action == "REOPEN_ITEMS":
        changes["tasks"] = [
            {"item": k, "detail": next((f["description"] for f in review["proposal"]["followups"] if f["item_key"] == k), ""),
             "location": next((f.get("location_hint", "") for f in review["proposal"]["followups"] if f["item_key"] == k), "")}
            for k in review["proposal"]["open_items"]
        ]
    # version check first, then mark decided: a stale ticket cannot be committed
    store.update_ticket(review["ticket_id"], review["ticket_version"], changes)
    decided = store.decide_review(review_id, "PENDING", {
        "status": "APPROVED", "decided_by": supervisor, "decided_at": now_iso(), "note": note})
    store.crm_write({"idempotency_key": review_id, "ticket_id": review["ticket_id"], "status": status,
                     "tasks": changes.get("tasks", []), "at": now_iso()})
    return decided


def bulk_approve_clean(supervisor: str) -> list[str]:
    done = []
    for r in get_store().list_reviews("PENDING"):
        if r["proposal"].get("clean"):
            decide(r["id"], "approve", supervisor, note="bulk approve: all items consumer-confirmed")
            done.append(r["id"])
    return done
