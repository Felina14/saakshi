"""Simulated complaint system in front of SAAKSHI: register, assign, work done.

In TNPDCL this is Minnagam's job. The prototype keeps a thin version so the demo shows the whole life
of a complaint. None of these steps closes or reopens a ticket: that still happens only in commit.py,
after a supervisor decides. The consumer notice at registration is simulated (shown, never sent).
"""
import json
import os
import re

from . import audit, config, messages
from .store import get_store, now_iso

TYPES = ("NO_SUPPLY", "PHASE_FAULT", "METER_FAULT", "STREET_LIGHT")
CONNECTIONS = ("single_phase", "three_phase")
WORK_FROM = ("ASSIGNED", "REOPENED")              # the crew can report work done from these
CALL_FROM = ("AWAITING_VERIFICATION", "UNVERIFIED")  # SAAKSHI can call (or call again) from these


class LifecycleError(ValueError):
    pass


def _crews() -> dict:
    with open(os.path.join(config.DATA_DIR, "crews.json"), encoding="utf-8") as f:
        return json.load(f)


def route(address: str, section: str = "") -> dict:
    """Section office and lineman for a complaint: by area words in the address, else the control room.
    The lineman is the one in that section with the fewest tickets still with a crew."""
    crews = _crews()
    text = f"{section} {address}".lower()
    sec = next((s for s in crews["sections"] if s["name"].lower() == section.lower()), None) or \
        next((s for s in crews["sections"] if any(a in text for a in s["areas"])), None) or crews["default"]
    load = {}
    for t in get_store().list_tickets():
        if t.get("status") in WORK_FROM and t.get("lineman"):
            load[t["lineman"]] = load.get(t["lineman"], 0) + 1
    lineman = min(sec["linemen"], key=lambda n: (load.get(n, 0), sec["linemen"].index(n)))
    return {"section": sec["name"], "lineman": lineman}


def _next_id() -> str:
    nums = [int(m.group(1)) for t in get_store().list_tickets() if (m := re.match(r"TN-(\d+)$", t["id"]))]
    return f"TN-{max(nums, default=4400) + 1}"


def register(consumer_name: str, phone: str, language: str, type: str, connection: str, address_hint: str,
             description: str = "") -> dict:
    from .prompt import LANG_NAMES
    if type not in TYPES:
        raise LifecycleError(f"type must be one of {TYPES}")
    if connection not in CONNECTIONS:
        raise LifecycleError(f"connection must be one of {CONNECTIONS}")
    if language not in LANG_NAMES:
        raise LifecycleError("unknown language")
    if not consumer_name.strip() or not address_hint.strip():
        raise LifecycleError("consumer name and address are required")
    t = {"id": _next_id(), "consumer_name": consumer_name.strip(), "phone": phone.strip(), "language": language,
         "section": "", "type": type, "connection": connection, "address_hint": address_hint.strip(),
         "description": description.strip(), "officer_note": "", "status": "OPEN", "opened_at": now_iso(),
         "version": 1}
    get_store().create_ticket(t)
    audit.record(t["id"], "registered", f"Complaint registered: {type.replace('_', ' ').lower()} at {t['address_hint']}.",
                 "Complaint system")
    return t


def assign(tid: str) -> dict:
    store = get_store()
    t = store.get_ticket(tid)
    if t is None:
        raise KeyError(tid)
    if t["status"] != "OPEN":
        raise LifecycleError(f"only a newly registered complaint can be assigned (this one is {t['status']})")
    r = route(t["address_hint"], t.get("section", ""))
    t = store.update_ticket(tid, t["version"], {**r, "status": "ASSIGNED", "assigned_at": now_iso()})
    audit.record(tid, "assigned", f"Assigned to {r['lineman']}, {r['section']} section.", "Complaint system",
                 version=t["version"])
    note = messages.registered(t)
    audit.record(tid, "notified", f"Consumer told (simulated SMS, not sent): \"{note['text']}\"", "Complaint system",
                 language=note["language"])
    return {**t, "notice": note}


def work_done(tid: str, officer_note: str = "") -> dict:
    store = get_store()
    t = store.get_ticket(tid)
    if t is None:
        raise KeyError(tid)
    if t["status"] not in WORK_FROM:
        raise LifecycleError(f"work can be reported done only while the complaint is with a crew (now {t['status']})")
    note = officer_note.strip() or t.get("officer_note", "")
    if not note:
        raise LifecycleError("say what was done")
    t = store.update_ticket(tid, t["version"], {"status": "AWAITING_VERIFICATION", "officer_note": note,
                                                "work_done_at": now_iso()})
    audit.record(tid, "resolved", f"{t.get('lineman') or 'Field officer'} reported the work done: \"{note}\". "
                 "SAAKSHI will check with the consumer.", "Field officer", version=t["version"])
    return t


def ready_to_call(tid: str) -> dict:
    """SAAKSHI may call when work is reported done, or again after an unverified call."""
    store = get_store()
    t = store.get_ticket(tid)
    if t is None:
        raise KeyError(tid)
    if t["status"] not in CALL_FROM:
        raise LifecycleError(f"SAAKSHI calls after the work is reported done (now {t['status']})")
    if t["status"] == "UNVERIFIED":
        t = store.update_ticket(tid, t["version"], {"status": "AWAITING_VERIFICATION"})
        audit.record(tid, "call_again", "Calling the consumer again after an unverified call.", "Field officer",
                     version=t["version"])
    return t


def renew_demo_live(tid: str) -> dict | None:
    """Demo only (DEMO_MODE): one complaint is always ready for visitors to call. After a call on it, a fresh copy
    of the same complaint goes under To call; the called one stays with the supervisor, so visitors see their call."""
    store = get_store()
    t = store.get_ticket(tid)
    if not t or not t.get("demo_live"):
        return None
    store.update_ticket(tid, t["version"], {"demo_live": False})
    n = register(t["consumer_name"], t.get("phone", ""), t["language"], t["type"], t.get("connection", "single_phase"),
                 t["address_hint"], t.get("description", ""))
    n = assign(n["id"])
    n = work_done(n["id"], t.get("officer_note", ""))
    n = store.update_ticket(n["id"], n["version"], {"demo_live": True, "service_no": t.get("service_no", "")})
    return n

