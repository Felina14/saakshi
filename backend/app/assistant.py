"""Ask SAAKSHI: plain-language questions over the console's own data, for L1 support and supervisors.

Read only: Gemini gets a compact copy of the complaints, calls, proposals and decisions, the crew
scorecard and the board's documents (policy, contacts, planned outages, from the Gemini Enterprise data
store), and answers with the ticket numbers it used. It has no tools, so it cannot change anything.
"""
import json
import logging

from google import genai
from google.genai import types

from . import config, grounding, history

log = logging.getLogger("saakshi.assistant")
_client = None

INSTRUCTION = """You answer questions from electricity board staff (L1 support desk and section supervisors) about
complaints that SAAKSHI, an AI voice agent, verified by calling consumers. Use only the data given. If the data
does not answer the question, say so in one sentence. Never claim to close, reopen, call or send anything: you
can only read. Be brief: at most 5 short lines or a short list. Name complaints by ticket number (TN-xxxx).
Times are India time. Questions about who to call or call back are questions about the data: answer them.
Statuses: AWAITING_VERIFICATION = work marked done, SAAKSHI has not called yet (L1 should call); UNVERIFIED =
SAAKSHI could not finish, call again (use callback_time if set); AWAITING_REVIEW = waiting for a supervisor;
REOPENED = back with the crew; CLOSED = done; ASSIGNED = with the crew; OPEN = registered.
Reply as JSON: {"answer": "...", "tickets": ["TN-..."]}."""


def _compact(store, crews) -> dict:
    calls = {}
    for c in store.list_calls():
        if c.get("scripted"):
            continue
        calls.setdefault(c["ticket_id"], []).append({
            "started": c.get("started_at", "")[:16], "test_call": bool(c.get("test_call")),
            "items": {k: {"outcome": e["outcome"], "summary": e.get("summary_en", "")} for k, e in c.get("evidence", {}).items()},
            "callback_time": (c.get("callback_time") or {}).get("when_en"), "handoff": (c.get("handoff") or {}).get("reason"),
            "summary": c.get("summary_en", "")})
    reviews = {}
    for r in store.list_reviews(None):
        if r["status"] == "SUPERSEDED":
            continue
        reviews.setdefault(r["ticket_id"], []).append({
            "proposal": r["proposal"]["action"], "open_items": r["proposal"].get("open_items"),
            "status": r["status"], "decided_by": (r.get("decision") or {}).get("by"),
            })
    tickets = [{k: t.get(k) for k in ("id", "status", "section", "lineman", "type", "language", "opened_at",
                                       "work_done_at", "officer_note", "address_hint")}
               | {"calls": calls.get(t["id"], []), "reviews": reviews.get(t["id"], []),
                  "earlier_complaints_same_connection": history.for_ticket(t)} for t in store.list_tickets()]
    policy, psrc = grounding.get_policy_with_source()
    contacts, csrc = grounding.get_contacts_with_source()
    outages, osrc = grounding.get_outages_with_source()
    return {"complaints": tickets, "crew_scorecard": crews,
            "documents": {"policy_rules": policy.get("rules"), "contacts": contacts, "planned_outages": outages.get("outages")},
            "sources": [psrc, csrc, osrc]}


async def ask(question: str, store, crews) -> dict:
    global _client
    data = _compact(store, crews)
    _client = _client or genai.Client(vertexai=True, project=config.PROJECT, location=config.LOCATION)
    r = await _client.aio.models.generate_content(
        model=config.ASSISTANT_MODEL,
        contents=f"Data:\n{json.dumps({k: v for k, v in data.items() if k != 'sources'}, ensure_ascii=False, default=str)}\n\nQuestion: {question}",
        config=types.GenerateContentConfig(system_instruction=INSTRUCTION, temperature=0.2, max_output_tokens=600,
                                           response_mime_type="application/json",
                                           thinking_config=types.ThinkingConfig(thinking_budget=0)))
    try:
        out = json.loads(r.text)
    except (ValueError, TypeError):
        out = {"answer": (r.text or "").strip(), "tickets": []}
    known = {t["id"] for t in data["complaints"]}
    return {"answer": str(out.get("answer", "")).strip(), "tickets": [t for t in out.get("tickets", []) if t in known],
            "sources": data["sources"], "model": config.ASSISTANT_MODEL}
