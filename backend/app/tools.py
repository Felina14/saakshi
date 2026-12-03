"""Tools the SAAKSHI agent can call during a verification call.

Every tool is bound to one call (CallContext). None of them can close a ticket or send a crew:
they only read the ticket, record evidence, and draft a proposal for supervisor review.
"""
import logging
import re

from . import grounding
from .store import get_store, now_iso

log = logging.getLogger("saakshi.tools")

OUTCOMES = ("confirmed", "disputed", "unclear")
_PUNCT = re.compile(r"[\s\.,!?;:'\"()\[\]{}\-\u0964\u0965\u2026\u201c\u201d\u2018\u2019]+")


def _words(text: str) -> list[str]:
    return [w for w in _PUNCT.split((text or "").lower()) if w]


def quote_line(quote: str, consumer_lines: list[str]) -> int | None:
    """Index of the consumer line the quote comes from, or None if the consumer never said it.
    A quote counts when most of its words (70%) appear in one line, or in that line plus the next."""
    q = _words(quote)
    if not q:
        return None
    for i in range(len(consumer_lines) - 1, -1, -1):
        for heard in (_words(consumer_lines[i]), _words(" ".join(consumer_lines[i:i + 2]))):
            if sum(1 for w in q if w in heard) >= max(1, round(0.7 * len(q))):
                return i
    return None

DECLARATIONS = [
    {"name": "get_ticket",
     "description": "Read the complaint being verified: type, section, address hint, what the field officer reported.",
     "parameters": {"type": "OBJECT", "properties": {}}},
    {"name": "get_checklist",
     "description": "Get the completion checklist for this complaint. Ask the consumer one question per item.",
     "parameters": {"type": "OBJECT", "properties": {}}},
    {"name": "record_evidence",
     "description": "Record the consumer's answer for one checklist item.",
     "parameters": {"type": "OBJECT", "properties": {
         "item_key": {"type": "STRING", "description": "Checklist item key"},
         "outcome": {"type": "STRING", "enum": list(OUTCOMES)},
         "consumer_said": {"type": "STRING", "description": "The consumer's own words about this item, copied from what they said, in their language"},
         "summary_en": {"type": "STRING", "description": "One-line English summary for the supervisor"}},
         "required": ["item_key", "outcome", "consumer_said", "summary_en"]}},
    {"name": "propose_followup",
     "description": "Draft follow-up work for a disputed item. The supervisor decides whether it happens.",
     "parameters": {"type": "OBJECT", "properties": {
         "item_key": {"type": "STRING"},
         "description": {"type": "STRING", "description": "What still needs to be done, in English"},
         "location_hint": {"type": "STRING", "description": "Location as the consumer described it, e.g. pole next to the temple"}},
         "required": ["item_key", "description"]}},
    {"name": "record_correction",
     "description": "Record that the consumer corrected a detail (location, name, what was done).",
     "parameters": {"type": "OBJECT", "properties": {
         "field": {"type": "STRING"}, "old_value": {"type": "STRING"}, "new_value": {"type": "STRING"}},
         "required": ["field", "new_value"]}},
    {"name": "request_human",
     "description": "Transfer to staff. Use when the consumer asks for a person or reports danger (fallen wire, sparking, shock).",
     "parameters": {"type": "OBJECT", "properties": {
         "reason": {"type": "STRING"}, "urgent": {"type": "BOOLEAN"}, "language": {"type": "STRING"}},
         "required": ["reason", "urgent"]}},
    {"name": "submit_for_review",
     "description": "Call this once at the end of the call, after telling the consumer the ticket number.",
     "parameters": {"type": "OBJECT", "properties": {
         "summary_en": {"type": "STRING", "description": "Two-line English summary of the call"},
         "language_used": {"type": "STRING", "description": "Main language of the conversation, e.g. ta, te, hi, en"}},
         "required": ["summary_en", "language_used"]}},
]


class CallContext:
    def __init__(self, call: dict):
        self.call = call
        self.store = get_store()
        t = self.store.get_ticket(call["ticket_id"])
        self.checklist = grounding.get_checklist(t["type"], t["connection"])
        self.submitted = False
        self.turns_after_submit = 0

    def submitted_and_said_bye(self):
        # end the session after the agent finishes the goodbye turn that follows submit_for_review
        return self.submitted and self.turns_after_submit >= 1

    def save(self):
        self.store.put_call(self.call)

    def run(self, name: str, args: dict) -> dict:
        fn = getattr(self, f"t_{name}", None)
        if fn is None:
            return {"error": f"unknown tool {name}"}
        try:
            result = fn(**(args or {}))
        except TypeError as e:
            result = {"error": f"bad arguments: {e}"}
        except Exception as e:  # a tool bug must not end the call; the model gets the error instead
            log.exception("call %s: tool %s failed", self.call["id"], name)
            result = {"error": f"tool failed: {type(e).__name__}"}
        self.call.setdefault("tool_log", []).append({"t": now_iso(), "tool": name, "args": args, "result": result})
        self.save()
        return result

    def t_get_ticket(self):
        t = self.store.get_ticket(self.call["ticket_id"])
        return {k: t[k] for k in ("id", "type", "section", "address_hint", "officer_note", "language", "connection")}

    def t_get_checklist(self):
        return {"label": self.checklist["label"], "items": self.checklist["items"],
                "source": self.checklist["source"]}

    def t_record_evidence(self, item_key, outcome, consumer_said, summary_en):
        valid = {i["key"] for i in self.checklist["items"]}
        if item_key not in valid:
            return {"error": f"unknown item_key; use one of {sorted(valid)}"}
        if outcome not in OUTCOMES:
            return {"error": f"outcome must be one of {OUTCOMES}"}
        if outcome == "confirmed":
            # Zero false confirmations: "confirmed" must rest on words the consumer said on this call,
            # and one short "yes" cannot confirm two items.
            lines = [t["text"] for t in self.call.get("transcript", []) if t["role"] == "consumer"]
            i = quote_line(consumer_said, lines)
            heard = lines[-3:]
            if i is None:
                self.call.setdefault("guard", []).append({"item_key": item_key, "quote": consumer_said, "why": "not said"})
                return {"error": "Not recorded: the consumer did not say these words on this call. Quote their exact "
                                 "words from what they said about this item. If they have not answered this item, ask it now.",
                        "consumer_said_so_far": heard}
            used = [k for k, e in self.call.get("evidence", {}).items()
                    if e.get("line") == i and e["outcome"] == "confirmed" and k != item_key]
            if used and len(_words(lines[i])) <= 4:
                self.call.setdefault("guard", []).append({"item_key": item_key, "quote": consumer_said, "why": "reused"})
                return {"error": f"Not recorded: that short answer already confirmed {used[0]}. Ask about this item on "
                                 "its own and record their answer to that question."}
        else:
            lines = [t["text"] for t in self.call.get("transcript", []) if t["role"] == "consumer"]
            i = quote_line(consumer_said, lines)
        self.call.setdefault("evidence", {})[item_key] = {
            "outcome": outcome, "consumer_said": consumer_said, "summary_en": summary_en, "t": now_iso(), "line": i}
        remaining = [k for k in valid if k not in self.call["evidence"]]
        return {"recorded": item_key, "remaining_items": remaining}

    def t_propose_followup(self, item_key, description, location_hint=""):
        self.call.setdefault("followups", []).append(
            {"item_key": item_key, "description": description, "location_hint": location_hint})
        return {"drafted": True, "note": "Supervisor will review. Do not promise a time to the consumer."}

    def t_record_correction(self, field, new_value, old_value=""):
        self.call.setdefault("corrections", []).append({"field": field, "old": old_value, "new": new_value})
        return {"recorded": True, "read_back": f"Confirm with the consumer: {field} is {new_value}"}

    def t_request_human(self, reason, urgent, language=""):
        self.call["handoff"] = {"reason": reason, "urgent": bool(urgent), "language": language, "t": now_iso()}
        return {"transfer": "queued", "say": "Tell the consumer a staff member will call them back now in their language."}

    def t_submit_for_review(self, summary_en, language_used):
        self.call["summary_en"] = summary_en
        self.call["language_used"] = language_used
        self.call["submitted"] = True
        self.submitted = True
        return {"submitted": True, "ticket": self.call["ticket_id"]}
