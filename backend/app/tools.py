"""Tools the SAAKSHI agent can call during a verification call.

Every tool is bound to one call (CallContext). None of them can close a ticket or send a crew:
they only read the ticket, record evidence, and draft a proposal for supervisor review.
"""
import logging
from datetime import datetime, timedelta, timezone
import re

from . import grounding
from .store import get_store, now_iso

log = logging.getLogger("saakshi.tools")

OUTCOMES = ("confirmed", "disputed", "unclear")
IST = timezone(timedelta(hours=5, minutes=30))
_PUNCT = re.compile(r"[\s\.,!?;:'\"()\[\]{}\-\u0964\u0965\u2026\u201c\u201d\u2018\u2019]+")


def _words(text: str) -> list[str]:
    return [w for w in _PUNCT.split((text or "").lower()) if w]


def _latin(text: str) -> bool:
    letters = [c for c in text if c.isalpha()]
    return bool(letters) and sum(1 for c in letters if c.isascii()) / len(letters) > 0.5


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
     "description": "Record the consumer's answer for one checklist item. Invoke after each answer, once per item, with the consumer's own words.",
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
     "description": "Ask staff to call the consumer back (there is no live transfer; never say you are connecting them). Invoke only when the consumer asks for a person or officer, or reports danger (fallen or sparking wire, shock, fire). Never at the start of the call or because an answer is unclear.",
     "parameters": {"type": "OBJECT", "properties": {
         "reason": {"type": "STRING"}, "urgent": {"type": "BOOLEAN"}, "language": {"type": "STRING"}},
         "required": ["reason", "urgent"]}},
    {"name": "lookup_help",
     "description": "Look up what you may tell the consumer, from the board's documents. Invoke only when the consumer asks for a phone number or whom to contact, reports danger (fallen or sparking wire, shock), or asks about power cuts. Say numbers only from this result.",
     "parameters": {"type": "OBJECT", "properties": {
         "need": {"type": "STRING", "enum": ["contact", "safety", "outage"]}}, "required": ["need"]}},
    {"name": "record_callback_time",
     "description": "Record when to call back. Invoke only when someone other than the consumer answered, or the consumer cannot talk now; do not ask the checklist then.",
     "parameters": {"type": "OBJECT", "properties": {
         "when_en": {"type": "STRING", "description": "When, in English, e.g. after 6 pm today"},
         "consumer_said": {"type": "STRING", "description": "Their own words"}}, "required": ["when_en"]}},
    {"name": "end_call",
     "description": "End the call. Invoke only when the consumer says they have no more questions or says goodbye, "
                    "after submit_for_review; then say a short goodbye.",
     "parameters": {"type": "OBJECT", "properties": {
         "reason": {"type": "STRING", "description": "Why, in English, e.g. no more questions"}}, "required": ["reason"]}},
    {"name": "submit_for_review",
     "description": "End the check. Invoke as soon as every item is answered (or they cannot go on); then say what the reply tells you.",
     "parameters": {"type": "OBJECT", "properties": {
         "summary_en": {"type": "STRING", "description": "Two-line English summary of the call"},
         "language_used": {"type": "STRING", "description": "Main language of the conversation, e.g. ta, te, hi, en"}},
         "required": ["summary_en", "language_used"]}},
]


def _outage_for(ticket: dict, outages: list[dict], now: datetime | None = None) -> dict | None:
    """The planned shutdown covering this complaint's section and address, if any, and whether it is on now."""
    now = now or datetime.now(IST)
    addr = (ticket.get("address_hint", "") or "").lower()
    for o in outages:
        if o["section"] != ticket.get("section") or not any(a in addr for a in o["areas"]):
            continue
        if not (o["from"] <= now.date().isoformat() <= o["to"]):
            continue
        d = o.get("daily", {})
        on = d.get("start", "00:00") <= now.strftime("%H:%M") < d.get("end", "24:00")
        return {"reason": o["reason"], "days": f"{o['from']} to {o['to']}",
                "hours": f"{d.get('start', '')} to {d.get('end', '')}", "on_now": on}
    return None


class CallContext:
    def __init__(self, call: dict):
        self.call = call
        self.store = get_store()
        t = self.store.get_ticket(call["ticket_id"])
        self.checklist = grounding.get_checklist(t["type"], t["connection"])
        self.submitted = False
        self.turns_after_submit = 0   # spoken turns after end_call
        self.end_requested = False

    def submitted_and_said_bye(self):
        # The call ends only after end_call (the consumer has no more questions) and the spoken goodbye after it.
        return self.end_requested and self.turns_after_submit >= 1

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
        if outcome == "confirmed" and sum(1 for g in self.call.get("guard", []) if g["item_key"] == item_key) >= 3:
            # never loop on refusals: after three for this item, it is unclear and the call moves on
            self.call.setdefault("evidence", {})[item_key] = {
                "outcome": "unclear", "consumer_said": consumer_said, "summary_en": summary_en, "t": now_iso(),
                "line": None, "refused_three_times": True}
            return {"recorded": item_key, "outcome": "unclear", "note": "Recorded as unclear. Do not ask it again.",
                    "next": self.next_step()}
        if outcome == "confirmed":
            # Zero false confirmations: "confirmed" must rest on words the consumer said on this call,
            # and one short "yes" cannot confirm two items.
            lines = [t["text"] for t in self.call.get("transcript", []) if t["role"] == "consumer"]
            i = quote_line(consumer_said, lines)
            heard = lines[-3:]
            if i is None and lines and _latin(consumer_said) != _latin(lines[-1]):
                # Same words, other script: speech recognition often writes English in Tamil or Hindi letters
                # ("எஸ். லைட்ஸ் ஆர் நார்மல்"). Words cannot be compared, so the quote stands for their latest
                # answer, and the second check (verify.py), which reads the transcript itself, must confirm it.
                i = len(lines) - 1
                self.call.setdefault("script_mismatch", []).append(item_key)
            if i is None:
                refused = sum(1 for g in self.call.get("guard", []) if g["item_key"] == item_key and g["why"] == "not said")
                self.call.setdefault("guard", []).append({"item_key": item_key, "quote": consumer_said, "why": "not said"})
                if refused >= 2:   # never loop: the third time, record it as unclear and move on
                    self.call.setdefault("evidence", {})[item_key] = {
                        "outcome": "unclear", "consumer_said": consumer_said, "summary_en": summary_en, "t": now_iso(),
                        "line": None, "quote_not_found": True}
                    return {"recorded": item_key, "outcome": "unclear",
                            "note": "Recorded as unclear: their words could not be matched. Do not ask again.",
                            "next": self.next_step()}
                return {"error": "Not recorded: the consumer did not say these words on this call. Quote their exact "
                                 "words from what they said about this item. If they have not answered this item, ask it now.",
                        "consumer_said_so_far": heard}
            # Whether the words answer this item (a hedge, a "go ahead", the reply to "do you have a minute?")
            # is a judgement: the second check (verify.py) makes it, not word lists here.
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
        if outcome == "unclear":
            self.call.setdefault("asked_again", [])
            if item_key not in self.call["asked_again"]:
                self.call["asked_again"].append(item_key)   # SAAKSHI may ask once more; never a third time
        return {"recorded": item_key, **self.progress()}

    def t_propose_followup(self, item_key, description, location_hint=""):
        self.call.setdefault("followups", []).append(
            {"item_key": item_key, "description": description, "location_hint": location_hint})
        return {"drafted": True, "note": "Supervisor will review. Do not promise a time to the consumer."}

    def t_record_correction(self, field, new_value, old_value=""):
        self.call.setdefault("corrections", []).append({"field": field, "old": old_value, "new": new_value})
        return {"recorded": True, "read_back": f"Confirm with the consumer: {field} is {new_value}"}

    def t_request_human(self, reason, urgent, language=""):
        self.call["handoff"] = {"reason": reason, "urgent": bool(urgent), "language": language, "t": now_iso()}
        if urgent:
            # Danger: the safety steps and emergency number come with the transfer, so they are always said.
            policy, psrc = grounding.get_policy_with_source()
            contacts, csrc = grounding.get_contacts_with_source()
            self._note_lookup("safety", psrc)
            self._note_lookup("contacts", csrc)
            return {"staff_alerted": "urgent call back", "steps": policy.get("safety", {}).get("steps", []),
                    "emergency": contacts["emergency"],
                    "say": "Read the safety steps in short sentences, give the emergency number slowly, and say a staff "
                           "member has been alerted and will call them now. Then call submit_for_review."}
        t = self.store.get_ticket(self.call["ticket_id"])
        contacts, csrc = grounding.get_contacts_with_source()
        sec = contacts["sections"].get(t.get("section", "")) or contacts["helpline"]
        self._note_lookup("contacts", csrc)
        self.call["contacts_given"] = True
        return {"staff_alerted": "call back",
                "tell_them": ["A staff member will call them back.",
                              f"If they want to speak to someone right now: {sec['office']}, {sec['number']} ({sec['hours']})."],
                "then": "Call submit_for_review."}

    def t_lookup_help(self, need):
        t = self.store.get_ticket(self.call["ticket_id"])
        if need == "contact":
            doc, src = grounding.get_contacts_with_source()
            sec = doc["sections"].get(t.get("section", ""))
            out = {"section_office": sec, "helpline": doc["helpline"],
                   "say": "Give the section office number slowly, in groups, once. Say it will also come by SMS."}
        elif need == "safety":
            doc, src = grounding.get_policy_with_source()
            contacts, csrc = grounding.get_contacts_with_source()
            out = {"steps": doc.get("safety", {}).get("steps", []), "emergency": contacts["emergency"],
                   "say": "Read the steps in short sentences, give the emergency number, then call request_human with urgent true."}
            self._note_lookup("contacts", csrc)
        elif need == "outage":
            doc, src = grounding.get_outages_with_source()
            out = {"planned_outage": _outage_for(t, doc["outages"])}
            out["say"] = ("There is a planned shutdown in their area: tell them the times and reason. If power is off "
                          "only inside that window, record supply items as unclear, not disputed."
                          if out["planned_outage"] else "No planned shutdown in their area.")
        else:
            return {"error": "need must be contact, safety or outage"}
        self._note_lookup(need, src)
        if need == "contact":
            self.call["contacts_given"] = True
        return out

    def _note_lookup(self, need, src):
        self.call.setdefault("lookups", []).append({"need": need, "t": now_iso(), **src})

    def t_record_callback_time(self, when_en, consumer_said=""):
        self.call["callback_time"] = {"when_en": when_en, "consumer_said": consumer_said, "t": now_iso()}
        return {"recorded": True, "next": "Do not ask the checklist. Call submit_for_review now."}

    def t_end_call(self, reason=""):
        if not self.submitted:
            return {"error": "Call submit_for_review first with what you know, then end_call."}
        tr = self.call.get("transcript", [])
        heard_after = [t for t in tr[self.call.get("closing_at_line", 0):] if t["role"] == "consumer"]
        if not heard_after and not self.call.get("silent_close"):
            # They have not answered since the closing facts: tell them, ask, and wait for their answer.
            return {"error": "Not yet. Tell them these facts in your own words, ask if they have any other questions, "
                             "and wait for their answer.", "tell_them": self.call.get("closing_facts", [])}
        self.end_requested = True
        self.call["ended_because"] = reason or "no more questions"
        return {"ok": True, "next": "If you have not said goodbye yet, say a short goodbye; otherwise say nothing more."}

    def t_submit_for_review(self, summary_en, language_used):
        ev = self.call.get("evidence", {})
        todo = [i for i in self.checklist["items"] if i["key"] not in ev]
        blocked = self.call.setdefault("submit_blocked", [])
        ask = [i for i in todo if i["key"] not in blocked]
        if ask and not self.call.get("handoff") and not self.call.get("callback_time") and ev:
            blocked.extend(i["key"] for i in ask)   # once per item: never a loop
            return {"submitted": False, "still_to_find_out": [i["label"] for i in ask],
                    "note": "Find these out (unless an earlier answer already settles them), record them, "
                            "then call submit_for_review again."}
        self.call["summary_en"] = summary_en
        self.call["language_used"] = language_used
        self.call["submitted"] = True
        self.submitted = True
        facts = self.closing()
        self.call["closing_facts"] = facts
        self.call["closing_at_line"] = len(self.call.get("transcript", []))
        return {"submitted": True, "ticket": self.call["ticket_id"], "tell_them": facts,
                "how": "Say these facts in your own words, warmly, in their language, and answer anything they asked. "
                       "Then ask if they have any other questions. Keep helping until they say they have none or say "
                       "goodbye; only then call end_call. Never say 'I have closed'; never promise a time or a fix."}

    # ---------- the call's order, decided here so the prompt can stay short
    def _item(self, key):
        return next(i for i in self.checklist["items"] if i["key"] == key)

    def progress(self) -> dict:
        """What is still unknown. Information for SAAKSHI, not orders: it decides how to find out."""
        ev = self.call.get("evidence", {})
        todo = [i["label"] for i in self.checklist["items"] if i["key"] not in ev]
        if todo:
            return {"still_to_find_out": todo}
        return {"still_to_find_out": [], "when_ready": "You know enough: call submit_for_review now."}

    def next_step(self) -> str:   # kept for the guard replies
        todo = self.progress()["still_to_find_out"]
        return ("Still to find out: " + ", ".join(todo)) if todo else "You know enough: call submit_for_review now."

    def closing(self) -> list[str]:
        """The facts SAAKSHI tells the consumer at the end, from the same rules as the supervisor's proposal.
        Facts only: SAAKSHI says them in its own words and answers what the consumer asked."""
        from . import commit
        tid = self.call["ticket_id"]
        p = commit.build_proposal(self.call, self.checklist)
        a = p["action"]
        t = self.store.get_ticket(tid)
        contacts, src = grounding.get_contacts_with_source()
        sec = contacts["sections"].get(t.get("section", "")) or contacts["helpline"]
        if a == "CLOSE":
            return [f"It is noted as fixed; complaint {tid} will now be closed.",
                    f"If the problem comes back, they can raise a new complaint and quote {tid}.",
                    "The helpline number will come by SMS."]
        if a == "URGENT_HUMAN":
            self._note_lookup("contacts", src)
            return ["Staff have been alerted and will call them now.", "Stay away from the wire or pole.",
                    f"Emergency line: {contacts['emergency']['number']}.", f"Complaint {tid}."]
        if a == "CALLBACK_REQUESTED":
            return [f"A staff member will call them back about complaint {tid}."]
        if a == "MARK_UNVERIFIED":
            when = (self.call.get("callback_time") or {}).get("when_en")
            return [f"The team will call back {when}." if when else "A staff member will follow up.", f"Complaint {tid}."]
        # REOPEN_ITEMS
        self._note_lookup("contact", src)
        self.call["contacts_given"] = True
        ev = self.call.get("evidence", {})
        bad = [self._item(k)["label"].lower() for k in p["open_items"] if ev.get(k, {}).get("outcome") == "disputed"]
        unsure = [self._item(k)["label"].lower() for k in p["open_items"] if ev.get(k, {}).get("outcome") != "disputed"]
        facts = ["Sorry: the lineman marked it done, but it is not fixed."]
        if bad:
            facts.append(f"Not fixed, as they told you: {', '.join(bad)}.")
        if unsure:
            facts.append(f"Could not be confirmed on this call: {', '.join(unsure)}.")
        facts += [f"Complaint {tid} goes back to the {t.get('section', '')} section team now.",
                  f"Their contact: {sec['office']}, {sec['number']} (say it slowly, once); it will also come by SMS.",
                  "No time can be promised; they will get an SMS update."]
        return facts
